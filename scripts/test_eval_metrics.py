#!/usr/bin/env python3
"""Unit tests for eval_robustness.py's metric math, without loading a model.

These exist because the first version of eval_robustness.py assigned
dictionary-style keys into a list and nobody noticed until it ran. The metric
aggregation and the cluster bootstrap are the parts that are easy to get wrong
and hard to notice, so they are tested against hand-computable cases.

Usage:
    python scripts/test_eval_metrics.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parent.parent
from eval_robustness import cluster_bootstrap, generate_variants  # noqa: E402
from variants import (  # noqa: E402
    CODON_TABLE,
    SYNONYMS,
    STOPS,
    codons,
    is_valid_cds,
    missense_recode,
    n_substitutions,
    random_substitute,
    recodable_positions,
    synonymous_recode,
    translate,
)

# Sense codons only, for the realistic-length fixture below. A stop-free pool is
# needed because a random codon string would often contain stops and so would not
# be a valid CDS to edit.
SENSE_CODONS = [c for aa, cs in SYNONYMS.items() if aa != "*" for c in cs]

# A tiny synthetic gene: start, 9 codons, stop. Long enough to have recodable
# interior positions and to be a valid CDS.
GENE = ("ATG" "GCT" "TTT" "GGT" "CCG" "AAA" "TTC" "GAG" "CTG" "ACG" "TAA")


def check(name: str, ok: bool) -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        sys.exit(1)



def test_last_layer() -> None:
    """DNABERT-2 returns `hidden_states` as a bare (B, L, H) tensor, not a tuple of
    per-layer states. The obvious `hidden_states[-1]` therefore selects the last
    SEQUENCE IN THE BATCH rather than the last LAYER, silently, because the result
    is still a well-shaped float tensor. Every pooled embedding then came from one
    arbitrary batch member and moved when batch composition moved -- measured at
    3.9 apart on vectors of norm 4.4, i.e. most of the vector. Logits were never
    affected, so the flip rates were always fine; the embedding-shift metric was
    not. These tests pin the property that was actually broken, not just the shape.
    """
    import torch
    from eval_robustness import last_layer
    from train_contrastive import masked_mean_pool

    print("last-layer extraction and padding invariance")
    single = torch.zeros(3, 7, 5)
    check("bare (B,L,H) tensor is returned unchanged",
          tuple(last_layer(single).shape) == (3, 7, 5)
          and last_layer(single) is single)
    layers = [torch.zeros(3, 7, 5) + i for i in range(4)]
    check("tuple of layers still yields the final layer",
          torch.allclose(last_layer(layers), layers[-1]))
    check("hidden_states[-1] on the bare tensor is the bug (wrong shape)",
          tuple(single[-1].shape) != (3, 7, 5))

    real = torch.rand(2, 6, 5)
    mask = torch.ones(2, 6).long()
    pooled = masked_mean_pool(real, mask)
    padded = torch.zeros(2, 11, 5)
    padded[:, :6] = real
    padded[:, 6:] = torch.rand(2, 5, 5) * 99        # garbage in the pad slots
    wide = torch.ones(2, 11).long()
    wide[:, 6:] = 0
    check("pooled embedding is invariant to padding",
          torch.allclose(pooled, masked_mean_pool(padded, wide), atol=1e-6))


def main() -> int:
    test_last_layer()

    print("variant generation")
    check("fixture is a valid CDS", is_valid_cds(GENE))
    rows = [(GENE, 1), (GENE, 0), ("NOTACODE", 1)]
    valid = [is_valid_cds(s) for s, _ in rows]
    variants, edit_sizes = generate_variants(rows, valid, [0.05, 0.3], k=4, seed=0)
    check("invalid rows get no variants", not any(i == 2 for i, _, _ in variants))
    check("every condition has k variants",
          all(len(v) == 4 for v in variants.values()))
    check("conditions are syn/ctrl/miss/frameshift/nonsense",
          {c for _, c, _ in variants} == {"syn", "ctrl", "miss", "frameshift", "nonsense"})
    check("synonymous variants preserve the protein",
          all(translate(s) == translate(GENE) for s in variants[(0, "syn", 0.3)]))
    check("frameshift destroys the protein",
          all(translate(s) != translate(GENE) for s in variants[(0, "frameshift", 0.0)]))
    check("nonsense truncates the protein",
          all(len(translate(s)) < len(translate(GENE))
              for s in variants[(0, "nonsense", 0.0)]))
    check("generation is deterministic in the seed",
          generate_variants(rows, valid, [0.3], k=4, seed=0)[0][(0, "syn", 0.3)]
          == generate_variants(rows, valid, [0.3], k=4, seed=0)[0][(0, "syn", 0.3)])

    print("\nmissense is a size-matched destructive control")
    key = "t:0:0.3:0"
    syn = synonymous_recode(GENE, 0.3, random.Random(key))
    mis = missense_recode(GENE, 0.3, random.Random(key), reference=syn)
    syn_pos = {i for i, (a, b) in enumerate(zip(codons(GENE), codons(syn))) if a != b}
    mis_pos = {i for i, (a, b) in enumerate(zip(codons(GENE), codons(mis))) if a != b}
    check("same seed touches the same codon positions",
          syn_pos == mis_pos and len(syn_pos) > 0)
    check("synonymous edit keeps every amino acid",
          [translate(syn)[i] for i in syn_pos if i < len(translate(syn))]
          == [translate(GENE)[i] for i in syn_pos if i < len(translate(GENE))])
    check("missense edit changes the protein", translate(mis) != translate(GENE))
    check("missense changes as many codons as the synonymous edit",
          len(syn_pos) == len(mis_pos))
    check("missense keeps sequence length", len(mis) == len(GENE))
    # The two assertions that were missing. Codon-count parity, asserted above, is a
    # surrogate: the first version of missense_recode passed it while changing 2.08x
    # as many nucleotides and putting a premature stop in ~95% of copies. These check
    # the property the section heading actually claims.
    check("missense changes EXACTLY as many nucleotides as the synonymous edit",
          n_substitutions(GENE, mis) == n_substitutions(GENE, syn))
    check("missense introduces no premature stop codon",
          not any(c in STOPS for c in codons(mis)[:-1]))

    print("\nmissense stays missense and size-matched at realistic length")
    # The 12-codon fixture above is far too short for the stop-frequency property to
    # bite: ~5% per edited codon only becomes "95% of copies contain a stop" once a
    # gene has ~86 codons edited, which is what CARD genes actually have. Build a
    # typical-length gene and check the statistics, not just one draw.
    rng_long = random.Random(7)
    long_gene = "ATG" + "".join(rng_long.choice(SENSE_CODONS) for _ in range(280)) + "TAA"
    check("long fixture is a valid CDS", is_valid_cds(long_gene))
    syn_nt, mis_nt, with_stop, not_missense, n = [], [], 0, 0, 0
    for trial in range(200):
        k = f"long:{trial}:0.3:0"
        a = synonymous_recode(long_gene, 0.3, random.Random(k))
        b = missense_recode(long_gene, 0.3, random.Random(k), reference=a)
        syn_nt.append(n_substitutions(long_gene, a))
        mis_nt.append(n_substitutions(long_gene, b))
        if any(c in STOPS for c in codons(b)[:-1]):
            with_stop += 1
        if translate(b) == translate(long_gene):
            not_missense += 1
        n += 1
    ratio = (sum(mis_nt) / n) / (sum(syn_nt) / n)
    check(f"edit-size ratio within 2% at p=0.3 (got {ratio:.4f})",
          abs(ratio - 1.0) <= 0.02)
    check("zero copies contain a premature stop", with_stop == 0)
    check("every copy actually changes the protein", not_missense == 0)
    check("per-pair nucleotide counts agree exactly",
          all(x == y for x, y in zip(syn_nt, mis_nt)))

    print("\nmissense without a reference still excludes stops")
    b = missense_recode(long_gene, 0.3, random.Random(1))
    check("no stop codons even when reference is omitted",
          not any(c in STOPS for c in codons(b)[:-1]))
    check("protein still changes when reference is omitted",
          translate(b) != translate(long_gene))

    print("\nedit-size guard fires on the failure it exists to catch")
    # A guard that has never fired is the same mistake as the test that asserted
    # codon-count parity under a heading claiming size-matching: it confirms its own
    # label. These exercise the real function in eval_robustness, not a copy of it.
    from eval_robustness import warn_on_edit_size_mismatch
    check("guard fires on the historical 2.08x mismatch",
          len(warn_on_edit_size_mismatch({("syn", 0.3): 97.51,
                                          ("miss", 0.3): 203.0}, [0.3])) == 1)
    check("guard is silent on the corrected 1.0000 ratio",
          warn_on_edit_size_mismatch({("syn", 0.3): 97.51,
                                      ("miss", 0.3): 97.51}, [0.3]) == [])
    check("guard tolerates 1% drift",
          warn_on_edit_size_mismatch({("syn", 0.3): 97.51,
                                      ("miss", 0.3): 98.5}, [0.3]) == [])
    check("guard fires on 10% drift",
          len(warn_on_edit_size_mismatch({("syn", 0.3): 97.51,
                                          ("miss", 0.3): 107.3}, [0.3])) == 1)
    check("guard is silent when a condition has no recorded size",
          warn_on_edit_size_mismatch({("syn", 0.3): 97.51}, [0.3]) == [])
    check("guard checks the control condition too, not only missense",
          len(warn_on_edit_size_mismatch({("syn", 0.3): 97.51,
                                          ("ctrl", 0.3): 203.0}, [0.3])) == 1)

    print("\nInfoNCE destructive-negative ablation does what it says")
    # The proposal's ablation, and the flag that implements it. A silently ignored
    # flag here would report "removing the negatives does not matter" as a finding
    # when nothing was actually removed -- the exact failure mode that made two
    # training jobs run the same arm because HARD= was passed where the script read
    # HARD_POSITIVES=. So: assert the negatives have influence in one mode and NONE in
    # the other, rather than just asserting the loss is finite.
    import torch
    from train_contrastive import info_nce
    torch.manual_seed(0)
    b, H = 6, 32
    h = torch.randn(3 * b, H)
    mask = torch.ones(b)
    base = info_nce(h, mask, 0.1, use_destructive=True)
    nod = info_nce(h, mask, 0.1, use_destructive=False)
    check("both modes give a finite loss",
          bool(torch.isfinite(base)) and bool(torch.isfinite(nod)))
    check("the two modes are not the same objective", abs(float(base) - float(nod)) > 1e-6)
    # Perturb ONLY the negative block. If use_destructive=False really drops them,
    # the loss must be bit-identical; if True, it must move.
    h2 = h.clone()
    h2[2 * b:] = torch.randn(b, H) * 3.0 + 5.0
    check("with negatives enabled, perturbing them changes the loss",
          abs(float(info_nce(h2, mask, 0.1, True)) - float(base)) > 1e-6)
    check("with negatives disabled, perturbing them changes NOTHING",
          abs(float(info_nce(h2, mask, 0.1, False)) - float(nod)) < 1e-6)
    # Masked rows have their own loss term dropped. Note their positives remain in the
    # candidate set for the other anchors, so this is NOT "masked rows are invisible" --
    # asserting that would be asserting something the objective does not do. What is
    # guaranteed, and what the collapse guard depends on, is that a fully masked batch
    # contributes exactly zero rather than NaN or a spurious nonzero gradient scale.
    m_zero = torch.zeros(b)
    check("a fully masked batch contributes exactly zero loss",
          abs(float(info_nce(h, m_zero, 0.1, True))) < 1e-12
          and abs(float(info_nce(h, m_zero, 0.1, False))) < 1e-12)
    m_part = mask.clone(); m_part[3:] = 0.0
    check("a partially masked batch stays finite and is not just a rescaled copy",
          bool(torch.isfinite(info_nce(h, m_part, 0.1, True)))
          and abs(float(info_nce(h, m_part, 0.1, True)) - float(base)) > 1e-6)
    # A degenerate all-identical embedding must cost more than a good one. The reference
    # has to be a GOOD embedding, not the random `h` used above: for random 32-d unit
    # vectors at temperature 0.1 every pairwise similarity is near 0, so the logits are
    # near-uniform and the loss is already ~log(3b-1), which is exactly the collapsed
    # value. Asserting collapse > random therefore compares a failure against itself and
    # fails for a reason unrelated to the code.
    h_good = torch.randn(3 * b, H)
    h_good[b:2 * b] = h_good[:b] + 0.01 * torch.randn(b, H)   # positive ~= anchor
    h_good[2 * b:] = torch.randn(b, H) * 4.0                  # negatives far away
    h_collapse = torch.ones(3 * b, H)
    loss_good = float(info_nce(h_good, mask, 0.1, True))
    loss_collapse = float(info_nce(h_collapse, mask, 0.1, True))
    check(f"a fully collapsed embedding costs far more than a good one "
          f"({loss_collapse:.2f} vs {loss_good:.2f})",
          loss_collapse > loss_good + 1.0)
    check("a good embedding is close to zero loss", loss_good < 0.5)

    print("\ncodon-position probe and case-study helpers")
    from case_study_single_edit import is_transition, synonymous_options
    from codon_position_probe import classify, eligible_substitutions
    # An inverted transition predicate returns the complement and looks like a result.
    check("A>G and C>T are transitions",
          is_transition("A", "G") and is_transition("G", "A")
          and is_transition("C", "T") and is_transition("T", "C"))
    check("purine<->pyrimidine changes are NOT transitions",
          not is_transition("A", "C") and not is_transition("A", "T")
          and not is_transition("G", "C") and not is_transition("G", "T"))
    check("classify separates synonymous / missense / nonsense",
          classify("TTT", "TTC") == "syn"
          and classify("TTT", "CTT") == "missense"
          and classify("TAT", "TAA") == "nonsense")
    # Structural facts about the standard code that the probe's design depends on. If
    # any of these ever changes, the probe's cells mean something different.
    gene = ("ATG" + "".join(SENSE_CODONS[i % len(SENSE_CODONS)]
                            for i in range(120)) + "TAA")
    check("probe fixture is a valid CDS", is_valid_cds(gene))
    el = eligible_substitutions(gene)

    def _variant_at(seq, ci, mut):
        c = codons(seq); c[ci] = mut; return "".join(c)

    # This check was first written as `all(... for _ in [0])`, which iterates once over a
    # constant and passes no matter what the code does. Assert on the real objects.
    n_sub = sum(len(v) for v in el.values())
    check("every enumerated substitution changes exactly one nucleotide and no length",
          all(sum(a != b for a, b in zip(_variant_at(gene, ci, mut), gene)) == 1
              and len(_variant_at(gene, ci, mut)) == len(gene)
              for opts in el.values() for ci, mut in opts))
    check("the substitution fixture is non-trivial", n_sub > 1000)
    check("no position-2 substitution can be synonymous in the standard code",
          sum(len(v) for (q, cls), v in el.items() if q == 1 and cls == "syn") == 0)
    check("position 3 dominates the synonymous options",
          sum(len(v) for (q, cls), v in el.items() if q == 2 and cls == "syn")
          > sum(len(v) for (q, cls), v in el.items() if q == 0 and cls == "syn"))
    opts = synonymous_options(gene)
    check("case-study options are all protein-identical single-nt edits",
          all(CODON_TABLE[o["from_codon"]] == CODON_TABLE[o["to_codon"]]
              and o["from_codon"] != o["to_codon"] for o in opts) and len(opts) > 0)
    check("case-study options never touch the start or terminal codon",
          all(1 <= o["codon_index"] < len(codons(gene)) - 1 for o in opts))

    print("\naggregator grouping (regression)")
    # aggregate_seeds.py first built its row->group map with `enumerate(dict)`, which
    # yields the dict's KEYS. The map became row -> row-index-string, every row became
    # its own cluster, and the ARO-clustered bootstrap silently degraded to the row-wise
    # one this project rejects: 1863 clusters instead of 925, CI [+0.061, +0.083] instead
    # of the published [+0.041, +0.110]. The point estimate was IDENTICAL, so the usual
    # "does it reproduce the known number" check passed. Pinned against the artifact that
    # published it.
    rb = REPO / "results/robustness_baseline_fixed_test.json"
    cmp_path = REPO / "results/arm_comparison_fixed.json"
    if rb.exists() and cmp_path.exists():
        doc = json.loads(rb.read_text())
        pub = json.loads(cmp_path.read_text())
        want = pub["arms"]["contrastive"]["mfr_minus_sfr_p0.3"]["n_clusters"]
        good = {int(k): v for k, v in doc["per_row_groups"].items()}
        bad = {i: g for i, g in enumerate(doc["per_row_groups"])}
        check("correct grouping reproduces the published cluster count",
              len(set(good.values())) == want, )
        check("the enumerate() construction really does inflate it",
              len(set(bad.values())) > want)
        check("correct grouping is coarser than one-cluster-per-row",
              len(set(good.values())) < len(good))
    else:
        print("  SKIP  results/ artifacts absent; grouping test needs them")

    print("\nk-mer token -> nucleotide mapping (regression)")
    # DNABERT-2 is a 4096-entry variable-length k-mer BPE at 0.2123 tokens/nt, NOT
    # one-token-per-nucleotide. The probe's first version assumed per-nucleotide; its gate
    # caught that, but the gate itself was then wrong (it decoded single tokens and looked
    # for one-base strings, so it reported 0.000 tokens/nt and blocked even the
    # substitution probe, which needs no mapping at all). Both failure modes are pinned.
    tok_dir = REPO / "outputs/card_amr_binary_dnabert2"
    if (tok_dir / "tokenizer_config.json").exists():
        from transformers import AutoTokenizer
        from codon_position_probe import token_spans
        tk = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
        gene = ("ATG" + "".join(SENSE_CODONS[i % len(SENSE_CODONS)]
                                for i in range(120)) + "TAA")
        g = token_spans(tk, gene, 512)
        check("k-mer tokens concatenate back to the sequence", g["roundtrip_exact"])
        check("token spans tile the sequence with no gap or overlap",
              all(a == (0 if k == 0 else g["spans"][k - 1][2]) and b > a
                  for k, (i, a, b) in enumerate(g["spans"])))
        check("every covered nucleotide maps to exactly one token",
              set(g["nt_to_token"]) == set(range(g["n_covered"])))
        check("DNABERT-2 really is a k-mer tokenizer, not per-nucleotide",
              g["tokens_per_nt"] < 0.5, )
        # A realistic long sequence, not poly-A: "A"*4000 compresses into few enough
        # tokens to fit inside 512, so it does not exercise truncation at all and the
        # first version of this check failed for the wrong reason.
        long_gene = "ATG" + "".join(SENSE_CODONS[i % len(SENSE_CODONS)]
                                    for i in range(2000)) + "TAA"
        check("the probe would notice a truncating sequence",
              token_spans(tk, long_gene, 512)["truncated"])
        check("and does not flag an ordinary-length gene as truncated",
              not g["truncated"])
    else:
        print("  SKIP  tokenizer absent; k-mer mapping test needs the staged model")

    print("\nflip-distance helpers")
    from flip_distance import apply_edit, candidate_edits
    rng0 = random.Random(0)
    edits = candidate_edits(GENE, set(), 99, rng0)
    check("candidate_edits returns (position, codon) pairs",
          bool(edits) and all(isinstance(p, int) and isinstance(c, str) and len(c) == 3
                              for p, c in edits))
    check("candidate edits never touch the start or stop codon",
          all(0 < p < len(codons(GENE)) - 1 for p, _ in edits))
    one = edits[0]
    edited = apply_edit(GENE, one[0], one[1])
    check("apply_edit preserves length", len(edited) == len(GENE))
    check("apply_edit is synonymous (protein unchanged)", translate(edited) == translate(GENE))
    check("apply_edit actually changes that codon", codons(edited)[one[0]] != codons(GENE)[one[0]])
    check("used positions are excluded from later candidates",
          all(p != one[0] for p, _ in candidate_edits(GENE, {one[0]}, 99, random.Random(0))))
    check("every interior recodable position is offered exactly once",
          len(edits) == len(recodable_positions(GENE)))

    print("\ncontrol flip rate is size-matched")
    rng = random.Random(1)
    recoded = synonymous_recode(GENE, 0.3, rng)
    n = n_substitutions(GENE, recoded)
    control = random_substitute(GENE, n, random.Random(2))
    check("control changes exactly as many nucleotides as the synonymous edit",
          n_substitutions(GENE, control) == n)

    print("\ncluster bootstrap behaviour")
    # 6 rows in 3 families of 2. Metric is 1.0 for family A, 0.0 elsewhere, so
    # the point estimate is 1/3 and the interval must be able to reach 0 and 1.
    rowvals = {"m": {i: (1.0 if i < 2 else 0.0) for i in range(6)}}
    groups = ["A", "A", "B", "B", "C", "C"]
    boot = cluster_bootstrap(rowvals, groups, list(range(6)), reps=400, seed=7)
    point = float(np.mean([rowvals["m"][i] for i in range(6)]))
    lo, hi = boot["m"]["lo95"], boot["m"]["hi95"]
    check("point estimate is the family-weighted mean", abs(point - 1 / 3) < 1e-9)
    check("interval brackets the point estimate", lo <= point <= hi)
    check("interval is not degenerate", hi - lo > 0.2)
    check("percentiles are ordered", lo < hi)

    # A metric that is constant across every row must have a degenerate interval.
    flat = {"m": {i: 0.5 for i in range(6)}}
    b2 = cluster_bootstrap(flat, groups, list(range(6)), reps=100, seed=3)
    check("constant metric gives a zero-width interval",
          abs(b2["m"]["lo95"] - 0.5) < 1e-9 and abs(b2["m"]["hi95"] - 0.5) < 1e-9)

    # What clustering is for. When every row in a family carries the same value
    # (alleles of one ARO term behaving alike), the effective sample size is the
    # number of families, not the number of rows. A cluster bootstrap reflects
    # that; resampling rows as if they were independent does not, and reports a
    # falsely tight interval.
    identical_within = {"m": {i: float((i // 8) % 2) for i in range(64)}}   # 8 families x 8
    clustered = cluster_bootstrap(identical_within,
                                  [f"g{i // 8}" for i in range(64)],
                                  list(range(64)), reps=400, seed=5)
    naive = cluster_bootstrap(identical_within,
                              [f"row{i}" for i in range(64)],
                              list(range(64)), reps=400, seed=5)
    w_cluster = clustered["m"]["hi95"] - clustered["m"]["lo95"]
    w_naive = naive["m"]["hi95"] - naive["m"]["lo95"]
    print(f"      (8-family cluster width {w_cluster:.3f} vs row-wise width {w_naive:.3f})")
    check("clustered CIs are wider than treating correlated rows as independent",
          w_cluster > w_naive)

    # Documented limitation: with a single cluster there is nothing to resample,
    # so the interval collapses to a point. A dataset with one ARO family would
    # report a spuriously exact CI; worth remembering when family counts are low.
    single = cluster_bootstrap({"m": {i: float(i % 2) for i in range(64)}},
                               ["X"] * 64, list(range(64)), reps=100, seed=5)
    check("single-cluster bootstrap is degenerate by construction (documented)",
          abs(single["m"]["hi95"] - single["m"]["lo95"]) < 1e-9)

    print("\nAll metric-math tests passed.")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
