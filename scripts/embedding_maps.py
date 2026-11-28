#!/usr/bin/env python3
"""M11 -- UMAP of genes with their synonymous and missense variants, before and after
contrastive fine-tuning.

The proposal asks to "plot UMAP projections of all genes alongside synonymous and
destructive variants (before and after fine-tuning) to see if the embedding is doing what
we intended".

Three things this does that a bare UMAP picture would not:

* **A number next to the picture.** Every 2-D embedding plot in this project ships with
  the underlying distances (mean anchor->synonymous vs anchor->missense, and the ratio).
  A projection is a lossy 2-D rendering chosen by an algorithm with random initialisation;
  if the visual claim is not true of the distances in the full space it is an artifact of
  the projection, and only the numbers can tell those apart.
* **The same variants in both panels.** Variants come from (seed, row, p, j) and not from
  the model, so the before/after panels are the same genes and the same recodings seen
  through two models. That is the whole reason the comparison is meaningful.
* **Determinism.** UMAP random_state is fixed and the 2-D coordinates are written out, so
  the figure can be redrawn without re-fitting and a reader can check the plot against
  the coordinates rather than trusting the PNG.

Uses missense rather than frameshift/nonsense for the "destructive" side, for the reason
established in M3 and INVALIDATION_missense_recode.md: the missense control edits the same
codon positions at the same per-codon Hamming distance as the synonymous one and
introduces no stop codons, so anchor->synonymous vs anchor->missense is a size-matched
contrast. Frameshift changes one nucleotide and destroys the frame, which measures edit
magnitude as well as damage.
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from eval_robustness import encode, load_rows
from variants import is_valid_cds, missense_recode, synonymous_recode


def umap_coords(x: np.ndarray, seed: int, n_neighbors: int, min_dist: float):
    """UMAP if installed, else PCA. Always returns coordinates and the method used."""
    try:
        import umap
        reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                            n_components=2, random_state=seed, init="pca")
        return reducer.fit_transform(x), "umap"
    except ImportError:
        from sklearn.decomposition import PCA
        return PCA(n_components=2, random_state=seed).fit_transform(x), "pca"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[],
                    help="label=path, e.g. baseline=outputs/card_amr_binary_dnabert2")
    ap.add_argument("--data-dir", default="data/frozen/card_amr_binary_v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-genes", type=int, default=300)
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--variant-seed", type=int, default=0)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-neighbors", type=int, default=15)
    ap.add_argument("--min-dist", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig", default="figures/embedding_umap.png")
    ap.add_argument("--out", default="results/embedding_maps.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, _groups, valid = load_rows(Path(args.data_dir), None, args.split)
    valid = [(i, s) for i, ((s, _y), ok) in enumerate(zip(rows, valid)) if ok]
    rng = random.Random(args.seed)
    genes = rng.sample(valid, min(args.n_genes, len(valid)))
    print(f"{len(rows)} rows, {len(valid)} valid CDS, plotting {len(genes)} genes")

    anchors = [s for _i, s in genes]
    pos = [synonymous_recode(s, args.p, random.Random(f"{args.variant_seed}:{i}:{args.p}"))
           for i, s in genes]
    # reference= makes the missense side exactly size-matched to the synonymous side.
    # Unpacked against `genes` directly: `genes` holds (row, seq) tuples, so zipping it
    # with `pos` and unpacking `(s, pv)` binds `s` to the whole tuple rather than the
    # sequence, which reaches the tokenizer as a non-string. The anchor and positive lines
    # above unpack `for _i, s in genes` and were fine, which is why only this one failed.
    neg = [missense_recode(s, args.p, random.Random(f"{args.variant_seed}:{row}:{args.p}"),
                           reference=pv)
           for (row, s), pv in zip(genes, pos)]

    summary: dict = {"p": args.p, "variant_seed": args.variant_seed,
                     "n_genes": len(genes), "models": {}}

    all_coords: dict[str, np.ndarray] = {}
    for spec in args.model:
        label, path = spec.split("=", 1)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            path, trust_remote_code=True).to(device).eval()

        _p, ea = encode(model, tok, anchors, args.batch_size, device, args.max_length)
        _p, ep = encode(model, tok, pos, args.batch_size, device, args.max_length)
        _p, en = encode(model, tok, neg, args.batch_size, device, args.max_length)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

        d_syn = np.linalg.norm(ep - ea, axis=1)
        d_mis = np.linalg.norm(en - ea, axis=1)
        coords, method = umap_coords(np.vstack([ea, ep, en]), args.seed,
                                     args.n_neighbors, args.min_dist)
        all_coords[label] = coords
        summary["models"][label] = {
            "projection": method,
            "mean_dist_anchor_to_synonymous": float(d_syn.mean()),
            "mean_dist_anchor_to_missense": float(d_mis.mean()),
            "median_dist_anchor_to_synonymous": float(np.median(d_syn)),
            "median_dist_anchor_to_missense": float(np.median(d_mis)),
            "ratio_missense_over_synonymous": (
                float(d_mis.mean() / d_syn.mean()) if d_syn.mean() else None),
            # How often a gene's missense copy is nevertheless CLOSER to its anchor than
            # its synonymous copy. A ratio of means can hide a large minority; this
            # cannot.
            "frac_genes_missense_closer_than_syn": float(
                np.mean(d_mis < d_syn)),
        }
        print(f"  {label:<12} anchor->syn {d_syn.mean():.3f}  "
              f"anchor->missense {d_mis.mean():.3f}  "
              f"ratio {d_mis.mean() / d_syn.mean():.3f}  "
              f"frac missense closer {np.mean(d_mis < d_syn):.3f}")

    # ---- figure ----
    labels = [s.split("=", 1)[0] for s in args.model]
    if labels:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(labels),
                                 figsize=(6 * len(labels), 5.4),
                                 squeeze=False, sharex=False, sharey=False)
        for ax, label in zip(axes[0], labels):
            c = all_coords[label]
            n = len(genes)
            # Order matters for occlusion: variants first, anchors on top.
            ax.scatter(c[2 * n:3 * n, 0], c[2 * n:3 * n, 1], s=10, alpha=.55,
                       c="#c0392b", label="missense variant")
            ax.scatter(c[n:2 * n, 0], c[n:2 * n, 1], s=10, alpha=.55,
                       c="#2980b9", label="synonymous variant")
            ax.scatter(c[:n, 0], c[:n, 1], s=22, alpha=.95, c="#222222",
                       marker="s", label="unedited gene")
            m = summary["models"][label]
            ax.set_title(f"{label}  ({m['projection']})\n"
                         f"anchor->syn {m['mean_dist_anchor_to_synonymous']:.2f}, "
                         f"anchor->missense {m['mean_dist_anchor_to_missense']:.2f}")
            ax.set_xticks([]); ax.set_yticks([])
        axes[0][0].legend(loc="best", fontsize=8, framealpha=.9)
        fig.suptitle("Same genes, same recodings, two models. "
                     "2-D projection only -- the distances in the title are full-space.",
                     fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.fig, dpi=140)
        print(f"wrote {args.fig}")

        # Coordinates too, so the figure is checkable and redrawable without refitting.
        np.savez_compressed(Path(args.fig).with_suffix(".coords.npz"),
                            **{k: v for k, v in all_coords.items()})

    summary["timestamp_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
