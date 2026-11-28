#!/usr/bin/env python3
"""Freeze and verify a canonical dataset split.

Why this exists: before this script, every rebuild of the CARD split produced a
different test set. `prepare_card_dataset.py` derived the control pool with
`list(set(controls))`, and Python's default hash randomization makes set
iteration order vary between processes. Two runs of the same script on the same
cached raw input yielded identically sized test splits that shared only about
11% of their sequences. Split *sizes* matching proves nothing; only checksums do.

Any comparison between models is a difference of measurements on the same test
set, so the test set has to be a fixed artifact. Freeze it once, record the
checksums in the repository, and have every downstream job pass
`--reuse <frozen dir>`.

Usage:
    python scripts/freeze_dataset.py freeze --version card_amr_binary_v1
    python scripts/freeze_dataset.py verify  --version card_amr_binary_v1
    python scripts/freeze_dataset.py verify  --version card_amr_binary_v1 --data-dir data/card_amr_binary
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ("train", "dev", "test")

# Provenance of the raw inputs, so a future rebuild can be checked for drift.
RAW_INPUTS = {
    "card": "data/card_raw/card-data.tar.bz2",
    "ecoli_k12_fna": "data/card_raw/ecoli_k12.fna.gz",
    "ecoli_k12_gff": "data/card_raw/ecoli_k12.gff.gz",
    "salmonella_lt2_fna": "data/card_raw/salmonella_lt2.fna.gz",
    "salmonella_lt2_gff": "data/card_raw/salmonella_lt2.gff.gz",
    "pseudomonas_pao1_fna": "data/card_raw/pseudomonas_pao1.fna.gz",
    "pseudomonas_pao1_gff": "data/card_raw/pseudomonas_pao1.gff.gz",
    "bacillus_168_fna": "data/card_raw/bacillus_168.fna.gz",
    "bacillus_168_gff": "data/card_raw/bacillus_168.gff.gz",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_stats(path: Path) -> dict:
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    seqs = [r["sequence"] for r in rows]
    return {
        "rows": len(rows),
        "positives": sum(1 for r in rows if r["label"] == "1"),
        "controls": sum(1 for r in rows if r["label"] == "0"),
        "unique_sequences": len(set(seqs)),
        "total_bases": sum(len(s) for s in seqs),
        "median_length_nt": sorted(len(s) for s in seqs)[len(seqs) // 2],
        "sha256": sha256(path),
    }


def manifest_path(version: str) -> Path:
    return ROOT / "results" / f"dataset_manifest_{version}.json"


def frozen_dir(version: str) -> Path:
    return ROOT / "data" / "frozen" / version


def build_manifest(version: str, source: Path) -> dict:
    return {
        "version": version,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": "CARD antibiotic-resistance binary classification",
        "columns": ["sequence", "label"],
        "seed": 42,
        "builder": "scripts/prepare_card_dataset.py",
        "note": (
            "Canonical frozen split. Downstream jobs must pass "
            f"--reuse data/frozen/{version} so every model is scored on "
            "byte-identical data."
        ),
        "splits": {s: split_stats(source / f"{s}.csv") for s in SPLITS},
        "raw_inputs": {
            name: ({"sha256": sha256(p), "bytes": p.stat().st_size} if p.is_file() else None)
            for name, p in ((k, ROOT / v) for k, v in RAW_INPUTS.items())
        },
    }


def cmd_freeze(args: argparse.Namespace) -> int:
    source = args.data_dir
    dest = frozen_dir(args.version)
    for split in SPLITS:
        if not (source / f"{split}.csv").is_file():
            raise SystemExit(f"missing {source / f'{split}.csv'}; run stage_card_dnabert2.sbatch first")

    dest.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        shutil.copyfile(source / f"{split}.csv", dest / f"{split}.csv")

    archive = dest.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as bundle:
        for split in SPLITS:
            bundle.add(dest / f"{split}.csv", arcname=f"{args.version}/{split}.csv")

    manifest = build_manifest(args.version, dest)
    out = manifest_path(args.version)
    out.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"frozen -> {dest}")
    print(f"archive -> {archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    print(f"manifest -> {out}")
    for split, stats in manifest["splits"].items():
        print(f"  {split:<6} rows={stats['rows']:>5} pos={stats['positives']:>5} "
              f"sha256={stats['sha256'][:16]}…")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    out = manifest_path(args.version)
    if not out.is_file():
        raise SystemExit(f"no manifest at {out}")
    manifest = json.loads(out.read_text())
    target = args.data_dir or frozen_dir(args.version)

    ok = True
    for split, expected in manifest["splits"].items():
        path = target / f"{split}.csv"
        if not path.is_file():
            print(f"  {split:<6} MISSING at {path}")
            ok = False
            continue
        actual = sha256(path)
        match = actual == expected["sha256"]
        ok &= match
        print(f"  {split:<6} {'OK  ' if match else 'FAIL'} sha256={actual[:16]}…"
              f"{'' if match else '  expected ' + expected['sha256'][:16] + '…'}")

    for name, info in manifest.get("raw_inputs", {}).items():
        if info is None:
            continue
        path = ROOT / RAW_INPUTS[name]
        if not path.is_file():
            print(f"  raw {name:<22} absent (not required to score a frozen split)")
            continue
        match = sha256(path) == info["sha256"]
        print(f"  raw {name:<22} {'OK  ' if match else 'DRIFTED'}")
        # Raw-input drift is informational: a frozen split is scored as-is.

    print("verify:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "verify"])
    parser.add_argument("--version", required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.mode == "freeze":
        if args.data_dir is None:
            args.data_dir = ROOT / "data" / "card_amr_binary"
        return cmd_freeze(args)
    return cmd_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
