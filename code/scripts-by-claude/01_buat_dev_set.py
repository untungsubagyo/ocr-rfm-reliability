"""Bentuk subset PENGEMBANGAN parser dari 163 pasangan gambar-transkripsi yang
TIDAK terpilih sebagai 300 sampel evaluasi (Reviewer poin 3(2)).

Jalankan dari root proyek:
    python scripts-by-claude/01_buat_dev_set.py            # semua 163 sisa
    python scripts-by-claude/01_buat_dev_set.py --n 60     # 20 per format, seed 42

Keluaran: reports_v2/dev_samples.csv (kolom sama dengan reports/selected_samples.csv)
Pastikan tidak ada irisan dengan sampel evaluasi (diperiksa otomatis).
"""
import argparse

import pandas as pd

from common import REPORTS_V2, ROOT

SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None,
                    help="Total sampel dev (dibagi rata per format). Kosong = semua sisa.")
    args = ap.parse_args()

    manifest = pd.read_csv(ROOT / "reports" / "dataset_manifest.csv", dtype=str, keep_default_na=False)
    selected = pd.read_csv(ROOT / "reports" / "selected_samples.csv", dtype=str, keep_default_na=False)
    rest = manifest[~manifest["filename"].isin(selected["filename"])].copy()
    print("Manifest:", len(manifest), "| Evaluasi:", len(selected), "| Sisa:", len(rest))
    print(rest["format"].value_counts().sort_index().to_string())

    if args.n:
        per = args.n // rest["format"].nunique()
        parts = []
        for fmt, g in rest.groupby("format", sort=True):
            parts.append(g.sample(n=min(per, len(g)), random_state=SEED))
        rest = pd.concat(parts)

    rest = rest.sort_values(["format", "month", "filename"])
    overlap = set(rest["filename"]) & set(selected["filename"])
    if overlap:
        raise SystemExit(f"ERROR: irisan dengan sampel evaluasi: {sorted(overlap)[:5]}")

    REPORTS_V2.mkdir(parents=True, exist_ok=True)
    out = REPORTS_V2 / "dev_samples.csv"
    rest.to_csv(out, index=False, encoding="utf-8-sig")
    print("\nSubset pengembangan:", len(rest))
    print(rest["format"].value_counts().sort_index().to_string())
    print("Tersimpan:", out)


if __name__ == "__main__":
    main()
