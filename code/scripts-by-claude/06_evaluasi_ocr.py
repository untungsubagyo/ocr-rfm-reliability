"""Evaluasi CER/WER dengan beberapa tingkat normalisasi (Reviewer poin 3(3)).

Tingkat normalisasi (lihat common.normalize):
    N0 : NFKC + rapatkan spasi (case-sensitive)
    N1 : N0 + huruf besar + buang baris dekoratif  <- yang dipakai di naskah saat ini
    N2 : N1 + token kata diurutkan (tidak sensitif urutan baca & pemecahan baris)
    BoW: WER tanpa urutan (bag-of-words) di atas N1

Perbedaan N1 vs N2/BoW menunjukkan seberapa besar CER/WER "membengkak" karena
perbedaan urutan baca antara mesin OCR dan transkripsi referensi.

Contoh (dari root proyek):
    python scripts-by-claude/06_evaluasi_ocr.py                      # hasil lama + semua runs_eval_* baru
    python scripts-by-claude/06_evaluasi_ocr.py --runs results_v2/tesseract/runs_dev_ind_raw.csv --out-tag dev

Keluaran: reports_v2/ocr_eval_per_receipt[_tag].csv, reports_v2/ocr_eval_summary[_tag].csv
"""
import argparse
from pathlib import Path

import pandas as pd

from common import REPORTS_V2, RESULTS_V2, ROOT, bag_of_words_errors, edit_distance, fix_path, load_runs, normalize, read_text

DEFAULT_RUNS = [
    ROOT / "results" / "tesseract" / "runs_full_1600.csv",
    ROOT / "results" / "paddleocr" / "runs_full_1600.csv",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None, help="CSV hasil OCR; kosong = default")
    ap.add_argument("--out-tag", default="")
    args = ap.parse_args()
    runs = [Path(p) if Path(p).is_absolute() else ROOT / p for p in args.runs] if args.runs else (
        DEFAULT_RUNS + sorted((RESULTS_V2 / "tesseract").glob("runs_eval_*.csv"))
        + sorted((RESULTS_V2 / "paddleocr").glob("runs_eval*.csv")))
    runs = [p for p in runs if p.is_file() and "_pilot" not in p.stem]
    if not runs:
        raise SystemExit("Tidak ada CSV hasil OCR ditemukan.")

    gt_cache = {}
    rows = []
    for path in runs:
        df = load_runs(path)
        # Hasil lama: tandai sebagai 'eng raw'
        if path.parent.parent.name == "results" and path.parent.name == "tesseract":
            df["configuration"] = "Tesseract eng raw PSM " + df["psm"].str.replace(r"\.0$", "", regex=True)
        print(f"{path.relative_to(ROOT)}: {len(df)} baris, konfigurasi {sorted(df['configuration'].unique())}")
        for r in df.itertuples():
            if r.text is None:
                continue
            if r.gt_path not in gt_cache:
                gt_cache[r.gt_path] = read_text(fix_path(r.gt_path))
            ref_raw = gt_cache[r.gt_path]
            rec = {"source_csv": path.name, "configuration": r.configuration, "format": r.format,
                   "filename": r.filename, "seconds": pd.to_numeric(r.seconds, errors="coerce")}
            for lvl in ("N0", "N1", "N2"):
                ref, hyp = normalize(ref_raw, lvl), normalize(r.text, lvl)
                rw, hw = ref.split(), hyp.split()
                rec[f"ref_chars_{lvl}"] = len(ref)
                rec[f"char_err_{lvl}"] = edit_distance(ref, hyp)
                rec[f"ref_words_{lvl}"] = len(rw)
                rec[f"word_err_{lvl}"] = edit_distance(rw, hw)
                if lvl == "N1":
                    rec["word_err_BoW"] = bag_of_words_errors(rw, hw)
            for lvl in ("N0", "N1", "N2"):
                rec[f"CER_{lvl}"] = rec[f"char_err_{lvl}"] / max(1, rec[f"ref_chars_{lvl}"])
                rec[f"WER_{lvl}"] = rec[f"word_err_{lvl}"] / max(1, rec[f"ref_words_{lvl}"])
            rec["WER_BoW"] = rec["word_err_BoW"] / max(1, rec["ref_words_N1"])
            rows.append(rec)

    per = pd.DataFrame(rows)
    tag = f"_{args.out_tag}" if args.out_tag else ""
    REPORTS_V2.mkdir(parents=True, exist_ok=True)
    per.to_csv(REPORTS_V2 / f"ocr_eval_per_receipt{tag}.csv", index=False, encoding="utf-8-sig")

    def summarise(g):
        out = {"receipts": len(g)}
        for lvl in ("N0", "N1", "N2"):
            out[f"CER_{lvl}"] = g[f"char_err_{lvl}"].sum() / g[f"ref_chars_{lvl}"].sum()   # mikro
            out[f"WER_{lvl}"] = g[f"word_err_{lvl}"].sum() / g[f"ref_words_{lvl}"].sum()
        out["WER_BoW"] = g["word_err_BoW"].sum() / g["ref_words_N1"].sum()
        out["CER_N1_median_receipt"] = g["CER_N1"].median()                                # makro
        out["sec_mean"] = g["seconds"].mean()
        out["sec_median"] = g["seconds"].median()
        return pd.Series(out)

    by_fmt = per.groupby(["configuration", "format"]).apply(summarise, include_groups=False).reset_index()
    overall = per.groupby("configuration").apply(summarise, include_groups=False).reset_index()
    overall.insert(1, "format", "ALL")
    summary = pd.concat([by_fmt, overall]).sort_values(["configuration", "format"])
    summary.to_csv(REPORTS_V2 / f"ocr_eval_summary{tag}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    cols = ["configuration", "format", "receipts", "CER_N0", "CER_N1", "CER_N2", "WER_N1", "WER_N2", "WER_BoW", "sec_mean"]
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nCER/WER = mikro (total edit / total karakter atau kata referensi) per konfigurasi x format.")
    print("Tersimpan di", REPORTS_V2)


if __name__ == "__main__":
    main()
