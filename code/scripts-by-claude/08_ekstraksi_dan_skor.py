"""Terapkan parser berbasis aturan yang DIBEKUKAN (fungsi extract() dari
scripts/extract_entities.py, tanpa perubahan) pada hasil OCR mana pun, lalu hitung
akurasi exact-match per atribut (Reviewer poin 3(1) dan 3(2)).

Tiga kegunaan:
  1. Hasil OCR baru (Tesseract ind / ind+eng / pra-proses) dibandingkan secara adil.
  2. Subset PENGEMBANGAN (--split dev): akurasi parser di data yang tidak dipakai
     untuk evaluasi -> bukti ada/tidaknya overfitting aturan.
  3. --oracle: parser diterapkan pada TRANSKRIPSI REFERENSI (teks sempurna) ->
     batas atas kinerja parser; selisihnya dengan hasil OCR = kontribusi galat OCR.

Contoh (dari root proyek):
    python scripts-by-claude/08_ekstraksi_dan_skor.py --split eval --oracle
    python scripts-by-claude/08_ekstraksi_dan_skor.py --split dev --oracle

Keluaran: reports_v2/entity_eval_detail_<split>.csv, reports_v2/entity_eval_summary_<split>.csv
"""
import argparse
import importlib.util
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

from common import REPORTS_V2, RESULTS_V2, ROOT, fix_path, load_runs, read_text, wilson_ci

FIELDS = ("customer_id", "transaction_date", "total_amount")


def load_extract():
    spec = importlib.util.spec_from_file_location("ee", ROOT / "scripts" / "extract_entities.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.extract


def norm(v, field):
    s = "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()
    if s.lower() in ("", "nan", "none"):
        return ""
    if field == "total_amount":
        try:
            return str(int(Decimal(s)))
        except (InvalidOperation, ValueError):
            return s
    return s.upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["eval", "dev"], default="eval")
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--oracle", action="store_true", help="tambahkan parser pada transkripsi referensi")
    args = ap.parse_args()
    extract = load_extract()

    if args.runs:
        runs = [Path(p) if Path(p).is_absolute() else ROOT / p for p in args.runs]
    elif args.split == "eval":
        runs = [ROOT / "results" / "tesseract" / "runs_full_1600.csv",
                ROOT / "results" / "paddleocr" / "runs_full_1600.csv"]
        runs += sorted((RESULTS_V2 / "tesseract").glob("runs_eval_*.csv"))
    else:
        runs = sorted((RESULTS_V2 / "tesseract").glob("runs_dev_*.csv"))
        runs += sorted((RESULTS_V2 / "paddleocr").glob("runs_dev*.csv"))
    runs = [p for p in runs if p.is_file() and "_pilot" not in p.stem]

    ref = pd.read_csv(REPORTS_V2 / f"reference_attributes_{args.split}.csv", dtype=str, keep_default_na=False)
    ref = ref.set_index("filename")

    frames = []
    for path in runs:
        df = load_runs(path)
        if path.parent.parent.name == "results" and path.parent.name == "tesseract":
            df["configuration"] = "Tesseract eng raw PSM " + df["psm"].str.replace(r"\.0$", "", regex=True)
        frames.append(df[["configuration", "format", "filename", "text"]])
        print(f"{path.relative_to(ROOT)}: {sorted(df['configuration'].unique())}")
    if args.oracle:
        o = ref.reset_index()[["format", "filename", "gt_path"]].copy()
        o["text"] = [read_text(fix_path(p)) for p in o["gt_path"]]
        o["configuration"] = "Parser on reference text (oracle)"
        frames.append(o[["configuration", "format", "filename", "text"]])
    if not frames:
        raise SystemExit("Tidak ada input. Jalankan OCR terlebih dahulu.")
    allp = pd.concat(frames, ignore_index=True)

    detail = []
    for r in allp.itertuples():
        if r.filename not in ref.index:
            raise SystemExit(f"{r.filename} tidak ada di referensi {args.split}")
        g = ref.loc[r.filename]
        pred = extract(r.text) if r.text is not None else dict.fromkeys(FIELDS)
        rec = {"configuration": r.configuration, "format": r.format, "filename": r.filename}
        for f in FIELDS:
            p, t = norm(pred[f], f), norm(g[f], f)
            rec[f"pred_{f}"], rec[f"gt_{f}"] = p, t
            rec[f"{f}_correct"] = bool(p) and p == t
        rec["complete_record_correct"] = all(rec[f"{f}_correct"] for f in FIELDS)
        amt = pd.to_numeric(rec["pred_total_amount"], errors="coerce")
        rec["usable"] = bool(rec["pred_customer_id"]) and bool(rec["pred_transaction_date"]) and pd.notna(amt) and amt > 0
        detail.append(rec)
    detail = pd.DataFrame(detail)

    def summ(g):
        n = len(g)
        out = {"n": n}
        for col in [f"{f}_correct" for f in FIELDS] + ["complete_record_correct", "usable"]:
            k = int(g[col].sum())
            lo, hi = wilson_ci(k, n)
            name = col.replace("_correct", "")
            out[f"{name}_acc"] = k / n
            out[f"{name}_ci95"] = f"[{lo:.3f}, {hi:.3f}]"
        return pd.Series(out)

    by_fmt = detail.groupby(["configuration", "format"]).apply(summ, include_groups=False).reset_index()
    tot = detail.groupby("configuration").apply(summ, include_groups=False).reset_index()
    tot.insert(1, "format", "ALL")
    summary = pd.concat([by_fmt, tot]).sort_values(["configuration", "format"])
    REPORTS_V2.mkdir(parents=True, exist_ok=True)
    detail.to_csv(REPORTS_V2 / f"entity_eval_detail_{args.split}.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(REPORTS_V2 / f"entity_eval_summary_{args.split}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    cols = ["configuration", "format", "n", "customer_id_acc", "transaction_date_acc",
            "total_amount_acc", "complete_record_acc", "complete_record_ci95", "usable_acc"]
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("Tersimpan di", REPORTS_V2)


if __name__ == "__main__":
    main()
