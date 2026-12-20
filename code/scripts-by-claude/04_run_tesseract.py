"""Jalankan Tesseract dengan model bahasa & pra-pemrosesan yang dapat dipilih
(Reviewer poin 3(1) dan 3(4)).

Prasyarat: ind.traineddata ada di C:\\Program Files\\Tesseract-OCR\\tessdata
(lihat LANGKAH_PERBAIKAN_METODE.md langkah 2).

Contoh (dari root proyek):
    python scripts-by-claude/04_run_tesseract.py --lang ind
    python scripts-by-claude/04_run_tesseract.py --lang ind+eng
    python scripts-by-claude/04_run_tesseract.py --lang ind --pre
    python scripts-by-claude/04_run_tesseract.py --lang eng --pre
    python scripts-by-claude/04_run_tesseract.py --lang ind --split dev
    python scripts-by-claude/04_run_tesseract.py --lang ind --limit 15     # uji coba

Keluaran:
    results_v2/tesseract/<split>/<lang>_<raw|pre>/psm_<n>/<format>/<bulan>/<file>.txt
    results_v2/tesseract/runs_<split>_<lang>_<raw|pre>.csv
Catatan waktu: pytesseract memanggil tesseract.exe untuk setiap gambar, sehingga
waktu per struk SUDAH termasuk pemuatan model bahasa.
"""
import argparse
import time

import pandas as pd
import pytesseract
from PIL import Image

from common import DEFAULT_TESSERACT, REPORTS_V2, RESULTS_V2, ROOT, fix_path, rel

PSMS = (3, 4, 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="ind", help="eng, ind, atau ind+eng")
    ap.add_argument("--pre", action="store_true", help="pakai gambar hasil 03_preproses_tesseract.py")
    ap.add_argument("--split", choices=["eval", "dev"], default="eval")
    ap.add_argument("--psm", type=int, nargs="+", default=list(PSMS))
    ap.add_argument("--limit", type=int, default=None, help="uji coba: N gambar pertama per format")
    ap.add_argument("--tesseract-cmd", default=str(DEFAULT_TESSERACT))
    args = ap.parse_args()
    pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd

    available = pytesseract.get_languages(config="")
    for code in args.lang.split("+"):
        if code not in available:
            raise SystemExit(f"Model bahasa '{code}' belum ada di tessdata. Tersedia: {available}")

    if args.split == "eval":
        manifest = ROOT / "reports" / "selected_samples.csv"
        img_root = ROOT / "dataset" / "processed" / ("images_tess_pre" if args.pre else "images_1600")
    else:
        manifest = REPORTS_V2 / "dev_samples.csv"
        img_root = ROOT / "dataset" / "processed" / ("images_tess_pre_dev" if args.pre else "images_1600_dev")
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False).sort_values(["format", "month", "filename"])
    if args.limit:
        df = df.groupby("format", sort=True).head(args.limit)

    pre_tag = "pre" if args.pre else "raw"
    lang_tag = args.lang.replace("+", "-")
    out_root = RESULTS_V2 / "tesseract" / args.split / f"{lang_tag}_{pre_tag}"
    records = []
    for idx, r in enumerate(df.itertuples(), 1):
        name = fix_path(r.image_path).name
        image = img_root / r.format / r.month / name
        if args.pre:
            image = image.with_suffix(".png")
        if not image.is_file():
            raise FileNotFoundError(image)
        for psm in args.psm:
            dst = out_root / f"psm_{psm}" / r.format / r.month / f"{r.filename}.txt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            status, error = "ok", ""
            start = time.perf_counter()
            try:
                with Image.open(image) as im:
                    text = pytesseract.image_to_string(im, lang=args.lang, config=f"--oem 1 --psm {psm}")
                dst.write_text(text, encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                status, error = "error", f"{type(exc).__name__}: {exc}"
            seconds = time.perf_counter() - start
            records.append({
                "format": r.format, "month": r.month, "filename": r.filename, "gt_path": r.gt_path,
                "psm": psm, "lang": args.lang, "preprocessing": pre_tag,
                "configuration": f"Tesseract {args.lang} {pre_tag} PSM {psm}",
                "ocr_path": rel(dst), "seconds": round(seconds, 4), "status": status, "error": error,
            })
        print(f"{idx}/{len(df)} {r.filename}", flush=True)

    suffix = "_pilot" if args.limit else ""
    report = RESULTS_V2 / "tesseract" / f"runs_{args.split}_{lang_tag}_{pre_tag}{suffix}.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(records)
    out.to_csv(report, index=False, encoding="utf-8-sig")
    print(f"Selesai: {len(out)} run; gagal: {(out.status != 'ok').sum()}")
    print(out.groupby("psm")["seconds"].describe()[["mean", "50%", "min", "max"]].round(3).to_string())
    print("Laporan:", report)


if __name__ == "__main__":
    main()
