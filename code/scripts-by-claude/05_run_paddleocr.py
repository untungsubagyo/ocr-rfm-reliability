"""Jalankan PaddleOCR dengan konfigurasi yang SAMA seperti scripts/run_paddleocr_1600.py,
tetapi dengan pencatatan waktu yang dipisah (Reviewer poin 3(4)):
    - waktu inisialisasi/pemuatan model (sekali)
    - waktu warm-up (prediksi pertama, tidak dihitung)
    - waktu prediksi per struk (tanpa pemuatan model)

Juga dipakai untuk menjalankan PaddleOCR pada subset pengembangan (--split dev).

Contoh (dari root proyek, di lingkungan yang sudah ter-install paddleocr):
    python scripts-by-claude/05_run_paddleocr.py --split eval --limit 10           # benchmark waktu
    python scripts-by-claude/05_run_paddleocr.py --split eval --limit 10 --mkldnn  # bandingkan oneDNN aktif
    python scripts-by-claude/05_run_paddleocr.py --split dev                        # OCR subset dev

Keluaran:
    results_v2/paddleocr/<split>[_tag]/texts/<file>.txt
    results_v2/paddleocr/runs_<split>[_tag].csv      (kolom ocr_text seperti versi lama)
    results_v2/paddleocr/timing_<split>[_tag].txt    (ringkasan waktu)
"""
import argparse
import os
import platform
import statistics
import sys
import time

import pandas as pd

from common import REPORTS_V2, RESULTS_V2, ROOT, fix_path, rel


def extract_text(result):
    lines, scores = [], []
    for item in result:
        data = item.json
        data = data.get("res", data)
        lines.extend(str(s) for s in data.get("rec_texts", []))
        scores.extend(float(s) for s in data.get("rec_scores", []))
    return lines, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["eval", "dev"], default="eval")
    ap.add_argument("--limit", type=int, default=None, help="N gambar pertama per format")
    ap.add_argument("--mkldnn", action="store_true", help="aktifkan oneDNN (versi lama: nonaktif)")
    ap.add_argument("--threads", type=int, default=None, help="cpu_threads PaddleOCR (default bawaan)")
    ap.add_argument("--tag", default="", help="akhiran nama keluaran, mis. mkldnn")
    args = ap.parse_args()

    if not args.mkldnn:
        os.environ["FLAGS_use_mkldnn"] = "0"
    from paddleocr import PaddleOCR  # impor setelah flag lingkungan diset

    if args.split == "eval":
        manifest = ROOT / "reports" / "selected_samples.csv"
        img_root = ROOT / "dataset" / "processed" / "images_1600"
    else:
        manifest = REPORTS_V2 / "dev_samples.csv"
        img_root = ROOT / "dataset" / "processed" / "images_1600_dev"
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False).sort_values(["format", "month", "filename"])
    if args.limit:
        df = df.groupby("format", sort=True).head(args.limit)

    # Run dengan --limit diberi akhiran _pilot agar tidak ikut terbaca oleh script 06/08.
    name = args.split + (f"_{args.tag}" if args.tag else "") + ("_pilot" if args.limit else "")
    out_dir = RESULTS_V2 / "paddleocr"
    text_dir = out_dir / name / "texts"
    text_dir.mkdir(parents=True, exist_ok=True)

    kwargs = dict(lang="en", device="cpu", use_doc_orientation_classify=False,
                  use_doc_unwarping=False, use_textline_orientation=False,
                  enable_mkldnn=args.mkldnn)
    if args.threads:
        kwargs["cpu_threads"] = args.threads
    t0 = time.perf_counter()
    ocr = PaddleOCR(**kwargs)
    init_s = time.perf_counter() - t0
    print(f"Inisialisasi model: {init_s:.2f} s", flush=True)

    first = img_root / df.iloc[0]["format"] / df.iloc[0]["month"] / fix_path(df.iloc[0]["image_path"]).name
    t0 = time.perf_counter()
    try:
        ocr.predict(str(first))
    except NotImplementedError as e:
        if not args.mkldnn:
            raise
        # PP-OCRv6 + oneDNN pada Paddle 3.x (PIR) belum didukung: catat sebagai bukti, lalu berhenti.
        msg = (f"oneDNN GAGAL: {type(e).__name__}: {str(e).splitlines()[0]}\n"
               f"Inisialisasi model: {init_s:.2f} s\n"
               "Kesimpulan: oneDNN tidak kompatibel dengan model PP-OCRv6 pada versi Paddle ini;\n"
               "eksperimen utama memakai oneDNN nonaktif (FLAGS_use_mkldnn=0).\n")
        (out_dir / f"timing_{name}.txt").write_text(msg, encoding="utf-8")
        print("\n" + msg + f"Dicatat di {rel(out_dir / f'timing_{name}.txt')}", flush=True)
        sys.exit(2)
    warm_s = time.perf_counter() - t0
    print(f"Warm-up (tidak dihitung): {warm_s:.2f} s", flush=True)

    rows = []
    for idx, r in enumerate(df.itertuples(), 1):
        image = img_root / r.format / r.month / fix_path(r.image_path).name
        row = {"format": r.format, "month": r.month, "filename": r.filename, "gt_path": r.gt_path,
               "image_path": rel(image), "configuration": "PaddleOCR", "status": "ok",
               "seconds": "", "n_lines": 0, "mean_confidence": "", "ocr_text": "", "error": ""}
        try:
            t0 = time.perf_counter()
            pred = ocr.predict(str(image))
            sec = time.perf_counter() - t0
            lines, scores = extract_text(pred)
            text = "\n".join(lines)
            (text_dir / f"{r.filename}.txt").write_text(text, encoding="utf-8")
            row.update(seconds=round(sec, 4), n_lines=len(lines), ocr_text=text,
                       mean_confidence=round(sum(scores) / len(scores), 6) if scores else "")
        except Exception as exc:  # noqa: BLE001
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
        rows.append(row)
        print(f"{idx}/{len(df)} {r.filename} {row['seconds']} s", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / f"runs_{name}.csv", index=False, encoding="utf-8-sig")
    secs = pd.to_numeric(out["seconds"], errors="coerce").dropna().tolist()
    summary = [
        f"split={args.split} n={len(secs)} mkldnn={args.mkldnn} threads={args.threads or 'default'}",
        f"CPU logis={os.cpu_count()} | {platform.processor()}",
        f"Inisialisasi model (sekali): {init_s:.2f} s",
        f"Warm-up prediksi pertama   : {warm_s:.2f} s",
        f"Prediksi per struk (tanpa pemuatan model): mean={statistics.mean(secs):.2f} s, "
        f"median={statistics.median(secs):.2f} s, min={min(secs):.2f} s, max={max(secs):.2f} s",
    ]
    (out_dir / f"timing_{name}.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print("Laporan:", out_dir / f"runs_{name}.csv")


if __name__ == "__main__":
    main()
