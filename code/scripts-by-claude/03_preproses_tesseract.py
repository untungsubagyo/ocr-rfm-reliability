"""Varian pra-pemrosesan KHUSUS Tesseract (Reviewer poin 3(1)).

Tesseract sensitif terhadap kontras, kemiringan, dan tinggi huruf. Script ini
membuat salinan gambar 1.600 px dengan langkah:
    1. grayscale
    2. upscale 2x (INTER_CUBIC) agar tinggi huruf mendekati ~30 px
    3. deskew (sudut dari minAreaRect piksel teks, dibatasi +/-10 derajat)
    4. binarisasi Otsu (setelah median blur 3x3)

Jalankan dari root proyek:
    python scripts-by-claude/03_preproses_tesseract.py                    # 300 evaluasi
    python scripts-by-claude/03_preproses_tesseract.py --split dev        # subset dev

Keluaran: dataset/processed/images_tess_pre[_dev]/<format>/<bulan>/<file>.png
          reports_v2/tesseract_preprocessing_log[_dev].csv (sudut deskew per gambar)
"""
import argparse

import cv2
import numpy as np
import pandas as pd

from common import REPORTS_V2, ROOT, fix_path

MAX_SKEW = 10.0


def deskew_angle(gray: np.ndarray) -> float:
    """Metode profil proyeksi: pilih sudut (-MAX_SKEW..MAX_SKEW, langkah 0,5 derajat)
    yang memaksimalkan variansi jumlah piksel teks per baris."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    inv = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = inv.shape
    best, best_score = 0.0, -1.0
    for angle in np.arange(-MAX_SKEW, MAX_SKEW + 0.01, 0.5):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1.0)
        rot = cv2.warpAffine(inv, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        score = float(np.var(rot.sum(axis=1)))
        if score > best_score:
            best, best_score = float(angle), score
    return best


def process(path, scale: float):
    data = np.fromfile(str(path), dtype=np.uint8)  # aman untuk path Windows
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if scale != 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    angle = deskew_angle(gray)
    if angle:
        h, w = gray.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        gray = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.medianBlur(gray, 3)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return binary, angle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["eval", "dev"], default="eval")
    ap.add_argument("--scale", type=float, default=2.0)
    args = ap.parse_args()
    if args.split == "eval":
        manifest = ROOT / "reports" / "selected_samples.csv"
        src_root = ROOT / "dataset" / "processed" / "images_1600"
        dst_root = ROOT / "dataset" / "processed" / "images_tess_pre"
        log = REPORTS_V2 / "tesseract_preprocessing_log.csv"
    else:
        manifest = REPORTS_V2 / "dev_samples.csv"
        src_root = ROOT / "dataset" / "processed" / "images_1600_dev"
        dst_root = ROOT / "dataset" / "processed" / "images_tess_pre_dev"
        log = REPORTS_V2 / "tesseract_preprocessing_log_dev.csv"
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    rows = []
    for i, r in enumerate(df.itertuples(), 1):
        name = fix_path(r.image_path).name
        src = src_root / r.format / r.month / name
        if not src.is_file():
            raise FileNotFoundError(src)
        out, angle = process(src, args.scale)
        dst = (dst_root / r.format / r.month / name).with_suffix(".png")
        dst.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", out)
        buf.tofile(str(dst))
        rows.append({"filename": r.filename, "deskew_angle": round(angle, 3),
                     "height": out.shape[0], "width": out.shape[1]})
        if i % 50 == 0:
            print(f"{i}/{len(df)}", flush=True)
    REPORTS_V2.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(log, index=False, encoding="utf-8-sig")
    angles = pd.DataFrame(rows)["deskew_angle"]
    print(f"Selesai {len(rows)} gambar -> {dst_root}")
    print(f"Gambar yang di-deskew: {(angles != 0).sum()} | |sudut| rata-rata: {angles.abs().mean():.2f} derajat")


if __name__ == "__main__":
    main()
