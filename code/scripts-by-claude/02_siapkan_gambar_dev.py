"""Siapkan gambar subset pengembangan dengan prosedur yang SAMA dengan 300 gambar
evaluasi: koreksi orientasi EXIF (+ rotasi manual bila perlu) lalu sisi terpanjang
maksimum 1.600 piksel (LANCZOS, JPEG q=95). Catatan: pada 300 gambar evaluasi
seluruh rotasi manual bernilai 0 (reports/image_orientation.csv).

Jalankan dari root proyek:
    python scripts-by-claude/02_siapkan_gambar_dev.py

Keluaran: dataset/processed/images_1600_dev/<format>/<bulan>/<file>.jpg
          reports_v2/dev_contact_sheet_XX.jpg (untuk memeriksa orientasi secara visual)
Jika ada gambar yang terbalik/miring, isi kolom rotation_degrees pada
reports_v2/dev_orientation.csv (0/90/180/270), hapus folder keluaran, lalu jalankan ulang.
"""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from common import REPORTS_V2, ROOT, fix_path

DEST = ROOT / "dataset" / "processed" / "images_1600_dev"
MAX_SIDE = 1600


def main():
    samples = pd.read_csv(REPORTS_V2 / "dev_samples.csv", dtype=str, keep_default_na=False)
    orient_csv = REPORTS_V2 / "dev_orientation.csv"
    if orient_csv.exists():
        rot = pd.read_csv(orient_csv, dtype=str).set_index("filename")["rotation_degrees"].astype(int).to_dict()
    else:
        rot = {}
    thumbs, rows = [], []
    for i, r in enumerate(samples.itertuples(), 1):
        src = fix_path(r.image_path)
        dst = DEST / r.format / r.month / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        angle = rot.get(r.filename, 0)
        with Image.open(src) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
            if angle:
                img = img.rotate(angle, expand=True)
            img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
            img.save(dst, "JPEG", quality=95)
            t = img.copy()
            t.thumbnail((240, 280))
            tile = Image.new("RGB", (270, 330), "white")
            tile.paste(t, ((270 - t.width) // 2, 5))
            ImageDraw.Draw(tile).text((8, 290), r.filename, fill="black")
            thumbs.append(tile)
        rows.append({"filename": r.filename, "rotation_degrees": angle})
        if i % 25 == 0:
            print(f"{i}/{len(samples)}", flush=True)
    if not orient_csv.exists():
        pd.DataFrame(rows).to_csv(orient_csv, index=False, encoding="utf-8-sig")
    for start in range(0, len(thumbs), 20):
        sheet = Image.new("RGB", (4 * 270, 5 * 330), "#dddddd")
        for j, tile in enumerate(thumbs[start:start + 20]):
            sheet.paste(tile, ((j % 4) * 270, (j // 4) * 330))
        sheet.save(REPORTS_V2 / f"dev_contact_sheet_{start // 20 + 1:02d}.jpg", quality=85)
    print("Selesai:", len(samples), "gambar ->", DEST)
    print("Periksa contact sheet di", REPORTS_V2)


if __name__ == "__main__":
    main()
