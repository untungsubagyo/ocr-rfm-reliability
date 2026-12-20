"""
12_diagram_alur.py - Membuat Figure 1 (alur penelitian) sebagai PNG 300 dpi.

Hanya memakai Pillow dan font Times New Roman bawaan Windows (sesuai template Sistemasi).
Keluaran: reports_v2/figure1_research_workflow.png  (lebar 16 cm pada 300 dpi)

Pemakaian:
    python scripts-by-claude/12_diagram_alur.py
    python scripts-by-claude/12_diagram_alur.py --out Sistemasi/Figure1.png
Teks kotak dapat diubah langsung pada daftar BANDS di bawah.
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from common import REPORTS_V2, ROOT

FONT_DIR = Path(r"C:\Windows\Fonts")
W = 1890                      # 16 cm @ 300 dpi
MARGIN = 30
COLS = [330, 945, 1560]       # pusat kolom
BOX_W = 560
FS, FS_BAND = 34, 36
LINE_H = 42
PAD = 20
GAP = 90                      # jarak antar-band
BAND_HEAD = 58
INK, GREY, FILL, BAND_FILL = (0, 0, 0), (90, 90, 90), (255, 255, 255), (238, 238, 238)
REF_FILL = (250, 250, 250)

# Tiap kotak: (kolom, judul tebal, [baris isi], kotak referensi?)
BANDS = [
    ("Data preparation", [
        (0, "Receipt data", ["463 image–transcription pairs", "three formats (F1, F2, F3)",
                             "Jan–Mar 2023"], False),
        (1, "Sampling (seed 42)", ["evaluation set: 300 (100/format)",
                                   "development set: 163"], False),
        (2, "Image preparation", ["manual rotation to upright", "max. side 1,600 px"], False),
    ]),
    ("Level 1 – Text recognition", [
        (0, "OCR execution", ["Tesseract 5.5.3, PSM 3/4/6", "(eng; ind, ind+eng, preproc.)",
                              "PaddleOCR PP-OCRv6"], False),
        (1, "Recognition evaluation", ["CER and WER (N1)", "sensitivity: N2, bag-of-words",
                                       "processing time"], False),
        (2, "Reference transcriptions", ["exported from POS", "manually verified vs. images"], True),
    ]),
    ("Level 2 – Transaction extraction", [
        (0, "Frozen rule-based parser", ["customer ID, date, amount", "same rules for all",
                                         "configurations"], False),
        (1, "Field-level validation", ["exact-match accuracy", "complete-record accuracy",
                                       "transaction usability"], False),
        (2, "Reference attributes", ["from POS reference text", "second annotator (n = 30)"], True),
    ]),
    ("Level 3 – RFM aggregation", [
        (0, "Identity matching", ["key: (namespace, ID)", "TAYU = F1+F2; BLORA = F3"], False),
        (1, "RFM aggregation", ["Recency, Frequency, Monetary", "t_ref = 1 April 2023"], False),
        (2, "Fidelity evaluation", ["coverage, spurious customers", "exact RFM accuracy, MAE"], False),
    ]),
]
FOOTER = "Statistical analysis: 95% Wilson confidence intervals; exact McNemar test with Holm correction"


def font(bold=False, size=FS):
    name = "timesbd.ttf" if bold else "times.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


def arrow(d, pts, color=INK, width=4, head=16):
    d.line(pts, fill=color, width=width, joint="curve")
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    if x0 == x1:
        s = 1 if y1 > y0 else -1
        tri = [(x1, y1), (x1 - head * 0.6, y1 - s * head), (x1 + head * 0.6, y1 - s * head)]
    else:
        s = 1 if x1 > x0 else -1
        tri = [(x1, y1), (x1 - s * head, y1 - head * 0.6), (x1 - s * head, y1 + head * 0.6)]
    d.polygon(tri, fill=color)


def label(d, xy, text, size=28):
    f = font(False, size)
    w = d.textlength(text, font=f)
    x, y = xy
    d.rectangle([x - w / 2 - 6, y - size / 2 - 4, x + w / 2 + 6, y + size / 2 + 4], fill=(255, 255, 255))
    d.text((x, y), text, font=f, fill=GREY, anchor="mm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPORTS_V2 / "figure1_research_workflow.png"))
    args = ap.parse_args()

    box_h = PAD * 2 + LINE_H * (1 + max(len(b[2]) for _, bs in BANDS for b in bs))
    band_h = BAND_HEAD + box_h + 30
    H = MARGIN * 2 + len(BANDS) * band_h + (len(BANDS) - 1) * GAP + GAP // 2 + 70
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)

    boxes = {}
    y = MARGIN
    for bi, (title, bs) in enumerate(BANDS):
        d.rounded_rectangle([MARGIN, y, W - MARGIN, y + band_h], radius=18, fill=BAND_FILL)
        d.text((MARGIN + 22, y + 12), title, font=font(True, FS_BAND), fill=INK)
        by = y + BAND_HEAD
        for col, head, lines, ref in bs:
            cx = COLS[col]
            x0, x1 = cx - BOX_W // 2, cx + BOX_W // 2
            d.rounded_rectangle([x0, by, x1, by + box_h], radius=12,
                                fill=REF_FILL if ref else FILL, outline=INK, width=3)
            if ref:  # tanda kotak referensi: garis ganda di kiri
                d.line([(x0 + 10, by + 10), (x0 + 10, by + box_h - 10)], fill=INK, width=3)
            n = 1 + len(lines)
            ty = by + box_h / 2 - n * LINE_H / 2 + LINE_H / 2
            d.text((cx, ty), head, font=font(True), fill=INK, anchor="mm")
            for i, ln in enumerate(lines, 1):
                d.text((cx, ty + i * LINE_H), ln, font=font(), fill=INK, anchor="mm")
            boxes[(bi, col)] = (x0, by, x1, by + box_h)
        y += band_h + GAP

    def L(b): return boxes[b][0]
    def R(b): return boxes[b][2]
    def T(b): return boxes[b][1]
    def B(b): return boxes[b][3]
    def CY(b): return (boxes[b][1] + boxes[b][3]) // 2
    def CX(b): return (boxes[b][0] + boxes[b][2]) // 2

    # alur dalam band (kiri -> kanan)
    for bi in (0, 3):
        arrow(d, [(R((bi, 0)), CY((bi, 0))), (L((bi, 1)), CY((bi, 1)))])
        arrow(d, [(R((bi, 1)), CY((bi, 1))), (L((bi, 2)), CY((bi, 2)))])
    for bi in (1, 2):
        arrow(d, [(R((bi, 0)), CY((bi, 0))), (L((bi, 1)), CY((bi, 1)))])
        arrow(d, [(L((bi, 2)), CY((bi, 2))), (R((bi, 1)), CY((bi, 1)))])  # referensi -> evaluasi

    # antar-band
    # Panah ke kolom pertama masuk dekat sisi kanan kotak agar tidak menabrak judul band.
    def EX(b): return R(b) - 40 if b[1] == 0 else CX(b)

    def elbow(src, dst, text):
        mid = B(src) + (T(dst) - B(src)) // 2
        arrow(d, [(CX(src), B(src)), (CX(src), mid), (EX(dst), mid), (EX(dst), T(dst))])
        label(d, ((CX(src) + EX(dst)) // 2, mid), text)

    elbow((0, 2), (1, 0), "prepared images")
    arrow(d, [(EX((1, 0)), B((1, 0))), (EX((2, 0)), T((2, 0)))])
    label(d, (EX((1, 0)), (B((1, 0)) + T((2, 0))) // 2), "OCR text")
    elbow((2, 1), (3, 0), "usable records")
    arrow(d, [(CX((2, 2)), B((2, 2))), (CX((3, 2)), T((3, 2)))])
    label(d, (CX((2, 2)), (B((2, 2)) + T((3, 2))) // 2), "reference RFM profiles")

    fy = y - GAP + GAP // 2 + 10
    d.rounded_rectangle([MARGIN, fy, W - MARGIN, fy + 60], radius=12, outline=INK, width=2)
    d.text((W // 2, fy + 30), FOOTER, font=font(False, 30), fill=INK, anchor="mm")

    img = img.crop((0, 0, W, fy + 60 + MARGIN))
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, dpi=(300, 300))
    print(f"Disimpan: {out} ({img.width}x{img.height} px, 300 dpi = "
          f"{img.width / 300 * 2.54:.1f} x {img.height / 300 * 2.54:.1f} cm)")


if __name__ == "__main__":
    main()
