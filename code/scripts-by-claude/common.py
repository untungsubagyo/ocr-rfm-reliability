"""Fungsi bersama untuk script di folder scripts-by-claude.

Semua script di folder ini TIDAK menimpa hasil lama di results/ dan reports/.
Keluaran baru ditulis ke results_v2/ dan reports_v2/.
"""
from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Bisa dialihkan lewat variabel lingkungan (mis. untuk uji coba) tanpa mengubah kode.
RESULTS_V2 = Path(os.environ.get("PDP_RESULTS_V2", ROOT / "results_v2"))
REPORTS_V2 = Path(os.environ.get("PDP_REPORTS_V2", ROOT / "reports_v2"))
DEFAULT_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

# F1 dan F2 berasal dari dua toko di alamat yang sama (Tayu, Pati);
# F3 berasal dari toko di Blora. Dipakai sama seperti scripts/evaluate_rfm_all.py.
NAMESPACE = {"F1": "TAYU", "F2": "TAYU", "F3": "BLORA"}


def rel(path: Path) -> str:
    """Path relatif terhadap ROOT bila memungkinkan (untuk CSV yang portabel)."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def fix_path(p: str) -> Path:
    """Ubah path relatif ber-backslash dari manifest menjadi Path absolut."""
    p = Path(str(p).replace("\\", "/"))
    return p if p.is_absolute() else ROOT / p


def read_text(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8-sig", errors="replace")


# ---------------------------------------------------------------- normalisasi
DECOR = re.compile(r"[-_=~|!\s]{3,}")


def norm_lines(text: str, case_fold: bool = True) -> list[str]:
    """Baris teks setelah NFKC, (opsional) huruf besar, buang garis dekoratif,
    dan rapatkan spasi. Sama dengan normalize() di scripts/evaluate_*.py."""
    text = unicodedata.normalize("NFKC", str(text or ""))
    if case_fold:
        text = text.upper()
    out = []
    for line in text.replace("\r", "\n").split("\n"):
        line = line.strip()
        if not line or re.fullmatch(r"[-_=~|\s]{3,}", line):
            continue
        out.append(re.sub(r"\s+", " ", line))
    return out


def normalize(text: str, level: str = "N1") -> str:
    """Tingkat normalisasi yang dilaporkan di naskah.

    N0 : NFKC + rapatkan spasi saja (case-sensitive, garis dekoratif tetap).
    N1 : N0 + huruf besar + buang baris dekoratif (dipakai pada naskah saat ini).
    N2 : N1 + seluruh token kata diurutkan alfabetis (tidak sensitif urutan baca
         maupun pemecahan baris; dipakai sebagai analisis sensitivitas).
    """
    if level == "N0":
        t = unicodedata.normalize("NFKC", str(text or ""))
        return re.sub(r"\s+", " ", t).strip()
    lines = norm_lines(text, case_fold=True)
    if level == "N2":
        return " ".join(sorted(" ".join(lines).split()))
    return " ".join(lines)


# --------------------------------------------------------------- edit distance
try:
    from rapidfuzz.distance import Levenshtein as _Lev

    def edit_distance(a, b) -> int:
        return int(_Lev.distance(a, b))
except ImportError:  # pragma: no cover
    def edit_distance(a, b) -> int:
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            cur = [i]
            for j, y in enumerate(b, 1):
                cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
            prev = cur
        return prev[-1]


def bag_of_words_errors(ref_words: list[str], hyp_words: list[str]) -> int:
    """Kesalahan kata tanpa memperhatikan urutan: max(|R|,|H|) - |R ∩ H| (multiset).
    Dipakai sebagai pelengkap WER untuk melihat pengaruh urutan baca."""
    from collections import Counter

    common = sum((Counter(ref_words) & Counter(hyp_words)).values())
    return max(len(ref_words), len(hyp_words)) - common


# ---------------------------------------------------------------- run CSV
def load_runs(path: Path) -> pd.DataFrame:
    """Baca CSV hasil OCR (format Tesseract dengan ocr_path atau PaddleOCR dengan
    ocr_text) dan kembalikan kolom seragam: format, filename, gt_path,
    configuration, text, seconds, status."""
    path = Path(path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "configuration" not in df.columns:
        if "psm" in df.columns:
            lang = df["lang"] if "lang" in df.columns else "eng"
            df["configuration"] = "Tesseract " + lang + " PSM " + df["psm"].str.replace(r"\.0$", "", regex=True)
        else:
            df["configuration"] = "PaddleOCR"
    texts = []
    for _, r in df.iterrows():
        if str(r.get("status", "ok")).lower() != "ok":
            texts.append(None)
        elif "ocr_text" in df.columns:
            texts.append(r["ocr_text"])
        else:
            texts.append(read_text(fix_path(r["ocr_path"])))
    df["text"] = texts
    if "seconds" not in df.columns:
        df["seconds"] = ""
    return df


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Interval kepercayaan Wilson 95% untuk proporsi k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return max(0.0, centre - half), min(1.0, centre + half)
