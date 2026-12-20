"""13_paket_rilis.py - Susun paket rilis publik (GitHub/Zenodo) yang aman.

Yang dilakukan (file sumber TIDAK diubah):
  1. Menyalin kode: scripts-by-claude/*.py dan scripts/extract_entities.py.
  2. Menyalin transkripsi referensi anonim (hasil 10_anonimisasi.py). Secara bawaan
     header toko (nama toko & alamat, baris sebelum garis "-----" pertama) diganti
     "TOKO F1/F2/F3". Pakai --pertahankan-header-toko HANYA jika pemilik toko setuju
     nama tokonya dipublikasikan.
  3. Mem-pseudonim-kan file yang masih berisi ID pelanggan asli:
       entity_eval_detail_eval.csv, entity_eval_detail_dev.csv, rfm_reference_profiles.csv
     memakai pemetaan yang SAMA dengan 10_anonimisasi.py (reports_v2/PRIVATE_id_mapping.csv):
       C#### = pelanggan referensi set evaluasi (sama dengan di transkripsi anonim)
       X#### = ID lain (pelanggan subset dev, atau ID hasil salah baca OCR)
     Kesamaan/perbedaan ID dipertahankan, jadi semua hasil identitas & RFM tetap identik.
  4. Menyalin ringkasan hasil (CSV agregat), README.md, dan reproduce.py.
  5. Memeriksa kebocoran: ID asli, nama pelanggan, nomor telepon, header toko,
     file terlarang, path lokal. Lalu menjalankan reproduce.py dan mencocokkan hasilnya
     dengan reports_v2/identity_rfm_summary.csv.

Prasyarat: 08, 09, 10 (dan sebaiknya 11) sudah dijalankan.

Contoh:
    python scripts-by-claude/13_paket_rilis.py
    python scripts-by-claude/13_paket_rilis.py --out D:/rilis_ocr_rfm --zip
    python scripts-by-claude/13_paket_rilis.py --pertahankan-header-toko
Keluaran: rilis/  (dan rilis.zip bila --zip). Folder keluaran lama dihapus dulu.
"""
import argparse
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from common import NAMESPACE, REPORTS_V2, ROOT, read_text

ANON = ROOT / "dataset" / "anonymized"
SEP = re.compile(r"-{5,}")
PHONE = re.compile(r"(?<!\d)0\d{2,3}[- .]?\d{3,4}[- .]?\d{3,5}(?!\d)")
CODE_RE = re.compile(r"^(C|X)\d{4}$")
# path lokal / nama akun komputer (pola dirangkai agar tidak mendeteksi dirinya sendiri)
LOCAL_RE = re.compile(r"[\\/]Us" + r"ers[\\/]|" + re.escape(Path.home().name), re.I)

# Ringkasan agregat yang aman (tidak memuat ID pelanggan maupun nama)
SAFE_REPORTS = [
    "ocr_eval_summary.csv", "ocr_eval_per_receipt.csv",
    "entity_eval_summary_eval.csv", "entity_eval_summary_dev.csv",
    "identity_rfm_summary.csv", "kesepakatan_anotator.csv", "namespace_check.csv",
    "tesseract_preprocessing_log.csv", "tesseract_preprocessing_log_dev.csv",
    "dev_orientation.csv", "lingkungan_eksperimen.txt", "figure1_research_workflow.png",
]
# Tidak boleh ada di paket rilis
FORBIDDEN = ["PRIVATE_id_mapping", "reference_attributes_eval", "reference_attributes_dev",
             "lembar_verifikasi", "perbedaan_untuk_adjudikasi", "dev_samples", "contact_sheet"]


def build_mapping():
    """Pemetaan (namespace, ID asli) -> kode. C#### dari 10_anonimisasi.py, sisanya X####."""
    m = pd.read_csv(REPORTS_V2 / "PRIVATE_id_mapping.csv", dtype=str, keep_default_na=False)
    mapping = {(r.namespace, r.original_id): r.pseudonym for r in m.itertuples()}
    others = set()
    for split in ["eval", "dev"]:
        d = pd.read_csv(REPORTS_V2 / f"entity_eval_detail_{split}.csv", dtype=str, keep_default_na=False)
        ns = d["format"].map(NAMESPACE)
        for col in ["gt_customer_id", "pred_customer_id"]:
            others |= {(n, i) for n, i in zip(ns, d[col]) if i != "" and (n, i) not in mapping}
    others = sorted(others)
    random.Random(2026).shuffle(others)          # urutan kode X tidak mencerminkan urutan ID asli
    mapping.update({k: f"X{i:04d}" for i, k in enumerate(others, 1)})
    return mapping


def pseudonymise_detail(split, mapping, dst):
    d = pd.read_csv(REPORTS_V2 / f"entity_eval_detail_{split}.csv", dtype=str, keep_default_na=False)
    ns = d["format"].map(NAMESPACE)
    for col in ["gt_customer_id", "pred_customer_id"]:
        d[col] = [mapping[(n, i)] if i != "" else "" for n, i in zip(ns, d[col])]
    d.to_csv(dst, index=False, encoding="utf-8")
    return d


def pseudonymise_rfm(mapping, dst):
    r = pd.read_csv(REPORTS_V2 / "rfm_reference_profiles.csv", dtype=str, keep_default_na=False)
    def conv(key):
        ns, oid = key.split("_", 1)
        return f"{ns}_{mapping[(ns, oid)]}"
    r["key"] = r["key"].map(conv)
    r.to_csv(dst, index=False, encoding="utf-8")


def mask_header(text, fmt):
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if SEP.search(line):
            return "\n".join([f"TOKO {fmt}"] + lines[i:]) + "\n"
    return text


def copy_transcriptions(dst, mask, headers):
    n = 0
    for p in sorted((ANON / "ground_truth").rglob("*.txt")):
        text = read_text(p)
        fmt = p.name[:2]
        if mask:
            first = []
            for l in text.splitlines():
                if SEP.search(l):
                    break
                first.append(l)
            headers.update(l.strip(" !") for l in first if len(l.strip(" !")) >= 6 and "Telp" not in l)
            text = mask_header(text, fmt)
        out = dst / p.relative_to(ANON)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        n += 1
    shutil.copy2(ANON / "reference_attributes.csv", dst / "reference_attributes.csv")
    return n


def leak_check(out, mapping, headers, mask):
    problems = []
    names = set()
    for split in ["eval", "dev"]:
        f = REPORTS_V2 / f"reference_attributes_{split}.csv"
        if f.exists():
            ref = pd.read_csv(f, dtype=str, keep_default_na=False)
            names |= {n.strip().upper() for n in ref["customer_name"] if len(n.strip()) >= 4}
    name_re = re.compile("|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))) if names else None
    hdr_re = re.compile("|".join(re.escape(h.upper()) for h in headers)) if (mask and headers) else None

    for p in out.rglob("*"):
        if not p.is_file():
            continue
        if any(f.lower() in p.name.lower() for f in FORBIDDEN):
            problems.append(f"file terlarang: {p.relative_to(out)}")
        if p.suffix.lower() not in {".csv", ".txt", ".md", ".py"}:
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        up = t.upper()
        if name_re and p.suffix != ".py":
            hit = name_re.search(up)
            if hit:
                problems.append(f"nama pelanggan '{hit.group(0)}' di {p.relative_to(out)}")
        if hdr_re and hdr_re.search(up):   # juga memeriksa komentar di kode
            problems.append(f"header toko masih ada di {p.relative_to(out)}")
        if p.suffix == ".txt" and PHONE.search(t):
            problems.append(f"pola nomor telepon di {p.relative_to(out)}")
        if LOCAL_RE.search(t):
            problems.append(f"path/nama lokal di {p.relative_to(out)}")
        if p.suffix == ".txt" and "ground_truth" in p.parts:
            for cid in re.findall(r"CUSTOMER\s*:\s*(\S+)", t, re.I):
                if not CODE_RE.match(cid):
                    problems.append(f"ID bukan pseudonim '{cid}' di {p.relative_to(out)}")

    for f in ["entity_eval_detail_eval.csv", "entity_eval_detail_dev.csv"]:
        d = pd.read_csv(out / "data" / f, dtype=str, keep_default_na=False)
        for col in ["gt_customer_id", "pred_customer_id"]:
            bad = d.loc[(d[col] != "") & ~d[col].str.match(CODE_RE), col].unique()
            if len(bad):
                problems.append(f"{f}:{col} berisi nilai bukan pseudonim {list(bad[:5])}")
    r = pd.read_csv(out / "data" / "rfm_reference_profiles.csv", dtype=str)
    if not r["key"].str.match(r"^(TAYU|BLORA)_C\d{4}$").all():
        problems.append("rfm_reference_profiles.csv berisi kunci bukan pseudonim")
    return problems


def compare_reproduced(out):
    """Pseudonimisasi tidak boleh mengubah hasil: bandingkan dengan reports_v2."""
    rep = pd.read_csv(out / "reproduced" / "identity_rfm.csv")
    org = pd.read_csv(REPORTS_V2 / "identity_rfm_summary.csv")
    cols = ["usable_tx", "usable_tx_correct_customer", "usable_tx_misattributed", "usable_tx_spurious",
            "pred_customers", "covered_ref_customers", "spurious_customers", "dates_outside_period",
            "customers_negative_recency", "exact_rfm", "mae_recency", "mae_frequency", "mae_monetary"]
    m = rep.merge(org, on="configuration", suffixes=("_rel", "_org"))
    diff = [f"{r.configuration}: {c}" for r in m.itertuples() for c in cols
            if abs(float(getattr(r, c + "_rel")) - float(getattr(r, c + "_org"))) > 1e-6]
    return len(m), diff


README = """# OCR-to-RFM reliability: release package

Data and code for the article on the reliability of receipt OCR and transaction
attribute extraction for customer-level RFM (Recency, Frequency, Monetary) analytics
on 300 Indonesian retail receipts (formats F1, F2, F3; January-March 2023).

## Contents

| Path | Description |
|---|---|
| `data/ground_truth/<format>/<yyyymm>/*.txt` | Reference transcriptions of the 300 evaluation receipts (POS export, manually verified). Customer IDs pseudonymised, cashier names and phone numbers removed{hdr_note}. |
| `data/reference_attributes.csv` | Reference attributes per receipt: customer namespace, pseudonymous customer ID, date, total amount. |
| `data/entity_eval_detail_eval.csv` | Extracted vs. reference attributes for every receipt x OCR configuration (16 configurations incl. the parser on reference text, "oracle"), with exact-match and usability flags. |
| `data/entity_eval_detail_dev.csv` | Same for the 163-receipt development subset. |
| `data/rfm_reference_profiles.csv` | Reference RFM profile per customer (key = namespace_pseudonym). |
| `data/*summary*.csv`, `data/ocr_eval_per_receipt.csv` | CER/WER (N0, N1, N2, bag-of-words) and processing time per receipt and configuration; accuracy summaries with 95% Wilson CIs; identity and RFM summaries. |
| `data/kesepakatan_anotator.csv`, `data/namespace_check.csv` | Second-annotator agreement and customer-namespace evidence (aggregate counts only). |
| `data/mcnemar_*.csv` | Exact McNemar tests with Holm correction (if present). |
| `data/lingkungan_eksperimen.txt` | Hardware and software versions. |
| `code/` | Analysis pipeline (`scripts-by-claude/00-13`) and the frozen rule-based parser (`scripts/extract_entities.py`). |
| `reproduce.py` | Recomputes Tables 3-7 and the McNemar tests from `data/` only. |

## Pseudonymisation

Customer identifiers are replaced by consistent codes within each namespace
(TAYU = F1+F2, BLORA = F3): `C####` are reference customers of the evaluation set,
`X####` are other identifiers (development-subset customers or identifiers produced by
OCR misreading). Equal identifiers receive equal codes, so attribution, coverage,
spurious-customer and RFM results are unchanged. The mapping is not published.

## Not included

Receipt images, raw OCR outputs and the development-subset transcriptions are not
shared because they contain customer names. Consequently, the OCR runs (scripts 03-06)
cannot be re-executed from this package; all downstream results can be reproduced with
`reproduce.py`.

## Reproduce

    pip install pandas
    python reproduce.py

## Licence

Code: MIT. Data: CC BY 4.0. (Adjust before publishing if needed.)

## Citation

Please cite the article and this dataset (DOI assigned by Zenodo).
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "rilis"), help="folder keluaran (dihapus dulu bila ada)")
    ap.add_argument("--pertahankan-header-toko", action="store_true",
                    help="jangan samarkan nama & alamat toko (hanya jika pemilik setuju)")
    ap.add_argument("--zip", action="store_true", help="buat juga arsip .zip untuk diunggah ke Zenodo")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if out == ROOT or out in ROOT.parents or (out.exists() and any(out.iterdir())
                                               and not (out / "README.md").exists()):
        sys.exit(f"Menolak menimpa folder yang bukan paket rilis: {out}")
    mask = not a.pertahankan_header_toko

    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    (out / "code" / "scripts-by-claude").mkdir(parents=True)
    (out / "code" / "scripts").mkdir(parents=True)

    # 1. kode
    here = Path(__file__).resolve().parent
    for p in sorted(here.glob("*.py")):
        if p.name != "rilis_reproduce.py":
            shutil.copy2(p, out / "code" / "scripts-by-claude" / p.name)
    shutil.copy2(ROOT / "scripts" / "extract_entities.py", out / "code" / "scripts" / "extract_entities.py")
    shutil.copy2(here / "rilis_reproduce.py", out / "reproduce.py")

    # 2. transkripsi
    headers = set()
    n_txt = copy_transcriptions(out / "data", mask, headers)

    # 3. pseudonimisasi
    mapping = build_mapping()
    pseudonymise_detail("eval", mapping, out / "data" / "entity_eval_detail_eval.csv")
    pseudonymise_detail("dev", mapping, out / "data" / "entity_eval_detail_dev.csv")
    pseudonymise_rfm(mapping, out / "data" / "rfm_reference_profiles.csv")

    # 4. ringkasan
    missing = []
    for f in SAFE_REPORTS + sorted(p.name for p in REPORTS_V2.glob("mcnemar_*.csv")):
        if (REPORTS_V2 / f).exists():
            shutil.copy2(REPORTS_V2 / f, out / "data" / f)
        else:
            missing.append(f)
    hdr_note = "" if not mask else ", and store names/addresses replaced by `TOKO F1/F2/F3`"
    (out / "README.md").write_text(README.replace("{hdr_note}", hdr_note), encoding="utf-8")

    # 5. pemeriksaan
    problems = leak_check(out, mapping, headers, mask)
    res = subprocess.run([sys.executable, str(out / "reproduce.py")], capture_output=True, text=True)
    if res.returncode != 0:
        problems.append("reproduce.py gagal:\n" + res.stderr[-2000:])
        n_cmp, diff = 0, []
    else:
        n_cmp, diff = compare_reproduced(out)
        problems += [f"hasil berbeda setelah pseudonimisasi: {x}" for x in diff]

    print(f"Paket rilis      : {out}")
    print(f"Transkripsi      : {n_txt} file (header toko {'disamarkan' if mask else 'DIPERTAHANKAN'})")
    print(f"Kode pseudonim   : {sum(v.startswith('C') for v in mapping.values())} C####, "
          f"{sum(v.startswith('X') for v in mapping.values())} X####")
    print(f"Reproduksi       : {n_cmp} konfigurasi dicocokkan dengan reports_v2/identity_rfm_summary.csv")
    if missing:
        print(f"Tidak ditemukan  : {missing}")
    if not any(p.name.startswith("mcnemar_") for p in (out / "data").iterdir()):
        print("Catatan          : mcnemar_*.csv belum ada; jalankan 11_mcnemar.py lalu ulangi script ini.")
    if problems:
        print(f"\n!!! {len(problems)} MASALAH - JANGAN unggah sebelum diperbaiki:")
        for p in problems[:40]:
            print("  -", p)
        sys.exit(1)
    print("\nPemeriksaan kebocoran: LULUS (tidak ada ID asli, nama pelanggan, telepon, path lokal"
          + (", atau header toko" if mask else "") + ").")
    if a.zip:
        z = shutil.make_archive(str(out), "zip", root_dir=out)
        print(f"Arsip            : {z}")
    print("Tetap periksa beberapa file secara manual sebelum mengunggah.")


if __name__ == "__main__":
    main()
