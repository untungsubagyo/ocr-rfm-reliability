"""Atribut referensi & verifikasi antar-anotator (Reviewer poin 3(3)).

Mode:
  build     : buat atribut referensi (customer_id, tanggal, subtotal) dari transkripsi
              referensi dengan aturan yang SAMA seperti scripts/build_entity_ground_truth.py,
              untuk split eval atau dev.
  sheet     : buat lembar verifikasi untuk ANOTATOR KEDUA (sampel acak bertingkat,
              default 30 struk = 10%, 10 per format, seed 42). Anotator kedua membaca
              GAMBAR struk (bukan transkripsi) dan mengisi kolom a2_*.
  agreement : hitung kesepakatan anotator kedua vs referensi (percent agreement per
              atribut) dan daftar perbedaan yang perlu diadjudikasi.

Contoh (dari root proyek):
    python scripts-by-claude/07_referensi_atribut.py build --split eval
    python scripts-by-claude/07_referensi_atribut.py build --split dev
    python scripts-by-claude/07_referensi_atribut.py sheet --n 30
    (isi reports_v2/lembar_verifikasi_anotator2.csv di Excel, simpan sebagai CSV UTF-8)
    python scripts-by-claude/07_referensi_atribut.py agreement
"""
import argparse
import importlib.util
import re

import pandas as pd

from common import REPORTS_V2, ROOT, fix_path, read_text

SEED = 42
FIELDS = ("customer_id", "transaction_date", "total_amount")


def load_parse_gt():
    spec = importlib.util.spec_from_file_location("bgt", ROOT / "scripts" / "build_entity_ground_truth.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.parse_gt


def build(split):
    parse_gt = load_parse_gt()
    manifest = ROOT / "reports" / "selected_samples.csv" if split == "eval" else REPORTS_V2 / "dev_samples.csv"
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    rows = []
    for r in df.itertuples():
        text = read_text(fix_path(r.gt_path))
        cid, date, total, flag = parse_gt(text)
        name = re.search(r"CUSTOMER\s*:\s*\d+\s*-\s*(.+)", text, re.I)
        store = next((ln.strip(" !") for ln in text.splitlines() if ln.strip(" !")), "")
        rows.append({"format": r.format, "filename": r.filename, "gt_path": r.gt_path,
                     "customer_id": cid or "", "transaction_date": date or "",
                     "total_amount": total or "", "audit_flag": flag,
                     "store_header": store, "customer_name": name.group(1).strip() if name else ""})
    out = pd.DataFrame(rows)
    dest = REPORTS_V2 / f"reference_attributes_{split}.csv"
    REPORTS_V2.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False, encoding="utf-8-sig")
    if split == "eval":
        old = pd.read_csv(ROOT / "reports" / "entity_ground_truth_draft.csv", dtype=str, keep_default_na=False)
        m = out.merge(old, on=["format", "filename"], suffixes=("", "_old"))
        diff = sum((m[f] != m[f"{f}_old"]).sum() for f in FIELDS)
        print(f"Cek konsistensi dengan reports/entity_ground_truth_draft.csv: {diff} nilai berbeda")
    print(f"{dest}: {len(out)} baris; baris dengan audit_flag: {(out.audit_flag != '').sum()}")
    print("PERHATIAN: kolom customer_name berisi data pribadi; jangan dipublikasikan.")


def sheet(n):
    ref = pd.read_csv(REPORTS_V2 / "reference_attributes_eval.csv", dtype=str, keep_default_na=False)
    man = pd.read_csv(ROOT / "reports" / "selected_samples.csv", dtype=str, keep_default_na=False)
    ref = ref.merge(man[["filename", "image_path"]], on="filename")
    per = n // 3
    s = pd.concat(g.sample(n=per, random_state=SEED) for _, g in ref.groupby("format", sort=True))
    s = s.sort_values(["format", "filename"])
    sheet_df = s[["format", "filename", "image_path"]].copy()
    for f in FIELDS:
        sheet_df[f"a2_{f}"] = ""
    sheet_df["a2_catatan"] = ""
    dest = REPORTS_V2 / "lembar_verifikasi_anotator2.csv"
    if dest.exists():
        raise SystemExit(f"{dest} sudah ada; tidak ditimpa.")
    sheet_df.to_csv(dest, index=False, encoding="utf-8-sig")
    print(f"Lembar untuk anotator kedua: {dest} ({len(sheet_df)} struk)")
    print("Format isian: customer_id persis seperti tercetak (mis. 005), tanggal YYYY-MM-DD,")
    print("total = angka Subtotal tanpa titik (mis. 10803000). Isi dari GAMBAR, jangan lihat transkripsi.")


def agreement():
    sh = pd.read_csv(REPORTS_V2 / "lembar_verifikasi_anotator2.csv", dtype=str, keep_default_na=False)
    ref = pd.read_csv(REPORTS_V2 / "reference_attributes_eval.csv", dtype=str, keep_default_na=False)
    m = sh.merge(ref, on=["format", "filename"], how="left")
    if (m[[f"a2_{f}" for f in FIELDS]] == "").all(axis=1).any():
        raise SystemExit("Masih ada baris yang belum diisi anotator kedua.")

    def norm(v, f):
        v = str(v).strip()
        if f == "total_amount":
            return re.sub(r"\D", "", v)
        if f == "customer_id":
            return v.lstrip("0") or "0"
        return v

    rows, diffs = [], []
    for f in FIELDS:
        agree = [norm(x, f) == norm(y, f) for x, y in zip(m[f"a2_{f}"], m[f])]
        rows.append({"attribute": f, "n": len(m), "agree": sum(agree),
                     "percent_agreement": sum(agree) / len(m)})
        for ok, r in zip(agree, m.itertuples()):
            if not ok:
                diffs.append({"filename": r.filename, "attribute": f,
                              "reference": getattr(r, f), "annotator2": getattr(r, f"a2_{f}")})
    out = pd.DataFrame(rows)
    total = out["agree"].sum() / out["n"].sum()
    out.to_csv(REPORTS_V2 / "kesepakatan_anotator.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(diffs).to_csv(REPORTS_V2 / "perbedaan_untuk_adjudikasi.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Kesepakatan keseluruhan (semua atribut): {total:.4f}")
    print(f"Perbedaan: {len(diffs)} -> reports_v2/perbedaan_untuk_adjudikasi.csv")
    print("Catatan: untuk nilai terbuka (ID, tanggal, nominal) laporkan percent agreement;")
    print("kappa kurang bermakna karena kategori tidak terbatas.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "sheet", "agreement"])
    ap.add_argument("--split", choices=["eval", "dev"], default="eval")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    {"build": lambda: build(args.split), "sheet": lambda: sheet(args.n), "agreement": agreement}[args.mode]()


if __name__ == "__main__":
    main()
