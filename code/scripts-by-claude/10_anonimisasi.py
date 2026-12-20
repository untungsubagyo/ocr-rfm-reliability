"""Buat salinan ter-anonimisasi dari transkripsi referensi & atribut referensi
untuk pernyataan ketersediaan data (Reviewer poin 3(7)).

Yang dilakukan (file sumber TIDAK diubah):
  - "Customer : 005 - BAPAK IPING"  ->  "Customer : C0001"  (ID pseudonim konsisten
    per namespace TAYU/BLORA, sehingga RFM tetap dapat direproduksi)
  - "Kasir : AINI"                  ->  "Kasir : KASIR"
  - nomor telepon                   ->  "XXXX-XXXX-XXXX"

Contoh: python scripts-by-claude/10_anonimisasi.py
Keluaran:
  dataset/anonymized/ground_truth/<format>/<bulan>/<file>.txt
  dataset/anonymized/reference_attributes.csv
  reports_v2/PRIVATE_id_mapping.csv   <- JANGAN dipublikasikan
Catatan: gambar struk masih memuat nama pelanggan/kasir; bila gambar akan dibagikan,
baris tersebut harus diburamkan terlebih dahulu.
"""
import re

import pandas as pd

from common import NAMESPACE, REPORTS_V2, ROOT, fix_path, read_text

OUT = ROOT / "dataset" / "anonymized"
CUST = re.compile(r"(CUSTOMER\s*:\s*)(\d+)(\s*-\s*[^\n]*)?", re.I)
KASIR = re.compile(r"(KASIR\s*:\s*)[^\n]+", re.I)
PHONE = re.compile(r"(?<!\d)0\d{2,3}[- .]?\d{3,4}[- .]?\d{3,5}(?!\d)")


def main():
    ref = pd.read_csv(REPORTS_V2 / "reference_attributes_eval.csv", dtype=str, keep_default_na=False)
    ref["ns"] = ref["format"].map(NAMESPACE)
    keys = sorted(set(zip(ref["ns"], ref["customer_id"])))
    mapping = {k: f"C{i:04d}" for i, k in enumerate(keys, 1)}

    for r in ref.itertuples():
        src = fix_path(r.gt_path)
        text = read_text(src)
        text = CUST.sub(lambda m: m.group(1) + mapping[(r.ns, r.customer_id)], text)
        text = KASIR.sub(lambda m: m.group(1) + "KASIR", text)
        text = PHONE.sub("XXXX-XXXX-XXXX", text)
        dst = OUT / "ground_truth" / src.relative_to(ROOT / "dataset" / "ground_truth")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")

    pub = ref.assign(customer_id=[mapping[(n, c)] for n, c in zip(ref["ns"], ref["customer_id"])])
    pub = pub[["format", "filename", "ns", "customer_id", "transaction_date", "total_amount"]]
    pub = pub.rename(columns={"ns": "customer_namespace"})
    pub.to_csv(OUT / "reference_attributes.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"namespace": k[0], "original_id": k[1], "pseudonym": v} for k, v in mapping.items()]) \
        .to_csv(REPORTS_V2 / "PRIVATE_id_mapping.csv", index=False, encoding="utf-8-sig")

    # Pemeriksaan sisa: tidak boleh ada pola "Customer : <angka> - <nama>"
    leftovers = [p.name for p in (OUT / "ground_truth").rglob("*.txt")
                 if re.search(r"CUSTOMER\s*:\s*\d+\s*-", read_text(p), re.I)]
    print(f"Transkripsi anonim: {len(ref)} file -> {OUT / 'ground_truth'}")
    print(f"Pelanggan pseudonim: {len(mapping)}")
    print(f"Sisa pola nama pelanggan: {len(leftovers)} {leftovers[:5]}")
    print("Periksa beberapa file secara manual sebelum dipublikasikan.")


if __name__ == "__main__":
    main()
