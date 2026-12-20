"""Dasar namespace pelanggan, pencocokan identitas, pelanggan palsu (spurious),
dan agregasi RFM untuk semua konfigurasi (Reviewer poin 3(5) dan 3(6)).

Bagian A - Namespace: untuk ID pelanggan yang muncul di dua format, apakah NAMA
pelanggannya sama? Jika F1-F2 hampir selalu sama dan F1/F2-F3 berbeda, itu bukti
bahwa F1 & F2 berbagi master pelanggan (toko yang sama di Tayu) sedangkan F3
(toko di Blora) memakai penomoran sendiri.

Bagian B - Identitas: setiap transaksi usable dikelompokkan sebagai
  correct        : kunci pelanggan prediksi = kunci referensi
  misattributed  : kunci prediksi salah, tetapi ADA di himpunan pelanggan referensi
  spurious       : kunci prediksi TIDAK ADA di himpunan pelanggan referensi
dan dihitung jumlah identitas pelanggan palsu (unik).

Bagian C - RFM: aturan sama dengan scripts/evaluate_rfm_all.py (tanggal acuan =
tanggal referensi terakhir + 1 hari = 2023-04-01; tanggal yang valid secara sintaks
tetap dipakai), ditambah jumlah pelanggan dengan Recency negatif/tidak wajar.

Prasyarat: 07_referensi_atribut.py build --split eval  dan  08_ekstraksi_dan_skor.py --split eval

Contoh: python scripts-by-claude/09_namespace_identitas.py
Keluaran: reports_v2/namespace_check.csv, reports_v2/identity_rfm_summary.csv
"""
import re
from itertools import combinations

import numpy as np
import pandas as pd

from common import NAMESPACE, REPORTS_V2, wilson_ci


def norm_name(s):
    return re.sub(r"[^A-Z]", "", str(s).upper())


def part_a(ref):
    print("=== A. Header toko per format ===")
    print(ref.groupby("format")["store_header"].agg(lambda x: x.value_counts().index[0]).to_string())
    names = ref.assign(n=ref["customer_name"].map(norm_name)).groupby(["format", "customer_id"])["n"].first()
    rows = []
    for a, b in combinations(sorted(ref["format"].unique()), 2):
        ia, ib = names.loc[a], names.loc[b]
        shared = sorted(set(ia.index) & set(ib.index))
        same = sum(ia[i] == ib[i] or ia[i] in ib[i] or ib[i] in ia[i] for i in shared if ia[i] and ib[i])
        rows.append({"pair": f"{a}-{b}", "shared_ids": len(shared), "same_name": same,
                     "same_name_rate": same / len(shared) if shared else np.nan})
    out = pd.DataFrame(rows)
    print("\n=== A. ID yang sama di dua format: apakah nama pelanggannya sama? ===")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    out.to_csv(REPORTS_V2 / "namespace_check.csv", index=False, encoding="utf-8-sig")


def rfm(d, ref_date):
    r = d.groupby("key").agg(last=("date", "max"), frequency=("filename", "size"), monetary=("amount", "sum"))
    r["recency"] = (ref_date - r["last"]).dt.days
    return r[["recency", "frequency", "monetary"]]


def part_bc(detail):
    gt = detail.drop_duplicates("filename")[["format", "filename", "gt_customer_id", "gt_transaction_date", "gt_total_amount"]]
    gt = gt.assign(key=gt["format"].map(NAMESPACE) + "_" + gt["gt_customer_id"],
                   date=pd.to_datetime(gt["gt_transaction_date"]),
                   amount=pd.to_numeric(gt["gt_total_amount"]))
    ref_date = gt["date"].max() + pd.Timedelta(days=1)
    gt_rfm = rfm(gt, ref_date)
    gt_keys = set(gt_rfm.index)
    min_d, max_d = gt["date"].min(), gt["date"].max()
    print(f"\nTanggal acuan Recency: {ref_date.date()} | pelanggan referensi: {len(gt_keys)}")

    rows = []
    for conf, g in detail.groupby("configuration", sort=True):
        g = g.copy()
        g["key"] = g["format"].map(NAMESPACE) + "_" + g["pred_customer_id"].astype(str)
        g["gt_key"] = g["format"].map(NAMESPACE) + "_" + g["gt_customer_id"].astype(str)
        g["date"] = pd.to_datetime(g["pred_transaction_date"], errors="coerce")
        g["amount"] = pd.to_numeric(g["pred_total_amount"], errors="coerce")
        u = g[g["usable"].astype(str).str.lower().eq("true")]
        cls = np.where(u["key"].eq(u["gt_key"]), "correct",
                       np.where(u["key"].isin(gt_keys), "misattributed", "spurious"))
        p_rfm = rfm(u, ref_date) if len(u) else pd.DataFrame(columns=["recency", "frequency", "monetary"])
        covered = gt_rfm.index.intersection(p_rfm.index)
        exact = int((p_rfm.loc[covered] == gt_rfm.loc[covered]).all(axis=1).sum())
        spurious_keys = set(p_rfm.index) - gt_keys
        lo, hi = wilson_ci(exact, len(gt_keys))
        dev = (p_rfm.loc[covered] - gt_rfm.loc[covered]).abs()
        mon_rel = (dev["monetary"] / gt_rfm.loc[covered, "monetary"]) if len(covered) else pd.Series(dtype=float)
        rows.append({
            "configuration": conf,
            "usable_tx": len(u),
            "usable_tx_correct_customer": int((cls == "correct").sum()),
            "usable_tx_misattributed": int((cls == "misattributed").sum()),
            "usable_tx_spurious": int((cls == "spurious").sum()),
            "pred_customers": len(p_rfm),
            "covered_ref_customers": len(covered),
            "coverage": len(covered) / len(gt_keys),
            "spurious_customers": len(spurious_keys),
            "spurious_share_of_pred": len(spurious_keys) / len(p_rfm) if len(p_rfm) else np.nan,
            "dates_outside_period": int(((u["date"] < min_d) | (u["date"] > max_d)).sum()),
            "customers_negative_recency": int((p_rfm["recency"] < 0).sum()) if len(p_rfm) else 0,
            "exact_rfm": exact,
            "exact_rfm_all": exact / len(gt_keys),
            "exact_rfm_all_ci95": f"[{lo:.3f}, {hi:.3f}]",
            "exact_rfm_covered": exact / len(covered) if len(covered) else np.nan,
            "mae_recency": dev["recency"].mean(),
            "mae_frequency": dev["frequency"].mean(),
            "mae_monetary": dev["monetary"].mean(),
            "median_ae_monetary": dev["monetary"].median(),
            "median_rel_err_monetary": mon_rel.median(),
        })
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS_V2 / "identity_rfm_summary.csv", index=False, encoding="utf-8-sig")
    gt_rfm.to_csv(REPORTS_V2 / "rfm_reference_profiles.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print("\n=== B/C. Identitas pelanggan & RFM per konfigurasi ===")
    print(out.T.to_string())
    print("\nCatatan: konfigurasi 'oracle' = parser pada teks referensi (batas atas parser).")


def main():
    ref = pd.read_csv(REPORTS_V2 / "reference_attributes_eval.csv", dtype=str, keep_default_na=False)
    detail = pd.read_csv(REPORTS_V2 / "entity_eval_detail_eval.csv", dtype=str, keep_default_na=False)
    part_a(ref)
    part_bc(detail)
    print("\nTersimpan: reports_v2/namespace_check.csv, reports_v2/identity_rfm_summary.csv")


if __name__ == "__main__":
    main()
