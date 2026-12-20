"""Reproduce the extraction, identity, RFM and McNemar results of the paper from
the pseudonymised release data (no receipt images or raw OCR text needed).

This file is copied by 13_paket_rilis.py into the release package as reproduce.py.

Usage (inside the release folder):
    python reproduce.py
Input : data/entity_eval_detail_eval.csv   (one row per receipt x configuration)
Output: reproduced/extraction_accuracy.csv  (Tables 3 and 4, with 95% Wilson CIs)
        reproduced/identity_rfm.csv         (Tables 5-7 and Section 4.4/4.6 counts)
        reproduced/mcnemar.csv              (PaddleOCR vs Tesseract eng PSM 3/4/6)
Requires: Python >= 3.10, pandas.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "reproduced"
NAMESPACE = {"F1": "TAYU", "F2": "TAYU", "F3": "BLORA"}
MEASURES = ["customer_id_correct", "transaction_date_correct", "total_amount_correct",
            "complete_record_correct", "usable"]
MAIN = ["PaddleOCR", "Tesseract eng raw PSM 3", "Tesseract eng raw PSM 4", "Tesseract eng raw PSM 6"]


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def load() -> pd.DataFrame:
    d = pd.read_csv(DATA / "entity_eval_detail_eval.csv", dtype=str, keep_default_na=False)
    for c in MEASURES:
        d[c] = d[c].str.lower().eq("true")
    return d


def extraction(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (conf, fmt), g in [((c, "ALL"), g) for c, g in d.groupby("configuration")] + \
                          list(d.groupby(["configuration", "format"])):
        r = {"configuration": conf, "format": fmt, "n": len(g)}
        for m in MEASURES:
            k = int(g[m].sum())
            lo, hi = wilson(k, len(g))
            r[m] = round(100 * k / len(g), 2)
            r[m + "_ci95"] = f"[{100 * lo:.1f}, {100 * hi:.1f}]"
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["configuration", "format"])


def rfm(t: pd.DataFrame, ref_date) -> pd.DataFrame:
    r = t.groupby("key").agg(last=("date", "max"), frequency=("filename", "size"), monetary=("amount", "sum"))
    r["recency"] = (ref_date - r["last"]).dt.days
    return r[["recency", "frequency", "monetary"]]


def identity_rfm(d: pd.DataFrame) -> pd.DataFrame:
    gt = d.drop_duplicates("filename")
    gt = gt.assign(key=gt["format"].map(NAMESPACE) + "_" + gt["gt_customer_id"],
                   date=pd.to_datetime(gt["gt_transaction_date"]),
                   amount=pd.to_numeric(gt["gt_total_amount"]))
    ref_date = gt["date"].max() + pd.Timedelta(days=1)
    gt_rfm = rfm(gt, ref_date)
    gt_keys = set(gt_rfm.index)
    lo_d, hi_d = gt["date"].min(), gt["date"].max()
    rows = []
    for conf, g in d.groupby("configuration"):
        g = g.assign(key=g["format"].map(NAMESPACE) + "_" + g["pred_customer_id"],
                     gt_key=g["format"].map(NAMESPACE) + "_" + g["gt_customer_id"],
                     date=pd.to_datetime(g["pred_transaction_date"], errors="coerce"),
                     amount=pd.to_numeric(g["pred_total_amount"], errors="coerce"))
        u = g[g["usable"]]
        cls = np.where(u["key"].eq(u["gt_key"]), "correct",
                       np.where(u["key"].isin(gt_keys), "misattributed", "spurious"))
        p = rfm(u, ref_date) if len(u) else pd.DataFrame(columns=["recency", "frequency", "monetary"])
        cov = gt_rfm.index.intersection(p.index)
        exact = int((p.loc[cov] == gt_rfm.loc[cov]).all(axis=1).sum())
        dev = (p.loc[cov] - gt_rfm.loc[cov]).abs()
        lo, hi = wilson(exact, len(gt_keys))
        rows.append({
            "configuration": conf, "usable_tx": len(u),
            "usable_tx_correct_customer": int((cls == "correct").sum()),
            "usable_tx_misattributed": int((cls == "misattributed").sum()),
            "usable_tx_spurious": int((cls == "spurious").sum()),
            "pred_customers": len(p), "covered_ref_customers": len(cov),
            "spurious_customers": len(set(p.index) - gt_keys),
            "dates_outside_period": int(((u["date"] < lo_d) | (u["date"] > hi_d)).sum()),
            "customers_negative_recency": int((p["recency"] < 0).sum()) if len(p) else 0,
            "exact_rfm": exact, "exact_rfm_all_pct": round(100 * exact / len(gt_keys), 2),
            "exact_rfm_all_ci95": f"[{100 * lo:.1f}, {100 * hi:.1f}]",
            "exact_rfm_covered_pct": round(100 * exact / len(cov), 2) if len(cov) else np.nan,
            "mae_recency": dev["recency"].mean(), "mae_frequency": dev["frequency"].mean(),
            "mae_monetary": dev["monetary"].mean(), "median_ae_monetary": dev["monetary"].median(),
        })
    print(f"Reference customers: {len(gt_keys)} | Recency reference date: {ref_date.date()}")
    return pd.DataFrame(rows)


def exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def mcnemar(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in MEASURES:
        w = d.pivot(index="filename", columns="configuration", values=m)
        part = []
        for other in MAIN[1:]:
            b = int((w["PaddleOCR"] & ~w[other]).sum())
            c = int((~w["PaddleOCR"] & w[other]).sum())
            part.append({"measure": m, "a": "PaddleOCR", "b": other,
                         "a_only": b, "b_only": c, "p_exact": exact_p(b, c)})
        order = sorted(range(len(part)), key=lambda i: part[i]["p_exact"])
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (len(part) - rank) * part[i]["p_exact"]))
            part[i]["p_holm"] = running
        rows += part
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    d = load()
    pd.set_option("display.width", 220)
    ex = extraction(d)
    ex.to_csv(OUT / "extraction_accuracy.csv", index=False)
    print(ex[ex["configuration"].isin(MAIN) & ex["format"].eq("ALL")]
          [["configuration"] + MEASURES].to_string(index=False))
    idr = identity_rfm(d)
    idr.to_csv(OUT / "identity_rfm.csv", index=False)
    print(idr[idr["configuration"].isin(MAIN)].T.to_string())
    mc = mcnemar(d)
    mc.to_csv(OUT / "mcnemar.csv", index=False)
    print(mc.to_string(index=False))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
