"""
11_mcnemar.py - Uji McNemar berpasangan antar-konfigurasi OCR (poin 4 reviewer:
signifikansi perbedaan akurasi ekstraksi).

Masukan : reports_v2/entity_eval_detail_<split>.csv (keluaran script 08)
Keluaran: reports_v2/mcnemar_<split>.csv

Untuk setiap pasangan konfigurasi (A, B) dan setiap atribut, dihitung tabel 2x2 pada
struk yang sama:
    b = A benar & B salah,  c = A salah & B benar
Uji McNemar exact (binomial dua sisi, b ~ Bin(b+c, 0.5)); juga statistik chi-kuadrat
dengan koreksi kontinuitas sebagai pembanding. p-value dikoreksi Holm per atribut.

Pemakaian:
    python scripts-by-claude/11_mcnemar.py                       # PaddleOCR vs Tesseract eng raw PSM 3/4/6
    python scripts-by-claude/11_mcnemar.py --semua               # semua pasangan 4 konfigurasi utama
    python scripts-by-claude/11_mcnemar.py --konfig "Tesseract ind+eng raw PSM 6" "Tesseract eng raw PSM 6"
"""
import argparse
import itertools
import math

import pandas as pd

from common import REPORTS_V2

MAIN = ["PaddleOCR", "Tesseract eng raw PSM 3", "Tesseract eng raw PSM 4", "Tesseract eng raw PSM 6"]
ATTRS = ["complete_record_correct", "customer_id_correct", "transaction_date_correct",
         "total_amount_correct", "usable"]


def exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def chi2_cc(b: int, c: int) -> float:
    return 0.0 if b + c == 0 else (abs(b - c) - 1) ** 2 / (b + c)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="eval", choices=["eval", "dev"])
    ap.add_argument("--semua", action="store_true", help="semua pasangan dari 4 konfigurasi utama")
    ap.add_argument("--konfig", nargs=2, metavar=("A", "B"), help="satu pasangan tertentu")
    args = ap.parse_args()

    d = pd.read_csv(REPORTS_V2 / f"entity_eval_detail_{args.split}.csv", dtype={"filename": str})
    for a in ATTRS:
        d[a] = d[a].astype(str).str.strip().str.lower().eq("true")
    configs = set(d["configuration"])

    if args.konfig:
        pairs = [tuple(args.konfig)]
    elif args.semua:
        pairs = list(itertools.combinations(MAIN, 2))
    else:
        pairs = [("PaddleOCR", t) for t in MAIN[1:]]
    missing = {c for p in pairs for c in p} - configs
    if missing:
        raise SystemExit(f"Konfigurasi tidak ditemukan: {sorted(missing)}\nTersedia: {sorted(configs)}")

    rows = []
    for a_name, b_name in pairs:
        A = d[d.configuration == a_name].set_index("filename")
        B = d[d.configuration == b_name].set_index("filename")
        common = A.index.intersection(B.index)
        if len(common) != len(A) or len(common) != len(B):
            print(f"PERINGATAN: {a_name} vs {b_name}: hanya {len(common)} struk berpasangan.")
        A, B = A.loc[common], B.loc[common]
        for attr in ATTRS:
            x, y = A[attr], B[attr]
            b = int((x & ~y).sum())
            c = int((~x & y).sum())
            rows.append({"attribute": attr.replace("_correct", ""), "config_A": a_name, "config_B": b_name,
                         "n": len(common), "acc_A": x.mean(), "acc_B": y.mean(),
                         "both_correct": int((x & y).sum()), "A_only": b, "B_only": c,
                         "both_wrong": int((~x & ~y).sum()),
                         "chi2_cc": chi2_cc(b, c), "p_exact": exact_p(b, c)})

    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby("attribute")["p_exact"].transform(lambda s: holm(list(s)))
    suffix = "" if not (args.semua or args.konfig) else ("_semua" if args.semua else "_pasangan")
    dest = REPORTS_V2 / f"mcnemar_{args.split}{suffix}.csv"
    out.to_csv(dest, index=False, encoding="utf-8-sig")

    show = out.copy()
    show["acc_A"] = (show["acc_A"] * 100).map("{:.2f}".format)
    show["acc_B"] = (show["acc_B"] * 100).map("{:.2f}".format)
    show["chi2_cc"] = show["chi2_cc"].map("{:.2f}".format)
    show["p_exact"] = show["p_exact"].map(fmt_p)
    show["p_holm"] = show["p_holm"].map(fmt_p)
    print(show.to_string(index=False))
    print(f"\nDisimpan: {dest}")
    print("A_only/B_only = struk yang benar hanya pada A / hanya pada B (sel diskordan McNemar).")
    print("p_holm = p exact setelah koreksi Holm untuk jumlah perbandingan per atribut.")


if __name__ == "__main__":
    main()
