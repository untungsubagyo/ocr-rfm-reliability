"""Rule-based receipt entity extraction for PDP2026-AWAL.

Usage:
  python -u scripts/extract_entities.py --source paddleocr --tag 1600 --pilot
  python -u scripts/extract_entities.py --source paddleocr --tag full_1600
  python -u scripts/extract_entities.py --source tesseract --full

This script does not train an NER model. It never uses POS GT to infer OCR predictions.
"""
from __future__ import annotations
import argparse
import re
import unicodedata
from datetime import datetime
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def clean(s):
    return unicodedata.normalize('NFKC', str(s or '')).replace('\r', '')


def parse_date(text):
    # Prioritize date with time; accept dd/mm/yyyy, dd-mm-yyyy, dd.mm.yyyy.
    matches = re.finditer(r'(?<!\d)(\d{1,2})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(20\d{2}|19\d{2})(?!\d)', text)
    for m in matches:
        try:
            return datetime(int(m.group(3)), int(m.group(2)), int(m.group(1))).strftime('%Y-%m-%d')
        except ValueError:
            pass
    return None


def parse_customer(text):
    # Require explicit customer label; allow newline between label and value.
    pattern = re.compile(r'\b(?:CUSTOMER|CUST(?:OMER)?\.?\s*ID|ID\s*PELANGGAN|PELANGGAN)\b\s*[:#-]?\s*(?:\n\s*)?(\d{1,8})(?!\d)', re.I)
    m = pattern.search(text)
    return m.group(1) if m else None


def money_to_int(token):
    token = token.strip().replace(' ', '')
    # Retail amounts are integer rupiah; grouping separators may be . or ,
    if not re.fullmatch(r'\d{1,3}(?:[.,]\d{3})+|\d{4,12}|\d{1,3}', token):
        return None
    return int(re.sub(r'[.,]', '', token))


def parse_total(text):
    # Prefer explicitly labeled transaction totals. Avoid 'Bayar Tunai' (payment),
    # item prices, and 'Tot. Item' (item count).
    lines = [re.sub(r'\s+', ' ', x).strip() for x in text.splitlines() if x.strip()]
    amount = re.compile(r'(?<!\d)(\d{1,3}(?:[.,]\d{3})+|\d{4,12}|\d{1,3})(?!\d)')
    labels = [
        re.compile(r'\bGRAND\s*TOTAL\b', re.I),
        re.compile(r'\b(?:TOTAL\s*(?:BELANJA|TRANSAKSI|HARGA|BAYAR)|JUMLAH\s*BAYAR|TOTAL\s*RP)\b', re.I),
        re.compile(r'\bSUB\s*TOTAL\b|\bSUBTOTAL\b', re.I),
        re.compile(r'\bTOTAL\b(?!\s*(?:ITEM|BARANG|QTY|PCS))', re.I),
    ]
    candidates = []
    for i, line in enumerate(lines):
        if re.search(r'\b(?:TOT\.?\s*ITEM|TOTAL\s*ITEM|TOTAL\s*QTY)\b', line, re.I):
            continue
        for rank, label in enumerate(labels):
            m = label.search(line)
            if not m:
                continue
            # Search to the right of the label, then on the immediate next line.
            fragments = [line[m.end():]]
            if i + 1 < len(lines):
                fragments.append(lines[i + 1])
            for offset, fragment in enumerate(fragments):
                vals = [(money_to_int(x.group(1)), x.group(1)) for x in amount.finditer(fragment)]
                vals = [v for v in vals if v[0] is not None]
                if vals:
                    candidates.append((rank, i, offset, vals[-1][0]))
                    break
            break
    if not candidates:
        return None
    # Most specific label wins, then first appearance in the receipt.
    return sorted(candidates)[0][3]


def extract(text):
    text = clean(text)
    return {
        'customer_id': parse_customer(text),
        'transaction_date': parse_date(text),
        'total_amount': parse_total(text),
    }


def load_ocr_text(row, source):
    if source == 'paddleocr':
        return '' if pd.isna(row.get('ocr_text')) else str(row['ocr_text'])
    ocr_path = row.get('ocr_path')
    if pd.isna(ocr_path) or not str(ocr_path).strip():
        raise ValueError('Missing ocr_path')
    return (ROOT / str(ocr_path)).read_text(encoding='utf-8-sig')


def main():
    p = argparse.ArgumentParser(description='Rule-based receipt transaction entity extraction')
    p.add_argument('--source', choices=['paddleocr', 'tesseract'], required=True)
    p.add_argument('--tag', default=None, help='Input image tag, e.g. 1600')
    p.add_argument('--pilot', action='store_true', help='Use pilot input for PaddleOCR')
    p.add_argument('--full', action='store_true', help='Use full input for Tesseract')
    args = p.parse_args()
    out_dir = ROOT / 'results' / args.source
    if args.source == 'paddleocr':
        if args.tag is None:
            args.tag = '1600'
        # Existing pilot file naming: runs_pilot.csv, runs_pilot_1600.csv.
        # Full naming: runs_full_1600.csv (or runs_1600.csv, if script uses that).
        if args.pilot:
            candidates = [out_dir / f'runs_pilot_{args.tag}.csv', out_dir / 'runs_pilot.csv'] if args.tag != 'pilot' else [out_dir / 'runs_pilot.csv']
        else:
            candidates = [out_dir / f'runs_full_{args.tag}.csv', out_dir / f'runs_{args.tag}.csv', out_dir / 'runs_full.csv']
    else:
        kind = 'full' if args.full else 'pilot'
        candidates = [out_dir / f'runs_{kind}_{args.tag}.csv'] if args.tag else [out_dir / f'runs_{kind}.csv']
    src = next((x for x in candidates if x.is_file()), None)
    if src is None:
        raise FileNotFoundError('Input not found. Checked: ' + ', '.join(map(str, candidates)))
    df = pd.read_csv(src, dtype={'format': str, 'filename': str, 'gt_path': str, 'ocr_path': str}, keep_default_na=True)
    required = {'format', 'filename', 'status'}
    if not required.issubset(df.columns):
        raise ValueError('Missing columns: ' + ', '.join(sorted(required - set(df.columns))))
    records = []
    for _, row in df.iterrows():
        if str(row['status']).lower() != 'ok':
            continue
        try:
            pred = extract(load_ocr_text(row, args.source))
            records.append({'format': row['format'], 'filename': row['filename'],
                            'ocr_source': args.source,
                            'ocr_run': f"PSM {int(row['psm'])}" if args.source == 'tesseract' else src.name,
                            'customer_id': pred['customer_id'],
                            'transaction_date': pred['transaction_date'],
                            'total_amount': pred['total_amount'],
                            'gt_path': row.get('gt_path', ''),
                            'seconds': row.get('seconds', None)})
        except Exception as exc:
            print(f"SKIP {row['filename']}: {exc}")
    if not records:
        raise RuntimeError('No successful rows extracted')
    result = pd.DataFrame(records)
    out = out_dir / f'entities_{src.stem.removeprefix("runs_")}.csv'
    result.to_csv(out, index=False, encoding='utf-8-sig')
    print('Input:', src)
    print('Output:', out)
    print('Rows:', len(result))
    print('Field coverage (not accuracy):')
    print(result.groupby('format').agg(images=('filename','count'),
          customer_id=('customer_id', lambda x: x.notna().sum()),
          transaction_date=('transaction_date', lambda x: x.notna().sum()),
          total_amount=('total_amount', lambda x: x.notna().sum())).to_string())
    print('Note: Coverage is not accuracy; ground truth evaluation is a separate step.')


if __name__ == '__main__':
    main()
