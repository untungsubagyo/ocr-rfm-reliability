# OCR-to-RFM reliability: release package

Data and code for the article on the reliability of receipt OCR and transaction
attribute extraction for customer-level RFM (Recency, Frequency, Monetary) analytics
on 300 Indonesian retail receipts (formats F1, F2, F3; January-March 2023).

## Contents

| Path | Description |
|---|---|
| `data/ground_truth/<format>/<yyyymm>/*.txt` | Reference transcriptions of the 300 evaluation receipts (POS export, manually verified). Customer IDs pseudonymised, cashier names and phone numbers removed, and store names/addresses replaced by `TOKO F1/F2/F3`. |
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
