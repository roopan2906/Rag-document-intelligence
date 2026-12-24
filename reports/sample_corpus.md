# Demo corpus — provenance and licensing

Five documents, ~107 000 characters, 23 pages, 157 chunks at the default chunking.
Four are generated locally (so the repo reproduces offline); one is a real public
research paper.

| File | Type | Origin | Used for |
|---|---|---|---|
| `nexalingo_hr_policy.md` | Markdown | **Synthetic** — `scripts/build_sample_docs.py` | leave, notice period, benefits, travel, POSH questions |
| `nexalingo_product_faq.md` | Markdown | **Synthetic** — `scripts/build_sample_docs.py` | pricing, limits, security, integrations, refusal policy |
| `nexalingo_employee_handbook.pdf` | PDF (4 pages) | **Synthetic**, rendered to PDF by the generator | security policy, expenses, remote work, escalation |
| `nexalingo_fy2025_annual_report.pdf` | PDF (3 pages) | **Synthetic**, rendered to PDF by the generator | financial figures (revenue, margin, headcount, NRR) |
| `research_tracemonkey_jit.pdf` | PDF (14 pages) | **Real, public** — Mozilla `pdf.js` test corpus (TraceMonkey JIT paper, Gal et al.) | open-ended research questions, multi-page retrieval |

Notes:

* "NexaLingo Technologies" is a fictional company invented for this demo. Any
  resemblance to a real company is coincidental; the figures and policies are
  fabricated so they can be cited, benchmarked and published.
* The generated PDFs deliberately include **running headers and footer page
  numbers** so that the ingestion cleaner (repeated-line removal) is exercised by
  real input rather than only by unit tests.
* `scripts/fetch_public_paper.py` re-downloads the research paper if it is ever
  removed; `scripts/build_sample_docs.py` regenerates the other four.
* Regenerate everything with:
  ```bash
  python scripts/build_sample_docs.py
  python src/ingest.py --docs data/sample_docs
  ```
