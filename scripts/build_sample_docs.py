#!/usr/bin/env python3
"""
Build the demo document corpus.

Three of the five demo documents are generated here so the repository is fully
self-contained and reproducible offline:

* ``nexalingo_hr_policy.md``            — synthetic HR policy (markdown)
* ``nexalingo_product_faq.md``          — synthetic product FAQ (markdown)
* ``nexalingo_employee_handbook.pdf``   — synthetic handbook, rendered to a
  multi-page PDF with running headers/footers (exercises the cleaner)
* ``nexalingo_fy2025_annual_report.pdf``— synthetic annual report with the
  numeric facts used by the evaluation set

The fifth document, ``research_tracemonkey_jit.pdf``, is a real public research
paper (TraceMonkey, Mozilla) redistributed from the public
``mozilla/pdf.js`` test corpus; it is committed to the repo and is *not*
generated here. ``scripts/fetch_public_paper.py`` re-downloads it if missing.

Usage:
    python scripts/build_sample_docs.py
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "data" / "sample_docs"

# ===========================================================================
# 1. HR POLICY (markdown)
# ===========================================================================
HR_POLICY_MD = """# NexaLingo Technologies — Human Resources Policy Manual

**Document owner:** People & Culture Team
**Effective date:** 1 April 2025
**Applies to:** all permanent, probationary and fixed-term employees of NexaLingo
Technologies Pvt. Ltd., Chennai, India.
**Version:** 4.2

## 1. About NexaLingo Technologies

NexaLingo Technologies Pvt. Ltd. was founded in 2019 and is headquartered at
Tidel Park, Taramani, Chennai 600113. The company builds document intelligence
software. As of 1 April 2025 the company employs 214 people across three
offices: Chennai (headquarters), Bengaluru and Pune. The legal entity is
registered in Tamil Nadu, India.

## 2. Working hours and hybrid work

- Standard working hours are **9:30 to 18:30 IST, Monday to Friday**, with a
  one-hour lunch break.
- NexaLingo operates a **hybrid model: employees must be in the office at least
  three days per week**. The remaining days may be worked remotely from within
  India.
- Core collaboration hours are **11:00 to 16:00 IST**; meetings should be
  scheduled inside this window wherever possible.
- Employees may work from outside India for up to **30 calendar days per
  financial year**, subject to written approval from their manager and the
  People & Culture team.
- The company reimburses home internet costs up to **INR 2,000 per month** for
  remote days, claimed through the expense portal.

## 3. Probation and confirmation

Every new employee joins on a **probation period of six months**. Probation can
be extended once, by a maximum of three months, with written notice. Confirmation
is decided in a review between the employee, the reporting manager and an HR
business partner. The notice period during probation is **15 days** from either
side; after confirmation it is described in Section 8.

## 4. Leave policy

| Leave type | Annual entitlement | Accrual | Carry-forward |
|---|---|---|---|
| Earned leave (EL) | 24 working days | 2 days per completed month | Up to 12 days |
| Sick leave (SL) | 12 working days | 1 day per month | None |
| Casual leave (CL) | 10 working days | Pro-rated monthly | None |
| Maternity leave | 26 weeks | Per Maternity Benefit Act, 1961 | Not applicable |
| Paternity leave | 15 working days | Within 6 months of birth | Not applicable |
| Bereavement leave | 5 working days | Per event | Not applicable |
| Compensatory off | Earned | For weekend or public-holiday work | Expires in 90 days |

- Earned leave accrues at **2 days per completed month of service** and may be
  carried forward up to **12 days** into the next calendar year. Any balance
  beyond 12 days lapses on 31 March.
- Sick leave beyond three consecutive days requires a medical certificate.
- Leave must be applied for at least **7 calendar days in advance** for planned
  absence; unplanned absence must be reported to the manager before 10:00 IST on
  the day of absence.
- An employee who is absent without information for **five consecutive working
  days** is treated as having abandoned employment, following a written notice.

## 5. Compensation and benefits

- Salaries are paid on the **last working day of each month** by bank transfer.
- The annual salary review is effective **1 May**, following the April appraisal
  cycle. A second mid-year review happens in **October** and its revisions are
  effective **1 November**.
- Performance is rated on a **5-point scale**: 1 (needs improvement), 2 (below
  expectations), 3 (meets expectations), 4 (exceeds), 5 (outstanding).
- **Group health insurance** covers the employee, spouse and up to two children
  with a **family floater sum insured of INR 5,00,000**. Employees at level L4
  and above additionally receive a **INR 10,00,000 super top-up** covering
  parents. Insurance is administered by NexaAssure Insurance Brokers.
- **Gratuity** is payable to employees with **five or more years of continuous
  service**, computed under the Payment of Gratuity Act, 1972.
- **Learning and development budget: INR 40,000 per employee per financial
  year**, usable for courses, books, conferences and certification exams.
  Unused budget does not carry forward and is not paid in cash.
- **Employee referral bonus: INR 50,000** for engineering roles and **INR 75,000**
  for senior (L5 and above) roles. The bonus is paid in two instalments: 50%
  after the referred employee completes 90 days and 50% after 180 days.
- A **one-time home-office equipment allowance of INR 25,000** is available once
  every three years for chairs, desks, monitors and peripherals.

## 6. Performance management

- Formal appraisal cycles run **twice a year**, in April and October.
- Employees who receive a rating of **1 or 2** are placed on a **Performance
  Improvement Plan (PIP) of 60 days**, with weekly checkpoints and written
  goals. A PIP may be extended once by 30 days.
- Promotion decisions are made by a calibration committee chaired by the
  function head and reviewed by the CEO.
- Continuous feedback is expected; managers hold a documented one-to-one at
  least once every two weeks.

## 7. Code of conduct and anti-harassment

- NexaLingo has **zero tolerance** for harassment, discrimination and retaliation.
- The **Internal Committee (IC)** under the Sexual Harassment of Women at
  Workplace (Prevention, Prohibition and Redressal) Act, 2013 has five members,
  including one external member. The committee is chaired by the Head of People
  & Culture.
- A complaint may be filed in writing to **ic@nexalingo.ai** or through the
  anonymous whistleblower portal. The IC must complete its inquiry within
  **90 days** of receiving the complaint.
- Retaliation against a complainant is itself a disciplinary offence.
- Conflicts of interest must be disclosed to the compliance officer within
  **7 days** of arising. Employees may not accept gifts valued above
  **INR 5,000** from vendors or customers.

## 8. Separation and notice period

- Confirmed employees at levels **L1 to L4** must serve a notice period of
  **60 days**; employees at **L5 and above** serve **90 days**. Notice may be
  bought out at the company's discretion.
- Full and final settlement, including the leave encashment of up to 12 days of
  earned leave, is paid within **45 days** of the last working day.
- Company assets must be returned within **two working days** of the last
  working day, and system access is revoked on the final day.
- An exit interview with the People & Culture team is mandatory; the summary is
  shared with the function head within 10 days.

## 9. Travel and expense policy

- Domestic travel: air travel in **economy class** is permitted for flights
  under six hours; **business class** is allowed for flights of six hours or
  more, or for employees at L6 and above.
- Hotel ceilings: **INR 6,000 per night** in Tier-1 cities (Chennai, Mumbai,
  Delhi, Bengaluru, Hyderabad, Pune) and **INR 4,000 per night** elsewhere.
- Per-diem: **INR 2,500 per day** for domestic travel and **USD 75 per day** for
  international travel.
- Expense reports must be submitted within **30 days** of travel, with receipts
  mandatory for any single expense above **INR 500**.
- Reimbursements are processed in the next payroll cycle after approval.

## 10. Learning sabbatical

After **four years** of continuous service, an employee may request a
**one-month unpaid learning sabbatical**, subject to manager and HR approval and
a handover plan. Only one such sabbatical is available per employee.

## 11. Contacts

- People & Culture: **people@nexalingo.ai**
- Internal Committee: **ic@nexalingo.ai**
- Payroll queries: **payroll@nexalingo.ai**
- Security incidents: **security@nexalingo.ai**
"""

# ===========================================================================
# 2. PRODUCT FAQ (markdown)
# ===========================================================================
PRODUCT_FAQ_MD = """# NexaLingo Document Intelligence — Product FAQ

**Product:** NexaLingo Document Intelligence (NDI), a retrieval-augmented
question answering platform for private documents.
**Last updated:** 15 May 2025
**Audience:** customers, prospects and partner engineers.

## What does NexaLingo do?

NexaLingo ingests a customer's private documents, splits them into overlapping
chunks, embeds each chunk into a vector index, and answers natural-language
questions by retrieving the most relevant chunks and passing them to a language
model. Every answer carries inline citations such as `[handbook.pdf, page 4]`.
If the retrieved context does not contain the answer, the assistant explicitly
refuses instead of guessing.

## Which file formats are supported?

PDF, DOCX, TXT and Markdown (``.md``) are supported in the current release.
Scanned PDFs require an OCR add-on, which ships with the Enterprise plan.
PowerPoint (``.pptx``) and Excel (``.xlsx``) support is on the roadmap for the
fourth quarter.

## What are the upload limits?

- Maximum file size: **50 MB per file**.
- Maximum documents per workspace: **500**.
- Maximum pages per PDF: **2,000**.
- Concurrent ingestion jobs: **5 per workspace**.

## How is retrieval configured?

The defaults are a **chunk size of 1,000 characters with 200 characters of
overlap**, **top-k = 5** retrieved chunks and a **similarity threshold of 0.30**.
Enterprise customers can tune all three values per workspace; Growth customers
can set top-k between 3 and 10.

## Which language models are available?

The hosted service uses **Google Gemini 2.0 Flash** by default. Customers who
require data residency or air-gapped operation can run the model locally through
**Ollama** (recommended model: ``llama3.2``, 3B parameters). If no model is
reachable, the platform degrades to **extractive mode**, returning the highest
ranked source excerpts labelled as such rather than failing.

## What are the pricing tiers?

| Tier | Price | Seats | Queries per month | Notes |
|---|---|---|---|---|
| Starter | USD 29 / month | 3 | 1,000 | Email support |
| Growth | USD 99 / month | 10 | 10,000 | SSO, audit log export |
| Enterprise | Custom | Unlimited | Custom | VPC or on-premise, SAML, SCIM, OCR add-on |

A **14-day free trial** is available on Starter and Growth with no credit card
required. Annual billing receives a **20% discount**. Overage on the Growth tier
is billed at **USD 0.004 per query**.

## What are the rate limits?

- API requests: **60 requests per minute** per API key, with a burst allowance of
  20.
- Bulk ingest endpoint: **5 concurrent jobs** per workspace.
- Streaming answers are limited to **10 concurrent streams** per workspace.

## Where is customer data stored, and for how long?

Documents are stored in the region selected at workspace creation: **us-east-1**
(N. Virginia), **eu-west-1** (Ireland) or **ap-south-1** (Mumbai). NexaLingo never
uses customer content to train models. After account closure, documents and
embeddings are deleted within **30 days**, and chat transcripts are retained for
**90 days** for support and abuse investigation before deletion.

## What security certifications does NexaLingo hold?

NexaLingo is **SOC 2 Type II** audited (report available under NDA) and
**ISO/IEC 27001:2022** certified. Data is encrypted with **AES-256 at rest** and
**TLS 1.3 in transit**. Role-based access control supports four built-in roles
(owner, admin, editor, viewer) plus custom roles on Enterprise. Audit logs are
retained for **one year**.

## What uptime is guaranteed?

The hosted service carries a **99.9% monthly uptime SLA** on Growth and
Enterprise plans. Support response targets are **one hour for P1 incidents**
(service down) and **eight business hours for P2** (degraded functionality).

## Which identity providers integrate with NexaLingo?

SAML 2.0 single sign-on is supported with Okta, Microsoft Entra ID, Google
Workspace and OneLogin. **SCIM 2.0** provisioning is available on Enterprise.
Starter does not include SSO.

## Which integrations are available?

Slack, Microsoft Teams, Confluence, Google Drive, Notion and SharePoint
connectors are generally available. A REST API with webhook callbacks is
included on every paid tier. Zapier support is in beta.

## What happens if a question cannot be answered from the documents?

The assistant returns the fixed refusal message: *"I don't have enough
information in the provided documents to answer that."* This behaviour is
intentional: it is measured by the refusal-accuracy metric in the evaluation
suite and is a hard product requirement for regulated customers.

## How accurate is the system?

On the public demo corpus the retrieval layer reaches **hit-rate@5 above 0.85**
and answer correctness above 0.80 for answerable questions. Accuracy depends
heavily on document quality; scanned or poorly OCRed documents reduce both
retrieval and answer quality.

## How do I contact support?

Email **support@nexalingo.ai**, or open a ticket in the console. Documentation
lives at **docs.nexalingo.ai**. Security disclosures go to **security@nexalingo.ai**
under the responsible-disclosure policy.
"""

# ===========================================================================
# 3. EMPLOYEE HANDBOOK (PDF)
# ===========================================================================
HANDBOOK_SECTIONS: list[tuple[str, list[str]]] = [
    (
        "1. Welcome to NexaLingo",
        [
            "This handbook describes the operating practices that apply to every employee of "
            "NexaLingo Technologies Pvt. Ltd. It complements the Human Resources Policy Manual and "
            "the Product FAQ that are distributed during onboarding. Where the two documents differ, "
            "the Human Resources Policy Manual prevails.",
            "Your first week is structured around four checkpoints: identity and access, workspace "
            "setup, team orientation and a first deliverable. Your onboarding buddy is responsible "
            "for the first two and your manager for the last two.",
        ],
    ),
    (
        "2. Day-one onboarding checklist",
        [
            "1. Collect your access badge from the reception desk at Tidel Park between 09:00 and "
            "11:00 on your joining date. The badge is also the attendance device for office days.",
            "2. Complete identity verification with the People and Culture team. Bring a government "
            "photo identity document and your education certificates.",
            "3. Enrol in multi-factor authentication within the first two hours. Access to email, the "
            "virtual private network and the source code host is blocked until MFA enrolment is done.",
            "4. Collect your laptop. Engineering employees receive a 14-inch MacBook Pro with 32 GB of "
            "memory; other functions receive a 14-inch business laptop with 16 GB of memory.",
            "5. Sign the acceptable use, confidentiality and conflict-of-interest declarations in the "
            "HR portal. These signatures are a precondition for production access.",
        ],
    ),
    (
        "3. Information security responsibilities",
        [
            "Passwords must be at least fourteen characters long and unique per service; the company "
            "password manager is the only approved store. Screens must lock automatically after five "
            "minutes of inactivity and manually whenever you leave your desk.",
            "Full-disk encryption is mandatory on every laptop and phone that holds company data. "
            "Removable media are disabled by default; an exception requires approval from the security "
            "team. Uploading company documents to unapproved third-party services is prohibited.",
            "Report any suspected security incident to security@nexalingo.ai within 24 hours of "
            "discovery. Examples include a lost laptop, a phishing email that was clicked, a leaked "
            "credential, or customer data appearing in an unexpected place. Early reporting is always "
            "treated as good faith; concealment is a disciplinary matter.",
            "Customer data may be processed only inside approved environments. Production data must not "
            "be copied to laptops, personal cloud storage or test systems. Use synthetic or masked data "
            "for development.",
        ],
    ),
    (
        "4. Expenses and reimbursements",
        [
            "All expense claims are filed in the expense portal within 30 days of the expense date. "
            "Receipts are mandatory for any single line item above INR 500; claims without receipts "
            "are rejected. Approved claims are reimbursed in the next payroll cycle.",
            "Travel bookings are made through the corporate travel desk. Domestic flights are booked in "
            "economy class and international flights in economy class for journeys shorter than six "
            "hours. Business class requires director approval and is standard for journeys of six hours "
            "or more.",
            "Hotel ceilings are INR 6,000 per night in Tier-1 cities and INR 4,000 per night elsewhere. "
            "Per-diem allowances are INR 2,500 per day domestically and USD 75 per day internationally; "
            "per-diem is reduced by half when meals are provided by the event.",
            "Personal expenses during travel, alcohol, in-room entertainment and traffic fines are not "
            "reimbursable. Corporate credit cards must be reconciled within seven days of trip close.",
        ],
    ),
    (
        "5. Working remotely and equipment",
        [
            "Hybrid work requires a minimum of three office days per week. Remote days must be recorded "
            "in the attendance system by 10:00 IST. Employees working remotely must be reachable on the "
            "corporate chat tool during core hours of 11:00 to 16:00 IST.",
            "The home-office equipment allowance is INR 25,000, available once every three years, and "
            "covers chairs, desks, monitors, keyboards and headsets. Purchases above INR 10,000 require "
            "manager pre-approval. Equipment bought with the allowance remains company property and "
            "must be returned at separation.",
            "Home internet is reimbursed up to INR 2,000 per month against a valid bill. Employees are "
            "responsible for maintaining a connection of at least 25 Mbps downstream for video calls.",
            "Working from outside India is limited to 30 calendar days per financial year and requires "
            "written approval for tax and data-residency reasons.",
        ],
    ),
    (
        "6. Grievance and escalation",
        [
            "Concerns should be raised first with your reporting manager. If the concern involves the "
            "manager, or is not resolved within five working days, escalate to your HR business partner. "
            "The next step is the Head of People and Culture, and finally the Chief Executive Officer.",
            "The People and Culture team acknowledges every formal grievance within two working days and "
            "provides a written outcome within fifteen working days. Harassment complaints follow the "
            "Internal Committee process described in the Human Resources Policy Manual and are concluded "
            "within 90 days.",
            "The whistleblower hotline is operated by an external provider and accepts anonymous reports "
            "about financial impropriety, safety violations and retaliation. Reports are reviewed by the "
            "Audit Committee of the board.",
        ],
    ),
    (
        "7. Learning and career development",
        [
            "Every employee has an annual learning budget of INR 40,000 for courses, books, conferences "
            "and certification exams. Requests are approved by the manager and recorded in the learning "
            "portal before purchase.",
            "Engineers are expected to complete two internal technical reviews per quarter and to "
            "present one brown-bag session per half year. The engineering ladder defines four "
            "competencies: technical depth, delivery, design judgement and mentorship.",
            "After four years of continuous service, employees may request a one-month unpaid learning "
            "sabbatical with a documented handover plan.",
        ],
    ),
    (
        "8. Separation checklist",
        [
            "Resignation must be submitted through the HR portal with the notice period defined in the "
            "Human Resources Policy Manual: 60 days for levels L1 to L4 and 90 days for L5 and above. "
            "Notice during probation is 15 days.",
            "Before the last working day, complete the knowledge transfer document, hand over source "
            "code and credentials, return the laptop, badge and any equipment purchased with the "
            "home-office allowance, and attend the exit interview.",
            "Access to email, the virtual private network, the source code host and production systems "
            "is revoked at 18:30 IST on the last working day. Full and final settlement, including "
            "encashment of up to 12 days of earned leave, is paid within 45 days.",
        ],
    ),
    (
        "9. Emergency contacts",
        [
            "Security incidents: security@nexalingo.ai. Facilities and building emergencies: extension "
            "2211 from any office phone. Medical emergencies: dial 108 from any Indian phone; the "
            "Chennai office first-aid room is on the third floor beside the cafeteria.",
            "The business continuity plan designates the Bengaluru office as the alternate site. In the "
            "event of an office closure, the incident commander communicates through the company-wide "
            "chat channel and the emergency SMS list.",
        ],
    ),
]

# ===========================================================================
# 4. ANNUAL REPORT (PDF)
# ===========================================================================
ANNUAL_REPORT_SECTIONS: list[tuple[str, list[str]]] = [
    (
        "Letter from the Managing Director",
        [
            "Financial year 2025, covering 1 April 2024 to 31 March 2025, was the strongest year in "
            "NexaLingo's history. Revenue grew to INR 42.6 crore from INR 28.4 crore in the previous "
            "financial year, an increase of 50 percent. Annual recurring revenue at year end stood at "
            "INR 51.2 crore.",
            "We closed the year with 340 paying customers, up from 198 a year earlier, and a net revenue "
            "retention of 118 percent. Customer logo churn fell to 4.2 percent. The team grew from 156 "
            "to 214 employees, with 126 of those in engineering.",
            "Our strategy remains unchanged: build the most trustworthy document question-answering "
            "platform for regulated industries, where an unsourced answer is worse than no answer.",
        ],
    ),
    (
        "Financial highlights",
        [
            "Revenue: INR 42.6 crore (FY2024: INR 28.4 crore). Growth of 50 percent year on year.",
            "Gross margin improved to 71 percent from 66 percent, driven by caching of embeddings and a "
            "shift of inference workload to smaller models for routine queries.",
            "Net loss narrowed to INR 3.2 crore from INR 5.8 crore in the previous year.",
            "Research and development expenditure was INR 11.8 crore, equal to 27.7 percent of revenue.",
            "Cash and cash equivalents at 31 March 2025 were INR 54.3 crore, representing approximately "
            "36 months of runway at the current burn rate.",
            "Employee benefit expense for the year was INR 26.1 crore. Sales and marketing expense was "
            "INR 9.4 crore and general and administrative expense INR 4.1 crore.",
        ],
    ),
    (
        "Revenue by geography",
        [
            "India contributed 58 percent of revenue, North America 27 percent and Europe 15 percent. "
            "The North American share increased by six percentage points as two enterprise customers in "
            "the insurance sector expanded their deployments.",
            "The Mumbai region (ap-south-1) hosted 61 percent of production workloads by year end. Data "
            "residency requirements continued to drive region selection for Indian financial services "
            "customers.",
        ],
    ),
    (
        "Customers and go-to-market",
        [
            "Average contract value rose to INR 12.4 lakh from INR 9.8 lakh. The top ten customers "
            "accounted for 31 percent of revenue, down from 39 percent, reflecting improved "
            "diversification.",
            "The self-serve Starter and Growth tiers added 212 new customers during the year with an "
            "average time to first answer of 11 minutes. Enterprise sales contributed 78 percent of "
            "revenue.",
            "Partner-led delivery through two systems integrators in the Middle East began in January "
            "2025 and produced the first three contracts in the fourth quarter.",
        ],
    ),
    (
        "Operations and people",
        [
            "Headcount reached 214 at year end, of whom 38 percent are women. Voluntary attrition for "
            "the year was 12.4 percent, below the 18 percent average for Indian software product "
            "companies of a similar size.",
            "The platform processed 41 million queries during the year with a monthly uptime of 99.96 "
            "percent against a 99.9 percent commitment. Two severity-one incidents occurred, both "
            "resolved within the one-hour response target.",
            "The information security programme completed its second SOC 2 Type II audit with no "
            "exceptions and renewed ISO/IEC 27001 certification.",
        ],
    ),
    (
        "Outlook and principal risks",
        [
            "For financial year 2026 the board has approved revenue guidance of INR 64 to 68 crore, "
            "implying growth of 50 to 60 percent. The company expects to reach operating cash-flow "
            "breakeven in the fourth quarter of FY2026.",
            "Principal risks include customer concentration, dependence on third-party model providers, "
            "talent competition in Chennai and Bengaluru, and changes in data-protection regulation. "
            "Mitigations include multi-provider inference routing, on-premise deployment options and "
            "multi-year retention programmes for senior engineers.",
            "The statutory auditor for the year was Raman and Associates, Chartered Accountants. The "
            "board met six times during the year.",
        ],
    ),
]


def _render_pdf(title: str, subtitle: str, sections: list[tuple[str, list[str]]], out_path: Path) -> None:
    """Render a paginated PDF with a running header and footer page numbers."""
    import pymupdf

    page_width, page_height = pymupdf.paper_size("a4")
    left, right = 56, 56
    top, bottom = 64, 56
    body_width = page_width - left - right
    line_height = 14.5
    chars_per_line = 96

    doc = pymupdf.open()

    def new_page(number: int):
        page = doc.new_page(width=page_width, height=page_height)
        # running header / footer (deliberately repetitive: the cleaner removes them)
        page.insert_text(
            (left, 34),
            f"NexaLingo Technologies Pvt. Ltd.  |  {title}",
            fontsize=7.5,
            fontname="helv",
            color=(0.42, 0.45, 0.5),
        )
        page.draw_line(
            pymupdf.Point(left, 40), pymupdf.Point(page_width - right, 40),
            color=(0.8, 0.82, 0.85), width=0.6,
        )
        page.insert_text(
            (page_width - right - 34, page_height - 28),
            f"Page {number}",
            fontsize=7.5,
            fontname="helv",
            color=(0.42, 0.45, 0.5),
        )
        return page

    # -- cover --
    cover = doc.new_page(width=page_width, height=page_height)
    y = 190
    cover.insert_text((left, y), "NexaLingo Technologies Pvt. Ltd.", fontsize=11, fontname="hebo")
    y += 44
    for line in textwrap.wrap(title, 34):
        cover.insert_text((left, y), line, fontsize=26, fontname="hebo", color=(0.09, 0.16, 0.28))
        y += 34
    y += 12
    for line in textwrap.wrap(subtitle, 74):
        cover.insert_text((left, y), line, fontsize=11, fontname="helv", color=(0.32, 0.36, 0.42))
        y += 17
    cover.insert_text(
        (left, page_height - 90),
        "Tidel Park, Taramani, Chennai 600113, Tamil Nadu, India",
        fontsize=8.5,
        fontname="helv",
        color=(0.42, 0.45, 0.5),
    )

    page_number = 2
    page = new_page(page_number)
    y = top + line_height

    def ensure_space(needed: float):
        nonlocal page, y, page_number
        if y + needed > page_height - bottom:
            page_number += 1
            page = new_page(page_number)
            y = top + line_height

    for heading, paragraphs in sections:
        ensure_space(line_height * 3)
        page.insert_text((left, y), heading, fontsize=13.5, fontname="hebo", color=(0.09, 0.16, 0.28))
        y += line_height * 1.7
        for paragraph in paragraphs:
            for line in textwrap.wrap(paragraph, chars_per_line):
                ensure_space(line_height)
                page.insert_text((left, y), line, fontsize=9.6, fontname="helv")
                y += line_height
            y += line_height * 0.45
        y += line_height * 0.6

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path), garbage=3, deflate=True)
    doc.close()
    print(f"  wrote {out_path.relative_to(PROJECT_ROOT)} ({page_number} pages)")


def main() -> int:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    hr_path = DOCS_DIR / "nexalingo_hr_policy.md"
    hr_path.write_text(HR_POLICY_MD, encoding="utf-8")
    print(f"  wrote {hr_path.relative_to(PROJECT_ROOT)} ({len(HR_POLICY_MD):,} chars)")

    faq_path = DOCS_DIR / "nexalingo_product_faq.md"
    faq_path.write_text(PRODUCT_FAQ_MD, encoding="utf-8")
    print(f"  wrote {faq_path.relative_to(PROJECT_ROOT)} ({len(PRODUCT_FAQ_MD):,} chars)")

    _render_pdf(
        "Employee Handbook",
        "Operating practices, security responsibilities and workplace policies — edition 2025",
        HANDBOOK_SECTIONS,
        DOCS_DIR / "nexalingo_employee_handbook.pdf",
    )
    _render_pdf(
        "Annual Report FY2025",
        "Financial statements, business review and outlook for the year ended 31 March 2025",
        ANNUAL_REPORT_SECTIONS,
        DOCS_DIR / "nexalingo_fy2025_annual_report.pdf",
    )

    paper = DOCS_DIR / "research_tracemonkey_jit.pdf"
    if paper.exists():
        print(f"  present {paper.relative_to(PROJECT_ROOT)} ({paper.stat().st_size / 1024:.0f} KB)")
    else:
        print("  WARNING: research_tracemonkey_jit.pdf missing — run scripts/fetch_public_paper.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
