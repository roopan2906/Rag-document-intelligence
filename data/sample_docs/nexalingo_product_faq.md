# NexaLingo Document Intelligence — Product FAQ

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
