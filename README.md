# Cited RAG Assistant over User Guides and FAQs

A cited Retrieval-Augmented Generation (RAG) assistant built with Python 3.13, FastAPI, `BAAI/bge-base-en-v1.5` (CPU), local Qdrant, BM25, `cross-encoder/ms-marco-MiniLM-L-6-v2`, Reciprocal Rank Fusion (RRF), and a remote Ollama-compatible gateway.

---

## 1. Setup & Running

### Prerequisites
- Python 3.13 via `uv`
- `.env` in the repository root (copy from `.env.example` and fill in `OLLAMA_BASE_URL` and `OLLAMA_API_KEY`; never commit `.env`).

### Install & Ingest
```powershell
uv sync --python 3.13
$env:PYTHONPATH='src'; uv run python -m rag_faqs.ingest
```
This reads `data/raw/faqs/*.docx` and `data/raw/guides/*.pdf` (read-only) and writes `data/chunks/chunks.jsonl` (`185` chunks: `126` FAQs, `59` guides).

### Start the Server & UI
```powershell
$env:PYTHONPATH='src'; uv run uvicorn rag_faqs.api:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

### Run Tests & Checks
```powershell
uv run ruff check .
uv run mypy src tests
uv run pytest -q
```

---

## 2. Architecture
- **Ingestion (`src/rag_faqs/ingest.py`, `loaders/`):** Separate pipelines for `.docx` FAQs and `.pdf` guides, writing deterministic `chunk_id`s to `data/chunks/chunks.jsonl`.
- **Indexing & Retrieval (`src/rag_faqs/retrieval/index.py`):**
  - Local Qdrant (`data/qdrant`) with `BAAI/bge-base-en-v1.5` embeddings (CPU).
  - `BM25Okapi` lexical index.
  - Metadata filters (`product`, `doc_type`) applied inside both BM25 and Qdrant.
  - Auto-detection of product names in queries (`detect_products_in_query`).
  - 4 modes: `bm25`, `vector`, `hybrid` (RRF, `k=60`), `hybrid_rerank` (RRF + `cross-encoder/ms-marco-MiniLM-L-6-v2`, default).
- **Generation & Validation (`src/rag_faqs/llm.py`, `qa.py`):**
  - `LLMProvider` interface with `OllamaProvider` (remote gateway) and `MockLLMProvider` (offline tests).
  - Ambiguity check (`needs_clarification`), JSON parsing, citation ID verification, and `Decimal` whole-number + paise-to-INR conversion validation (1 retry, then `rejected`).
- **API & UI (`src/rag_faqs/api.py`, `static/index.html`):** FastAPI serving `/`, `/api/ask`, `/api/filters`, `/api/health`. Plain HTML/CSS/JS with dark/light themes, `Ctrl+Enter` submit, expandable citations, and a collapsible retrieved-chunks debug panel.

---

## 3. Chunking Choices
- **FAQs (`python-docx`):** One chunk per Q&A pair (Heading 1 = `category`, Heading 2 = `ID: question`). No overlap or merging. Prefixed with `[Product: <product> | FAQ | Category: <category>]`.
- **Guides (`PyMuPDF` + `pdfplumber`):**
  - Footers removed by bottom-margin position (`y0 >= page_height - 55`) and regex on every page.
  - Tables extracted via `pdfplumber` as Markdown tables; overlapping `PyMuPDF` text blocks excluded to limit duplication (some header text can still leak, e.g. the PayFlow "1. Overview" chunk).
  - Split by heading hierarchy (target ≤ 400 tokens, hard max 450 tokens using `BAAI/bge-base-en-v1.5` tokenizer), keeping numbered steps and warnings together where they fit.
  - Prefixed with `[Product: <product> | Version/Updated | Section: <section>]`.

---

## 4. Retrieval Comparison (`eval/eval_questions.csv`, 21 Answerable Questions)
Scored by normalized verbatim evidence matching (`eval/source_mapping.json`), excluding `unanswerable` (4) and `ambiguous` (1) questions:

| Mode | No Filter (Hit@5 / FullHit / MRR) | Auto-Product Filter (Hit@5 / FullHit / MRR) |
| :--- | :--- | :--- |
| `naive_baseline` (400-tok fixed, vector-only) | `16/21 (0.762)` / `0.762` / `0.667` | — |
| `bm25` | `21/21 (1.000)` / `1.000` / `0.810` | `21/21 (1.000)` / `1.000` / `0.810` |
| `vector` | `21/21 (1.000)` / `1.000` / `0.921` | `21/21 (1.000)` / `1.000` / `0.921` |
| `hybrid` (RRF) | `21/21 (1.000)` / `1.000` / `0.897` | `21/21 (1.000)` / `1.000` / `0.873` |
| `hybrid_rerank` (RRF + CrossEncoder) | `21/21 (1.000)` / `1.000` / **`0.976`** | `21/21 (1.000)` / `1.000` / **`0.976`** |

---

## 5. End-to-End Answer Results (`eval/results.json`, 26 Questions)
Run with `hybrid_rerank` (`top_k=5`) through the real gateway (1 LLM call per answered/not_found question, 0 retries, 0 gateway errors):
- **Overall:** `24/26` correct (`92.3%`), `0` invalid citations, `4/4` unanswerable abstentions, `1/1` ambiguous clarification, `1/1` false-premise correction.
- **By question type:**
  - `direct`: `3/3`
  - `paraphrase`: `2/2`
  - `table`: `3/3`
  - `version`: `2/2`
  - `ambiguous`: `1/1` (`needs_clarification`)
  - `disambiguation`: `2/2`
  - `numeric`: `1/1` (`INR 1250.00`)
  - `cross-doc`: `1/1`
  - `unanswerable`: `4/4` (`not_found`)
  - `false premise`: `1/1`
  - `conditional`: `1/2` — **Failure:** Q13 (`Is a receipt needed for a INR 500 meal?`) answered `No` instead of `Yes, above INR 300`.
  - `multi-hop`: `3/4` — **Failure:** Q26 (`Are accident related dental costs covered in the first week of a SecureLife policy?`) answered `No` instead of `Yes, accidents from day one and dental after accident`.

---

## 6. Limitations
- **Lenient grading:** 24/26 is scored on the core answer; five passing answers omit a secondary detail from the expected answer.
- **Small test set:** 26 questions is a small evaluation set and does not cover all edge cases.
- **Iterative development:** Evidence strings, prompts, and code were revised during testing.
- **Loose evidence strings:** Some evidence strings in `source_mapping.json` are short (e.g., `"5 GB"`).
- **Number validation scope:** The conversion check only handles divide-by-100 (paise to INR) and does not catch a missing conversion if the model omits it. The number regex also splits Indian-format amounts such as `1,00,000`.
- **Entailment not checked:** Validation checks that citation IDs exist and numbers appear in the cited text, but does not check that the answer logically follows from the cited text (Q13 and Q26 passed validation while wrong).
- **Keyword-based clarification:** Ambiguity detection relies on a keyword regex (`AMBIGUOUS_GENERIC_RE`) when no product is named.
- **Prompting format:** System prompt and retrieved documents are sent as one prompt string to the gateway.
- **Gateway-served model:** Generation depends on the remote gateway model (`llama-3-1-70b-instruct` text completion), which can vary across runs.
