# Contract Intelligence Machine (RAG Project)

A beginner-friendly **Retrieval-Augmented Generation (RAG)** project that reads PDF legal contracts, stores their meaning in a local vector database, and answers questions with source citations (contract filename + page number).

The reference tutorials I followed used **OpenAI**, so I adapted everything to work with **Google Gemini** (`GEMINI_API_KEY`) using `google-genai`, `chromadb`, `pypdf`, `langchain-text-splitters`, and `python-dotenv`.

---

## Project Structure

```text
rag_project/
├── data/
│   └── contracts/                  # 5 CUAD PDF contracts
├── chroma_persistent_storage/      # Saved vector database (created after indexing)
├── venv/                           # Python virtual environment (Miniconda Python 3.13)
├── .env                            # Stores GEMINI_API_KEY (not committed)
├── contract.py                     # Simplified, study-friendly RAG pipeline
├── download_5_pdfs.py              # Script used to fetch sample contracts
└── README.md                       # Project notes & 7-day learning log
```

---

## How to Run

```powershell
# Run using the virtual environment directly (no Activate.ps1 needed)
.\venv\Scripts\python.exe contract.py

# Or rebuild the vector index from scratch
.\venv\Scripts\python.exe contract.py --reindex
```

---

## My 7-Day Learning Log

### Day 1: Setup
**Goal:** Set up Python, dependencies, and API keys to run the project locally.

**What I built / learned:**
* Created a `.env` file to store `GEMINI_API_KEY` safely outside the code.
* Required packages: `google-genai`, `chromadb`, `pypdf`, `python-dotenv`, and `langchain-text-splitters`.

**Errors & Difficulties Faced:**
1. **`Python was not found` (Microsoft Store shortcut):** Running `python contract.py` triggered the Windows Microsoft Store alias instead of a real Python installation.
2. **Broken `venv` (`pyvenv.cfg` pointing to missing Python 3.14):** My old `venv` pointed to `C:\Users\mukhe\AppData\Local\Python\pythoncore-3.14-64\python.exe`, which was no longer on the machine, so `.\venv\Scripts\python.exe` failed.
3. **`Activate.ps1 cannot be loaded because running scripts is disabled`:** PowerShell's default execution policy blocked `.\venv\Scripts\Activate.ps1`.
4. **How I fixed it:**
   * Deleted the broken `venv` and recreated it using Miniconda (`C:\Users\mukhe\miniconda3\python.exe -m venv venv`).
   * Installed all 5 packages into the new `venv` with `.\venv\Scripts\python.exe -m pip install ...`.
   * Ran scripts directly with `.\venv\Scripts\python.exe contract.py` so I don't even need `Activate.ps1` (or enabled it with `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`).

---

### Day 2: Embeddings
**Goal:** Understand how text embeddings and cosine similarity work.

**What I built / learned:**
* Computers cannot compare the *meaning* of sentences using raw words alone. An **embedding model** (`gemini-embedding-001`) converts text into a list of numbers (a vector). Texts with similar meanings end up pointing in a similar direction.
* **Cosine similarity** measures the angle between two vectors. In `contract.py`, ChromaDB is configured with `metadata={"hnsw:space": "cosine"}` so it finds the chunks whose meaning is closest to my question.

**Errors & Difficulties Faced:**
1. **`429 RESOURCE_EXHAUSTED` (Free-tier rate limit):** My 5 PDFs produced **246 chunks**. Google's free tier allows **100 embedding requests per minute**, so sending batch 3 (chunks 101–150) immediately crashed with `429`.
   * **Fix:** Updated `GeminiEmbeddingFunction.__call__` in `contract.py` to send 50 chunks per batch, catch `429` errors, wait `62s`, and retry automatically while printing progress (`Embedded 50/246 chunks`, etc.).
2. **`DeprecationWarning: GeminiEmbeddingFunction does not implement __init__`:**
   * **Fix:** Added a simple `def __init__(self): pass` to `GeminiEmbeddingFunction`.

---

### Day 3: The RAG Idea
**Goal:** Understand why RAG is needed, extract text from real contracts, and connect an LLM to answer questions.

**What I built / learned:**
* LLMs don't know my private PDFs, and pasting 68 pages into every prompt is slow and expensive. **RAG (Retrieval-Augmented Generation)** solves this in 3 steps:
  1. **Retrieve:** Embed the user's question and fetch the top 5 (`TOP_K = 5`) most similar contract chunks from ChromaDB.
  2. **Augment:** Format those 5 chunks with their filename and page number into a prompt.
  3. **Generate:** Ask Gemini to answer *only* using those excerpts and cite them as `[1]`, `[2]`, etc.
* Downloaded 5 contracts from CUAD into `data/contracts/` (68 pages total) and extracted text page by page using `pypdf.PdfReader` in `load_pdfs()`.

**Errors & Difficulties Faced:**
1. **`404 NOT_FOUND` on `gemini-2.5-flash`:** When I asked my first question, the API returned:
   `This model models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite...`
   * **Fix:** Updated `CHAT_MODEL = "gemini-3.5-flash-lite"` in `contract.py`. Because ChromaDB already saved the 246 embeddings on disk, I didn't have to re-embed anything—the next run went straight to Q&A.

---

### Day 4: LlamaIndex Concepts (Documents, Metadata, Nodes & Vector Store)
**Goal:** Understand Documents, Metadata, Chunking/Nodes, and persistent Vector Stores.

**What I built / learned:**
* My original `contract.py` was ~707 lines long with complex regex splitters, query expansion, HyDE, SHA-256 versioning, and neighbor-chunk linking. It was too confusing to learn from, so I **simplified `contract.py` to ~250 lines** with plain, human-style study comments marking where each concept is used.
* **Documents & Metadata (`load_pdfs`):** Kept the contract text separate from its metadata (`source_filename`, `page_number`) so every answer can cite the exact PDF and page.
* **Nodes & Chunking (`split_into_chunks`):** Split each page into `1000`-character chunks with `CHUNK_OVERLAP = 200` using `RecursiveCharacterTextSplitter` so clauses aren't sliced cleanly in half without context. Each chunk inherits its page's metadata.
* **Persistent Vector Store (`get_vector_store` / `index_contracts`):** Saved all 246 chunks in `chroma_persistent_storage/` (collection `contracts_simple`), which acts like LlamaIndex's `VectorStoreIndex`—embedding happens once, and future runs load straight from disk.

---

### Day 5: Baseline Q&A
**Goal:** Ask 5 questions across all 5 contracts, print the retrieved chunks for every answer, and check which answers are wrong or hallucinated and why.

**Change made in `contract.py`:**
* Updated `ask_contracts()` to print `--- Retrieved Chunks ---` (chunk number, filename, page number, and text preview) before every answer so I can inspect what ChromaDB actually retrieved.

#### Test Results & Terminal Output

> *Tip: If you take a screenshot of your terminal output, save it as `screenshots/day5_qa.png` and link it here: `![Day 5 Q&A Test](screenshots/day5_qa.png)`.*

```text
Using existing index (246 chunks already saved).
```

1. **Co-Branding Agreement (`2ThemartComInc...pdf`)**
   * **Question:** `In the 2TheMart and i-Escrow agreement, how are the advertising fees calculated and how often must i-Escrow provide reports?`
   * **Retrieved:** 5/5 chunks from `2ThemartComInc...pdf` (chunks `[1]` and `[2]` on Page 3 had Sections 5.1 & 5.2).
   * **Answer:** 0.025% × average Transaction amount from all Customers in the preceding quarter (per Transaction Inquiry); reports due within 2 weeks after each calendar quarter.
   * **Verdict:** **Correct** (No hallucination).

2. **Services Agreement (`ABILITYINC...pdf`)**
   * **Question:** `In the Services Agreement with Telcostar and Ability Computer & Software Industries, what is the service fee markup and how many days notice is required to terminate without cause?`
   * **Retrieved:** `[1]`, `[3]`, `[4]` from `ABILITYINC...pdf`, **plus** `[2]` from `2ThemartComInc...pdf` (Page 8) and `[5]` from `ACCURAYINC...pdf` (Page 14).
   * **Answer:** Actual cost + 10% service fee `[4]`; at least 90 days' prior written notice `[3]`.
   * **Verdict:** **Factually Correct, with 2 retrieval quirks:**
     * *Cross-contract noise:* Chunks `[2]` and `[5]` came from unrelated contracts because they also contain the word "terminate".
     * *Mid-sentence chunk cut:* Chunk `[3]` started mid-sentence (`"expenses incurred, by providing at least 90..."`), cutting off `"without cause"` at the start of Section 3.2, so the LLM labeled it `"without cause / for expenses incurred"`.

3. **Joint Venture Agreement (`ACCELERATEDTECHNOLOGIESHOLDINGCORP...pdf`)**
   * **Question:** `What is the name of the Joint Venture formed by Collectible Concepts Group and Pivotal Self Service Tech, and how are income and losses divided?`
   * **Retrieved:** 5/5 chunks from `ACCELERATED...pdf` (Pages 1 & 3).
   * **Answer:** Name is **MightyCell Batteries** (`[4]`); 50% to Collectible Concepts Group, Inc. and 50% to Pivotal Self Service Tech, Inc. (`[1]`).
   * **Verdict:** **Factually Correct, but wrong citation number:** The 50/50 split text is actually in **chunk `[2]`**, not `[1]` (`[1]` is Section 5 on Powers & Authority).

4. **Distributor Agreement (`ACCURAYINC...pdf`)**
   * **Question:** `In the Accuray and Siemens Distributor Agreement, how long does a Quote remain valid and what is Accuray's standard delivery lead time?`
   * **Retrieved:** 5/5 chunks from `ACCURAYINC...pdf` (Pages 3, 4, 7).
   * **Answer:** Quote valid for at least 6 months (`[1, 3]`); standard delivery lead time is 6 months (`[2]`).
   * **Verdict:** **Correct** (No hallucination).

5. **Endorsement Agreement (`ADAMSGOLFINC...pdf`) — Redaction / Hallucination Test**
   * **Question:** `In the Adams Golf Endorsement Agreement, who is the consultant, what is the contract territory, and when does the contract terminate?`
   * **Retrieved:** 5/5 chunks from `ADAMSGOLFINC...pdf` (Pages 2, 3, 6, 10).
   * **Answer:** Consultant is **Tom Watson** `[2]`; territory is the **entire world** `[1]`; termination date is **`[*****]` day of `[*****]`** (commencing Sept 1, 2004, for `[* ****]` years and `[*****]` months) `[2, 3]`.
   * **Verdict:** **Correct** — passed the hallucination check by reporting the redacted `[*****]` placeholders instead of inventing a date.

---

### Day 6: Test Set
**Goal:** Turn the 5 baseline questions and verified PDF answers into a structured test set to measure improvements.

**What I learned & planned:**
* Having a fixed **test set** (question + expected facts + expected source PDF & page) lets me test any future change—like metadata filtering (`where={"source_filename": ...}`), larger/smaller `CHUNK_SIZE`, or clause-aware splitting—and immediately see if retrieval accuracy improves or breaks.
* **Test Cases Captured:**
  1. **Multi-section factual lookup** (2TheMart: fee formula + reporting frequency, Page 3).
  2. **Cross-contract filtering test** (Ability Inc.: 10% markup + 90-day notice, Pages 3–4 — tests whether unrelated contracts leak into `TOP_K`).
  3. **Citation accuracy test** (Joint Venture: MightyCell Batteries + 50/50 split, Page 1 — checks that the LLM cites the right chunk number).
  4. **Long-document retrieval** (Accuray, 32 pages: Quote validity + lead time, Pages 3–4).
  5. **Redaction / anti-hallucination test** (Adams Golf: Tom Watson + entire world + `[*****]` redacted end date, Pages 2–3).

---

### Day 7: Rest
Taking a break after building and testing the end-to-end RAG pipeline, fixing environment/API hurdles, and logging the first baseline evaluation.
