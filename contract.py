"""
Contract Q&A with RAG (Retrieval-Augmented Generation)
====================================================
A clean, beginner-friendly version of a RAG pipeline over PDF contracts.

Note on the videos:
  The tutorial videos use OpenAI (`OPENAI_API_KEY`). Here we use Google Gemini
  (`GEMINI_API_KEY`) instead — the concepts and flow are 100% the same, just
  using Google's SDK (`google-genai`).

How the 4-day concepts fit together in this file:
  - Day 2 (Embeddings & Cosine Similarity): Section 2 & Section 6
  - Day 3 (PDF Extraction & the RAG Idea):  Section 3 & Section 6
  - Day 4 (Documents, Metadata & Chunks):   Section 3, Section 4 & Section 5

Run:
  python contract.py            # uses saved vectors if already indexed, then starts Q&A
  python contract.py --reindex  # wipes the saved vectors and re-reads all PDFs
"""

import os
import sys
import time
from pathlib import Path

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from dotenv import load_dotenv
from google import genai
from google.genai import errors
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


# ==============================================================================
# 1. SETUP — API Keys & Settings
# ==============================================================================
# Load secrets from the `.env` file so we don't hardcode our API key in code.
load_dotenv(override=True)

api_key = os.getenv("GEMINI_API_KEY", "").strip()
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Make sure it is set in your .env file.")

# Our connection to Google Gemini (used for both embeddings and answering questions).
ai_client = genai.Client(api_key=api_key)

EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"

CONTRACTS_DIR = "data/contracts"      # Folder where your CUAD PDFs live
CHROMA_PATH = "chroma_persistent_storage"  # Folder where ChromaDB saves vectors on disk
COLLECTION_NAME = "contracts_simple"

# Chunking settings (used in Day 4):
# Each chunk is ~1000 characters, with 200 characters overlapping with the next chunk
# so we don't accidentally slice a sentence or clause right in half.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5  # How many matching chunks to send to the LLM per question


# ==============================================================================
# 2. DAY 2 CONCEPT — EMBEDDINGS (Text -> Meaning Vectors)
# ==============================================================================
# Computers can't compare "meaning" directly from raw words.
# An embedding model turns a piece of text into a list of numbers (a vector).
# Texts with similar meanings end up with vectors pointing in a similar direction!
#
# ChromaDB needs a small wrapper class so it knows how to call Gemini's embedding
# model whenever we add chunks or search with a question.
class GeminiEmbeddingFunction(EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        all_embeddings = []
        batch_size = 50  # Gemini free tier allows 100 texts/minute

        for i in range(0, len(input), batch_size):
            batch = list(input[i : i + batch_size])
            while True:
                try:
                    response = ai_client.models.embed_content(
                        model=EMBEDDING_MODEL,
                        contents=batch,
                    )
                    all_embeddings.extend(e.values for e in response.embeddings)
                    break
                except errors.ClientError as e:
                    if e.code == 429:
                        print("  Free-tier limit (100/min) reached, waiting 62s...")
                        time.sleep(62)
                    else:
                        raise

            print(f"  Embedded {min(i + batch_size, len(input))}/{len(input)} chunks")

        return all_embeddings


# ==============================================================================
# 3. DAY 3 & 4 CONCEPT — DOCUMENTS, METADATA & PDF EXTRACTION
# ==============================================================================
# A "Document" has two parts:
#   1. The actual text content (what the contract says).
#   2. Metadata ("data about the data"): e.g. which file it came from and what page.
#
# Keeping metadata attached lets us tell the user: "Found in X.pdf, page 4".
def load_pdfs(folder: str) -> list[dict]:
    """Read every PDF in `folder` and return one dict per page with its metadata."""
    pdf_files = sorted(Path(folder).glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No .pdf files found in '{folder}'.")

    pages = []
    for path in pdf_files:
        reader = PdfReader(str(path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue  # Skip blank or scanned-image pages with no selectable text

            pages.append({
                "text": text,
                "metadata": {
                    "source_filename": path.name,
                    "page_number": page_num,
                },
            })

    print(f"Loaded {len(pages)} pages from {len(pdf_files)} PDF(s).")
    return pages


# ==============================================================================
# 4. DAY 4 CONCEPT — NODES & CHUNKING (Splitting Documents into Pieces)
# ==============================================================================
# Contracts can be 30+ pages long. If we embed a whole contract as one giant vector,
# its specific details get blurred together.
# Instead, we split each page into smaller chunks (called "Nodes" in LlamaIndex).
# Every chunk inherits the page's metadata (filename + page_number).
def split_into_chunks(pages: list[dict]) -> list[dict]:
    """Break each page into overlapping chunks, keeping the page's metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = []
    for page in pages:
        pieces = splitter.split_text(page["text"])
        for i, piece_text in enumerate(pieces):
            chunk_id = f"{page['metadata']['source_filename']}_p{page['metadata']['page_number']}_c{i}"
            chunks.append({
                "id": chunk_id,
                "text": piece_text,
                "metadata": page["metadata"],  # Inherits filename & page_number
            })

    print(f"Created {len(chunks)} chunks.")
    return chunks


# ==============================================================================
# 5. DAY 4 CONCEPT — VECTOR STORE (Saving Chunks + Vectors in ChromaDB)
# ==============================================================================
# Think of ChromaDB as a searchable database for embeddings (similar to
# LlamaIndex's VectorStoreIndex). Saving it to disk (`PersistentClient`) means
# we only pay the time/API cost to embed the PDFs ONCE.
#
# Notice `"hnsw:space": "cosine"`: that tells ChromaDB to use Cosine Similarity
# (from Day 2!) to measure how close a question is to each contract chunk.
def get_vector_store(reset: bool = False):
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=GeminiEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )


def index_contracts(collection):
    """Load PDFs -> chunk them -> embed & save into ChromaDB (only if empty)."""
    if collection.count() > 0:
        print(f"Using existing index ({collection.count()} chunks already saved).")
        return

    pages = load_pdfs(CONTRACTS_DIR)
    chunks = split_into_chunks(pages)
    if not chunks:
        print("No extractable text found in the PDFs.")
        return

    print("Embedding and saving chunks to ChromaDB...")
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    print("Done! Contracts are ready for Q&A.")


# ==============================================================================
# 6. DAY 3 CONCEPT — THE RAG PIPELINE (Retrieve -> Augment -> Generate)
# ==============================================================================
# When you ask a question, RAG does 3 simple steps:
#   1. RETRIEVE: Embed your question and use cosine similarity to grab the
#                TOP_K closest contract chunks from ChromaDB.
#   2. AUGMENT:  Paste those chunks into a prompt as "context" for the LLM.
#   3. GENERATE: Ask Gemini to answer ONLY using that context, and cite sources.
def ask_contracts(collection, question: str) -> str:
    # Step 1: RETRIEVE (ChromaDB embeds `question` using GeminiEmbeddingFunction)
    results = collection.query(
        query_texts=[question],
        n_results=TOP_K,
        include=["documents", "metadatas"],
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    if not docs:
        return "No matching contract excerpts found."

    # Day 5: Print the retrieved chunks so we can inspect what the vector DB found
    print("\n--- Retrieved Chunks ---")
    for i, (text, meta) in enumerate(zip(docs, metas), start=1):
        print(f"\n[{i}] {meta['source_filename']} (Page {meta['page_number']})")
        print(text[:400] + ("..." if len(text) > 400 else ""))
    print("\n------------------------")

    # Step 2: AUGMENT (format the retrieved chunks with their metadata labels)
    context_blocks = []
    for i, (text, meta) in enumerate(zip(docs, metas), start=1):
        label = f"[{i}] {meta['source_filename']} (Page {meta['page_number']})"
        context_blocks.append(f"{label}\n{text}")
    context = "\n\n---\n\n".join(context_blocks)

    prompt = (
        "You are a helpful contract assistant. Answer the question using ONLY the "
        "contract excerpts below. Cite the excerpt number(s) like [1] or [2] in your "
        "answer. If the answer isn't in the excerpts, say you don't have enough information.\n\n"
        f"Excerpts:\n{context}\n\n"
        f"Question: {question}"
    )

    # Step 3: GENERATE
    response = ai_client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
    )

    # Show the answer plus a clean list of the sources we pulled from
    sources = "\n".join(
        f"  [{i}] {m['source_filename']}, Page {m['page_number']}"
        for i, m in enumerate(metas, start=1)
    )
    return f"{response.text}\n\nSources:\n{sources}"


# ==============================================================================
# 7. RUN IT — Simple Interactive Q&A Loop
# ==============================================================================
if __name__ == "__main__":
    reindex = "--reindex" in sys.argv
    collection = get_vector_store(reset=reindex)
    index_contracts(collection)

    print("\nAsk anything about your contracts! (Type 'exit' to quit.)")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break

        print("\n" + ask_contracts(collection, question))
