# Chat with PDF

A clean, beginner-friendly Python **Retrieval-Augmented Generation (RAG)** web application that lets you upload a text-based PDF document and ask questions about its content using **Streamlit**, **PyPDF**, **FAISS**, and the **Google Gemini API**.

---

## 1. What Problem This Project Solves

General-purpose AI chatbots do not know the contents of your private documents, study notes, or reports—and copying an entire long PDF into a chat prompt can hit context limits or cause the model to miss specific details.

**Chat with PDF** solves this by:
- Extracting text and page numbers from your uploaded PDF locally.
- Finding only the most relevant excerpts for each question using semantic vector search (FAISS).
- Sending those exact excerpts to Gemini with strict grounding instructions so answers stay tied to your document and cite their source filename and page number.

---

## 2. Main Features

- **Sidebar PDF Upload & Indexing:** Upload a `.pdf` file and process it on demand with a **Process PDF** button.
- **Persistent Session State:** Keeps the FAISS index, text chunks, and chat history in `st.session_state` so embeddings are not regenerated on every question.
- **Clear Chat Button:** Clears conversation history while preserving the processed PDF and FAISS index.
- **Automatic Document Reset:** Uploading a different PDF (or removing the file) automatically clears the old index and chat history.
- **Source References:** Every assistant answer includes an expandable **Sources** section listing the source filename, page number, and retrieved excerpt.
- **Honest Missing-Info & Error Handling:** Reports clearly when an answer is not found in the PDF, warns on blank/scanned PDFs without readable text, and surfaces clear errors for invalid PDFs or missing/invalid API keys.

---

## 3. Technology Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend UI** | Streamlit (`streamlit`) | Interactive sidebar upload, chat interface, session state, and source expanders |
| **PDF Parsing** | PyPDF (`pypdf`) | Extracts text and preserves 1-based page numbers |
| **Embeddings** | Gemini API (`gemini-embedding-001`) | Converts chunks (`RETRIEVAL_DOCUMENT`) and queries (`RETRIEVAL_QUERY`) into 3,072-D vectors |
| **Vector Search** | FAISS (`faiss-cpu`) + NumPy (`numpy`) | Stores `float32` vectors in `IndexFlatL2` for local similarity search |
| **Answer Generation** | Gemini API (`gemini-4-hydrogen`) | Generates grounded answers strictly from retrieved PDF excerpts |
| **Configuration** | `python-dotenv` | Loads `GEMINI_API_KEY` securely from a local `.env` file |

---

## 4. RAG Architecture & Workflow

```text
  [1. Upload PDF]
         │
         ▼
  [2. pdf_utils.extract_pages()] ──► Skips blank pages, keeps page numbers
         │
         ▼
  [3. pdf_utils.chunk_text()]    ──► 800-char chunks, 100-char overlap + metadata
         │
         ▼
  [4. rag_utils.build_faiss_index()]
         │  ├─ Embeds chunks (gemini-embedding-001, RETRIEVAL_DOCUMENT)
         │  └─ Stores float32 vectors in faiss.IndexFlatL2
         ▼
  [5. Stored in st.session_state]
         │
         ├── User asks a question ──► [6. rag_utils.search_chunks()]
         │                                ├─ Embeds question (RETRIEVAL_QUERY)
         │                                └─ Retrieves top 3 chunks + page metadata
         │                                         │
         ▼                                         ▼
  [8. Chat UI + Expandable Sources] ◄── [7. rag_utils.generate_answer()]
                                          └─ Gemini answers strictly from context
```

---

## 5. Project Folder Structure

```text
Chat PDF/
├── .env.example        # Safe template for GEMINI_API_KEY
├── .gitignore          # Excludes .env, .venv/, __pycache__/, and *.pyc
├── README.md           # Project documentation
├── requirements.txt    # Python dependencies
├── pdf_utils.py        # PDF extraction (extract_pages) and chunking (chunk_text)
├── rag_utils.py        # Gemini embeddings, FAISS indexing/search, and Q&A generation
└── app.py              # Streamlit web interface and session state management
```

---

## 6. Installation Instructions

### Prerequisites
- **Python 3.10+** (64-bit recommended on Windows for `faiss-cpu`; developed and tested on Python `3.13.7` 64-bit Windows)
- A **Google Gemini API Key** from [Google AI Studio]

### Setup Steps

1. **Clone the repository**
   ```powershell
   git clone <your-repository-url>
   cd "Chat PDF"
   ```

2. **Create a virtual environment**
   ```powershell
   python -m venv .venv
   ```

3. **Activate the virtual environment**
   - **Windows PowerShell:**
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```

4. **Install dependencies**
   ```powershell
   python -m pip install -r requirements.txt
   ```

---

## 7. Environment Variable Configuration

1. Copy `.env.example` to `.env`:
   - **Windows PowerShell:**
     ```powershell
     Copy-Item .env.example .env
     ```
   - **macOS / Linux:**
     ```bash
     cp .env.example .env
     ```

2. Open `.env` and add your real Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   ```

> **Security Note:** `.env` is listed in `.gitignore` so your API key is never committed to GitHub.

---

## 8. How to Run the Application

With `.venv` activated and `.env` configured:

```powershell
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`), upload a text-based PDF in the sidebar, click **Process PDF**, and start asking questions.

---

## 9. Screenshots

Add screenshots of the running app here after capturing them locally (for example, inside an `assets/` folder):

- **Main Chat Interface & Sidebar Upload:** *(Upload PDF, Process PDF, Clear Chat, and status indicator)*
- **Grounded Answer with Expandable Sources:** *(Assistant reply showing filename, page numbers, and retrieved excerpts)*

---

## 10. How RAG Works in This Project

1. **Extraction (`pdf_utils.extract_pages`):** Uses `pypdf.PdfReader` to read every page with 1-based page numbers (`1, 2, 3...`), skipping blank or image-only pages.
2. **Chunking (`pdf_utils.chunk_text`):** Splits each page's text into 800-character chunks with a 100-character sliding overlap so sentences near boundaries stay intact, attaching `source` (filename) and `page` metadata to every chunk.
3. **Embedding & Indexing (`rag_utils.build_faiss_index`):** Sends chunk text in batches to `gemini-embedding-001` using `task_type="RETRIEVAL_DOCUMENT"`, converts the vectors to a 2D `float32` NumPy array, and adds them to `faiss.IndexFlatL2`. Insertion order preserves a 1-to-1 mapping between FAISS IDs (`0..N-1`) and `chunks[i]`.
4. **Retrieval (`rag_utils.search_chunks`):** Embeds the user's question with `task_type="RETRIEVAL_QUERY"`, queries FAISS for the `top_k=3` nearest vectors by Euclidean (L2) distance, and retrieves the matching chunk text, filename, and page number.
5. **Generation (`rag_utils.generate_answer`):** Formats the retrieved excerpts with source/page headers into a prompt for `gemini-4-hydrogen` with explicit instructions to answer only from the supplied context or clearly state when the answer cannot be found.

---

## 11. Current Limitations and Future Improvements

### Current Limitations
- **Text-based PDFs only:** PyPDF extracts embedded text; scanned image-only PDFs without an OCR text layer return no readable text.
- **Single PDF at a time:** Uploading a new PDF resets the previous FAISS index and chat history.
- **In-memory index only:** The FAISS index lives in `st.session_state` and resets if the browser session ends or the server restarts.
- **Distance-based retrieval:** FAISS always returns the `top_k` closest chunks even for unrelated queries, and pure vector similarity can miss exact identifiers (such as invoice numbers or rare codes).

### Future Improvements
- Multi-PDF upload and combined search across multiple documents at once.
- Saving and reloading FAISS indexes locally on disk.
- Optional OCR fallback for scanned PDFs.
- Hybrid keyword + vector search for better exact-term matching.
