# Chat with PDF

A beginner-friendly Python RAG (Retrieval-Augmented Generation) application that lets you upload PDF files and ask questions about their content using Streamlit, PyPDF, FAISS, and the Gemini API.

## Planned Tech Stack

- **Frontend:** Streamlit
- **PDF Parsing:** PyPDF
- **Vector Search:** FAISS (`faiss-cpu`) + NumPy
- **Embeddings & Answers:** Google Gemini API (`google-genai`)
- **Configuration:** `python-dotenv`

## Project Setup

### 1. Create a virtual environment

```powershell
python -m venv .venv
```

### 2. Activate the virtual environment (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure Gemini API key

Copy `.env.example` to `.env` and add your real API key:

```powershell
Copy-Item .env.example .env
```

Then open `.env` and replace `your_gemini_api_key_here` with your key from Google AI Studio.
