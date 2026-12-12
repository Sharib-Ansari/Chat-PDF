"Simple helper functions for reading PDFs and splitting text into chunks."

from pypdf import PdfReader
from pypdf.errors import EmptyFileError, FileNotDecryptedError, PyPdfError


def extract_pages(uploaded_file):
    """Read a PDF file and return a list of non-empty pages with page numbers.

    Each item in the returned list is a dictionary:
        {"page": page_number, "text": extracted_text}
    """
    if uploaded_file is None:
        raise ValueError("No PDF file was provided.")

    # Reset the file pointer to the beginning in case the uploaded file
    # was already read earlier (common with Streamlit UploadedFile objects).
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    try:
        reader = PdfReader(uploaded_file)

        # Encrypted PDFs cannot be read without a password.
        if reader.is_encrypted:
            raise ValueError(
                "This PDF is password-protected and cannot be read."
            )

        pages = []

        # Loop through every page starting at page 1 (human-friendly numbering).
        for page_number, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned_text = raw_text.strip()

            # Skip pages that contain no readable text (blank or scanned images).
            if cleaned_text:
                pages.append(
                    {
                        "page": page_number,
                        "text": cleaned_text,
                    }
                )

        return pages

    except EmptyFileError as exc:
        raise ValueError("The PDF file is empty (0 bytes).") from exc
    except FileNotDecryptedError as exc:
        raise ValueError(
            "This PDF is password-protected and cannot be read."
        ) from exc
    except FileNotFoundError as exc:
        raise ValueError("The PDF file could not be found.") from exc
    except PyPdfError as exc:
        raise ValueError(f"Could not read the PDF file: {exc}") from exc


def chunk_text(pages, filename, chunk_size=800, overlap=100):
    """Split extracted PDF pages into smaller overlapping text chunks.

    Each item in the returned list is a dictionary:
        {"text": chunk_string, "source": filename, "page": page_number}
    """
    # Validate parameters so invalid values cannot cause an infinite loop.
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap < 0:
        raise ValueError("overlap cannot be negative.")
    if overlap >= chunk_size:
        raise ValueError(
            "overlap must be smaller than chunk_size so the loop moves forward."
        )

    chunks = []

    for page_item in pages:
        page_number = page_item["page"]
        text = page_item["text"].strip()

        # Skip empty text entries if any were passed in.
        if not text:
            continue

        start = 0
        text_length = len(text)

        while start < text_length:
            end = start + chunk_size
            chunk = text[start:end].strip()

            if chunk:
                chunks.append(
                    {
                        "text": chunk,
                        "source": filename,
                        "page": page_number,
                    }
                )

            # Stop once we have reached the end of this page's text.
            # Without this check, the overlap step could create an extra
            # redundant mini-chunk at the very end.
            if end >= text_length:
                break

            # Move forward by (chunk_size - overlap) so consecutive chunks
            # share `overlap` characters of context.
            start = end - overlap

    return chunks
