"""Streamlit web interface for the Chat with PDF RAG application."""

import streamlit as st

from pdf_utils import chunk_text, extract_pages
from rag_utils import build_faiss_index, generate_answer, search_chunks


def init_session_state():
    """Initialize all keys needed in Streamlit session state."""
    if "faiss_index" not in st.session_state:
        st.session_state.faiss_index = None
    if "chunks" not in st.session_state:
        st.session_state.chunks = []
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "active_file_id" not in st.session_state:
        st.session_state.active_file_id = None
    if "processed_filename" not in st.session_state:
        st.session_state.processed_filename = None
    if "process_error" not in st.session_state:
        st.session_state.process_error = None
    if "process_warning" not in st.session_state:
        st.session_state.process_warning = None


def reset_document_state():
    """Clear the stored FAISS index, chunks, and chat history."""
    st.session_state.faiss_index = None
    st.session_state.chunks = []
    st.session_state.chat_history = []
    st.session_state.processed_filename = None
    st.session_state.process_error = None
    st.session_state.process_warning = None


def clear_chat_history():
    """Clear chat messages while keeping the processed PDF and FAISS index."""
    st.session_state.chat_history = []


def render_sources(sources):
    """Display expandable source filenames, page numbers, and text excerpts."""
    if not sources:
        return

    with st.expander(f"Sources ({len(sources)} retrieved excerpts)"):
        for idx, item in enumerate(sources, start=1):
            if idx > 1:
                st.divider()
            st.markdown(
                f"**Source {idx}:** `{item['source']}` — **Page {item['page']}**"
            )
            st.caption(item["text"])


def main():
    st.set_page_config(
        page_title="Chat with PDF",
        page_icon="📄",
        layout="centered",
    )
    init_session_state()

    # --- Sidebar: Upload & Processing Controls ---
    st.sidebar.title("📄 Chat with PDF")
    st.sidebar.caption("Upload a text-based PDF, process it, and ask questions.")

    uploaded_file = st.sidebar.file_uploader(
        "Upload a PDF file",
        type=["pdf"],
    )

    # Detect when the user uploads a different PDF or clears the uploader.
    if uploaded_file is not None:
        current_file_id = f"{uploaded_file.name}:{uploaded_file.size}"
        if current_file_id != st.session_state.active_file_id:
            reset_document_state()
            st.session_state.active_file_id = current_file_id
    elif st.session_state.active_file_id is not None:
        reset_document_state()
        st.session_state.active_file_id = None

    if uploaded_file is not None:
        st.sidebar.write(f"**Uploaded file:** `{uploaded_file.name}`")
    else:
        st.sidebar.info("No PDF uploaded yet.")

    col1, col2 = st.sidebar.columns(2)
    process_clicked = col1.button(
        "Process PDF",
        disabled=(uploaded_file is None),
        use_container_width=True,
    )
    col2.button(
        "Clear Chat",
        disabled=(len(st.session_state.chat_history) == 0),
        on_click=clear_chat_history,
        use_container_width=True,
    )

    # Run extraction, chunking, embedding, and FAISS indexing when clicked.
    if process_clicked and uploaded_file is not None:
        reset_document_state()
        with st.sidebar:
            with st.spinner(
                "Reading PDF, splitting into chunks, and building FAISS index..."
            ):
                try:
                    pages = extract_pages(uploaded_file)
                    if not pages:
                        st.session_state.process_warning = (
                            "No readable text was found in this PDF. "
                            "It may be empty or contain only scanned images."
                        )
                    else:
                        chunks = chunk_text(pages, filename=uploaded_file.name)
                        index = build_faiss_index(chunks)
                        st.session_state.chunks = chunks
                        st.session_state.faiss_index = index
                        st.session_state.processed_filename = uploaded_file.name
                except (ValueError, RuntimeError) as exc:
                    st.session_state.process_error = str(exc)
                except Exception as exc:
                    st.session_state.process_error = (
                        f"Unexpected error while processing PDF: {exc}"
                    )

    st.sidebar.divider()

    # Show current processing status in the sidebar.
    if st.session_state.process_error:
        st.sidebar.error(st.session_state.process_error)
    elif st.session_state.process_warning:
        st.sidebar.warning(st.session_state.process_warning)
    elif st.session_state.faiss_index is not None:
        st.sidebar.success(
            f"Ready: `{st.session_state.processed_filename}` "
            f"({len(st.session_state.chunks)} chunks indexed)"
        )
    elif uploaded_file is not None:
        st.sidebar.warning("Status: Uploaded. Click **Process PDF** to index it.")
    else:
        st.sidebar.info("Status: Waiting for a PDF file.")

    # --- Main Area: Heading, Welcome Message, and Chat Interface ---
    st.title("📄 Chat with PDF")
    st.write(
        "Upload a PDF in the sidebar, click **Process PDF**, and ask questions "
        "about its content. Answers are generated from retrieved PDF excerpts "
        "with source page references."
    )

    is_ready = st.session_state.faiss_index is not None
    if not is_ready:
        st.info("Please upload and process a PDF in the sidebar before asking questions.")

    # Display previous chat messages saved in session state.
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))

    # Prevent asking questions until a PDF has been processed.
    question = st.chat_input(
        "Ask a question about your PDF...",
        disabled=(not is_ready),
    )

    if question is not None:
        clean_question = question.strip()
        if not clean_question:
            st.warning("Please enter a non-empty question.")
            return

        if not is_ready:
            st.warning("Please upload and process a PDF before asking a question.")
            return

        # Show the user's question right away and save it to chat history.
        st.session_state.chat_history.append(
            {"role": "user", "content": clean_question, "sources": []}
        )
        with st.chat_message("user"):
            st.write(clean_question)

        # Search FAISS using the saved index and ask Gemini for a grounded answer.
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching PDF excerpts and generating Gemini answer..."):
                    retrieved_chunks = search_chunks(
                        clean_question,
                        st.session_state.faiss_index,
                        st.session_state.chunks,
                        top_k=3,
                    )
                    answer = generate_answer(clean_question, retrieved_chunks)

                st.write(answer)
                render_sources(retrieved_chunks)

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": retrieved_chunks,
                    }
                )
                st.rerun()
            except (ValueError, RuntimeError) as exc:
                st.error(f"Could not generate an answer: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error while answering your question: {exc}")


if __name__ == "__main__":
    main()
