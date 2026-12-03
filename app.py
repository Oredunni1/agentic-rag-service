"""Streamlit frontend for querying the Enterprise RAG FastAPI service."""

import os

import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="📄",
    layout="wide",
)


def _post_json(base_url: str, endpoint: str, query: str) -> tuple[bool, object]:
    """Send a JSON POST request to FastAPI and return (ok, payload_or_error)."""
    url = f"{base_url.rstrip('/')}{endpoint}"
    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(url, json={"query": query})
    except httpx.RequestError as exc:
        return False, f"Cannot reach FastAPI server at {url}: {exc}"

    if response.status_code == 422:
        return False, "Query must not be empty or whitespace-only."
    if response.status_code >= 400:
        detail = response.text.strip() or f"HTTP {response.status_code}"
        return False, f"API error ({response.status_code}): {detail}"

    return True, response.json()


def _render_chunk_card(chunk: dict, index: int) -> None:
    """Render a single RetrievedChunk dict with source, page, and distance."""
    source = chunk.get("source", "unknown")
    page = chunk.get("page", "?")
    distance = chunk.get("distance")
    text = chunk.get("text", "")

    dist_label = f" · dist `{float(distance):.4f}`" if isinstance(distance, (int, float)) else ""
    st.markdown(f"**{index}. `{source}` — Page `{page}`**{dist_label}")
    st.caption(text)


def _render_sources_expander(sources: list[dict], key_prefix: str) -> None:
    """Render expandable source chunks under a chat response."""
    if not sources:
        st.caption("No supporting chunks returned.")
        return

    with st.expander(f"Sources & Chunks ({len(sources)})", expanded=False):
        for idx, chunk in enumerate(sources, start=1):
            _render_chunk_card(chunk, idx)
            if idx < len(sources):
                st.divider()


def _render_chat_mode(api_url: str) -> None:
    """Conversational Q&A mode calling POST /chat with expandable sources."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for turn_idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                _render_sources_expander(msg["sources"], key_prefix=f"hist_{turn_idx}")

    prompt = st.chat_input("Ask a question about your enterprise documents...")
    if prompt is None:
        return

    cleaned = prompt.strip()
    if not cleaned:
        st.warning("Please enter a non-empty question.")
        return

    st.session_state.messages.append({"role": "user", "content": cleaned})
    with st.chat_message("user"):
        st.markdown(cleaned)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            ok, payload = _post_json(api_url, "/chat", cleaned)

        if not ok:
            error_msg = str(payload)
            st.error(error_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg, "sources": []}
            )
            return

        answer = payload.get("answer", "")
        sources = payload.get("sources", [])
        st.markdown(answer)
        _render_sources_expander(sources, key_prefix=f"live_{len(st.session_state.messages)}")
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )


def _render_search_mode(api_url: str) -> None:
    """Direct retrieval mode calling POST /search with side-by-side chunk cards."""
    st.subheader("Chunk Search (`/search`)")
    st.caption("Inspect top matching chunks, page numbers, and cosine distances directly.")

    with st.form(key="search_form"):
        query_input = st.text_input(
            "Search query",
            placeholder="e.g., How does Apple Business keep my business information?",
        )
        submitted = st.form_submit_button("Search Chunks")

    if not submitted:
        return

    cleaned = query_input.strip()
    if not cleaned:
        st.warning("Query must not be empty or whitespace-only.")
        return

    with st.spinner("Querying ChromaDB collection..."):
        ok, payload = _post_json(api_url, "/search", cleaned)

    if not ok:
        st.error(str(payload))
        return

    chunks: list[dict] = payload if isinstance(payload, list) else []
    if not chunks:
        st.info("No matching chunks found within the distance threshold.")
        return

    cols = st.columns(min(len(chunks), 3))
    for idx, chunk in enumerate(chunks):
        with cols[idx % len(cols)]:
            with st.container(border=True):
                _render_chunk_card(chunk, idx + 1)


def main() -> None:
    st.title("Enterprise RAG Assistant")

    with st.sidebar:
        st.header("Controls")
        mode = st.radio("Mode", options=["Chat (/chat)", "Chunk Search (/search)"])
        api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL)
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()

    if mode == "Chat (/chat)":
        _render_chat_mode(api_url)
    else:
        _render_search_mode(api_url)


if __name__ == "__main__":
    main()