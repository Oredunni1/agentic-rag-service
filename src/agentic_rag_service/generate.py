"""Generate grounded answers with citations from retrieved chunks using Groq.

- Context formatting: You label each non-empty chunk as [Chunk N | Source: <source>, p. <page>] followed by its text, giving the model explicit provenance for [Source, p. X] citations.

- Unrelated queries: High cosine-distance chunks get filtered out by DEFAULT_DISTANCE_THRESHOLD = 0.75 (returning an empty sources list and fallback message), and any borderline chunks that pass still face the strict system prompt forbidding outside knowledge.

- API key & model loading: GROQ_API_KEY lives in .env and is loaded via load_dotenv() + os.getenv("GROQ_API_KEY") inside a @lru_cache(maxsize=1) client getter rather than hardcoded or re-created on every request.

"""

import os
from functools import lru_cache
from typing import Any
from dotenv import load_dotenv

load_dotenv()

from groq import Groq

NO_ANSWER_MESSAGE = "I cannot find the answer in the provided documents."

SYSTEM_PROMPT = (
    "You are a precise enterprise assistant. Answer the user's question strictly "
    "using ONLY the provided context. Do not use outside knowledge or guess. "
    f'If the answer is not present in the context, reply with: "{NO_ANSWER_MESSAGE}" '
    "When you use facts from the context, cite them using [Source, p. X] at the "
    "end of the relevant sentence or paragraph."
)


@lru_cache(maxsize=1)
def get_groq_client() -> Groq:
    """Initialize and cache the Groq client once per process."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY environment variable is not set.")
    return Groq(api_key=api_key)


def format_chunks_context(retrieved_chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunk dicts into a single readable context string."""
    formatted_blocks: list[str] = []
    chunk_num = 0

    for item in retrieved_chunks:
        text = str(item.get("text", "")).strip()
        if not text:
            continue

        chunk_num += 1
        source = str(item.get("source", "unknown"))
        page = item.get("page", "?")
        formatted_blocks.append(
            f"[Chunk {chunk_num} | Source: {source}, p. {page}]\n{text}"
        )

    return "\n\n".join(formatted_blocks)


def generate_answer(query: str, retrieved_chunks: list[dict[str, Any]]) -> str:
    """Generate an answer from retrieved chunks using Groq chat completions."""
    if not retrieved_chunks:
        return NO_ANSWER_MESSAGE

    context_str = format_chunks_context(retrieved_chunks)
    if not context_str:
        return NO_ANSWER_MESSAGE

    user_prompt = f"Context:\n{context_str}\n\nQuestion:\n{query}"
    client = get_groq_client()

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )

    content = (response.choices[0].message.content or "").strip()
    return content or NO_ANSWER_MESSAGE