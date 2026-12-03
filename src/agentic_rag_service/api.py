"""FastAPI route for searching enterprise documents."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from src.agentic_rag_service.retrieve import get_retriever, retrieve_context
from src.agentic_rag_service.generate import generate_answer, NO_ANSWER_MESSAGE

DEFAULT_TOP_K = 3
DEFAULT_DISTANCE_THRESHOLD = 0.75


class QueryRequest(BaseModel):
    query: str

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be empty or whitespace-only.")
        return cleaned


class RetrievedChunk(BaseModel):
    text: str
    source: str
    page: int
    distance: float

class ChatResponse(BaseModel):
    answer: str
    sources: list[RetrievedChunk]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm cached retriever resources once at startup without deprecation warnings."""
    get_retriever()
    yield


app = FastAPI(title="Enterprise RAG Search API", lifespan=lifespan)


@app.post("/search", response_model=list[RetrievedChunk])
def find_chunk(payload: QueryRequest) -> list[RetrievedChunk]:
    rows = retrieve_context(
        query=payload.query,
        top_k=DEFAULT_TOP_K,
        distance_threshold=DEFAULT_DISTANCE_THRESHOLD,
    )
    return [RetrievedChunk(**row) for row in rows]

@app.post("/chat", response_model=ChatResponse)
def chat_with_docs(payload: QueryRequest) -> ChatResponse:
    rows = retrieve_context(
        query=payload.query,
        top_k=DEFAULT_TOP_K,
        distance_threshold=DEFAULT_DISTANCE_THRESHOLD,
    )

    if not rows:
        return ChatResponse(answer=NO_ANSWER_MESSAGE, sources=[])

    sources = [RetrievedChunk(**row) for row in rows]

    try:
        answer = generate_answer(query=payload.query, retrieved_chunks=rows)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"LLM generation failed: {exc}"
        ) from exc

    return ChatResponse(answer=answer, sources=sources)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.agentic_rag_service.api:app", host="127.0.0.1", port=8000, reload=True)