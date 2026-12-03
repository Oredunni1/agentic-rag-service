"""Extract text from PDFs, split it into chunks, and embed it into ChromaDB.

- Chunk_size: Make the splitting into card of size 500.
- Chunk_overlap: For each split, the remaining 50 words should be move to the next card.
"""

# import libraries
import chromadb
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Resolve paths relative to this script's location
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"


def extract_pages(directory: Path) -> list[dict[str, str | int]]:
    """Extract text per page across all PDFs with source and page metadata."""
    pages_data: list[dict[str, str | int]] = []

    if not directory.exists():
        raise FileNotFoundError(f"Raw data directory not found: {directory}")

    for pdf_path in sorted(directory.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages_data.append({
                    "text": page_text,
                    "source": pdf_path.name,
                    "page": page_num,
                })

    return pages_data


def split_pages_to_chunks(
    pages_data: list[dict[str, str | int]],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    word_based: bool = False,
) -> tuple[list[str], list[dict[str, str | int]], list[str]]:
    """Split each page into chunks while keeping source and page metadata."""
    splitter_kwargs: dict[str, object] = {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "separators": ["\n\n", "\n", ". ", " ", ""],
    }
    if word_based:
        # Measure chunk_size and chunk_overlap in words rather than characters
        splitter_kwargs["length_function"] = lambda s: len(s.split())

    splitter = RecursiveCharacterTextSplitter(**splitter_kwargs)

    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    ids: list[str] = []

    for item in pages_data:
        source = str(item["source"])
        page = int(item["page"])
        text = str(item["text"])
        stem = Path(source).stem

        page_chunks = splitter.split_text(text)
        for chunk_idx, chunk in enumerate(page_chunks):
            documents.append(chunk)
            metadatas.append({
                "source": source,
                "page": page,
                "chunk_index": chunk_idx,
            })
            ids.append(f"{stem}_p{page}_c{chunk_idx}")

    return documents, metadatas, ids


def ingest_to_chroma(
    documents: list[str],
    metadatas: list[dict[str, str | int]],
    ids: list[str],
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = "enterprise_docs",
) -> None:
    """Embed chunks locally with all-MiniLM-L6-v2 and persist in ChromaDB."""
    if not documents:
        print("No chunks to ingest.")
        return

    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embed_model.encode(documents, normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"Upserted {len(documents)} chunks into '{collection_name}' at '{chroma_dir}'.")


if __name__ == "__main__":
    pages = extract_pages(RAW_DIR)
    docs, metas, chunk_ids = split_pages_to_chunks(
        pages,
        chunk_size=1000,
        chunk_overlap=150,
        word_based=False,
    )
    ingest_to_chroma(docs, metas, chunk_ids)