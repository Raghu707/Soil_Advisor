import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from docx import Document
from pypdf import PdfReader
 

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge_base"
DOCUMENTS_DIR = KNOWLEDGE_DIR / "documents"
INDEX_PATH = KNOWLEDGE_DIR / "index.json"
CHROMA_DIR = KNOWLEDGE_DIR / "chroma"
SUPPORTED_EXTENSIONS = {".docx", ".md", ".pdf", ".txt"}
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180
DEFAULT_TOP_K = 4
MINIMUM_SCORE = 0.15
SEMANTIC_MAX_COSINE_DISTANCE = 0.5
RECIPROCAL_RANK_CONSTANT = 60
RETRIEVAL_CANDIDATE_MULTIPLIER = 3
CHROMA_BATCH_SIZE = 256
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
logger = logging.getLogger("soiladvisor.rag")

_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
_STOP_WORDS = {
    "a", "aber", "als", "am", "an", "and", "auch", "auf", "aus", "bei",
    "bin", "bis", "by", "das", "dass", "dem", "den", "der", "des", "die",
    "do", "du", "ein", "eine", "einer", "eines", "er", "es", "for", "from",
    "für", "hat", "have", "how", "ich", "im", "in", "ist", "it", "mit", "my",
    "nach", "not", "of", "or", "on", "oder", "paper", "papers", "the", "this",
    "to", "und", "von", "was", "we", "welche", "welcher", "wenn", "wie",
    "with", "zu", "zum", "zur",
}


@dataclass(frozen=True)
class Passage:
    source: str
    page: int | None
    chunk: int
    text: str
    score: float

    def citation(self) -> dict[str, str | int | None]:
        return {"document": self.source, "page": self.page}


@lru_cache(maxsize=4)
def _chroma_client(path: str):
    return chromadb.PersistentClient(path=path)


def _collection_name(chunks: list[dict]) -> str:
    fingerprint = json.dumps(
        {
            "embedding_model": EMBEDDING_MODEL_NAME,
            "chunks": chunks,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:20]
    return f"soiladvisor_{digest}"


def _build_semantic_index(
    chunks: list[dict],
    index_path: Path,
) -> str | None:
    if not chunks:
        return None

    collection_name = _collection_name(chunks)
    client = _chroma_client(str((index_path.parent / "chroma").resolve()))
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=DefaultEmbeddingFunction(),
        configuration={"hnsw": {"space": "cosine"}},
    )
    if collection.count() == len(chunks):
        return collection_name

    for start in range(0, len(chunks), CHROMA_BATCH_SIZE):
        batch = chunks[start : start + CHROMA_BATCH_SIZE]
        ids = [
            hashlib.sha256(
                (
                    f"{chunk['source']}\0{chunk.get('page')}\0"
                    f"{chunk.get('chunk', 1)}"
                ).encode("utf-8")
            ).hexdigest()
            for chunk in batch
        ]
        collection.upsert(
            ids=ids,
            documents=[chunk["text"] for chunk in batch],
            metadatas=[
                {
                    "source": chunk["source"],
                    "page": chunk["page"] if chunk["page"] is not None else -1,
                    "chunk": chunk.get("chunk", 1),
                }
                for chunk in batch
            ],
        )
    return collection_name


def _get_semantic_collection(
    collection_name: str,
    index_path: Path,
):
    client = _chroma_client(str((index_path.parent / "chroma").resolve()))
    try:
        return client.get_collection(
            name=collection_name,
            embedding_function=DefaultEmbeddingFunction(),
        )
    except chromadb.errors.NotFoundError:
        return None


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in _TOKEN_PATTERN.findall(text.casefold())
        if len(token) > 1 and token not in _STOP_WORDS
    ]


def _split_text(text: str) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    segments: list[str] = []
    for paragraph in paragraphs:
        start = 0
        while start < len(paragraph):
            end = min(start + CHUNK_SIZE, len(paragraph))
            if end < len(paragraph):
                boundary = paragraph.rfind(" ", start + CHUNK_SIZE // 2, end)
                if boundary > start:
                    end = boundary
            segments.append(paragraph[start:end].strip())
            if end == len(paragraph):
                break
            start = max(start + 1, end - CHUNK_OVERLAP)

    chunks: list[str] = []
    current = ""

    for segment in segments:
        candidate = f"{current}\n\n{segment}".strip() if current else segment
        if len(candidate) <= CHUNK_SIZE:
            current = candidate
            continue

        if current:
            chunks.append(current)
            overlap = current[-CHUNK_OVERLAP:].strip()
            next_with_overlap = f"{overlap}\n\n{segment}".strip()
            current = (
                next_with_overlap
                if len(next_with_overlap) <= CHUNK_SIZE
                else segment
            )
        else:
            current = segment

    if current:
        chunks.append(current)

    return chunks


def _extract_pages(path: Path) -> list[tuple[int | None, str]]:
    extension = path.suffix.casefold()

    if extension in {".md", ".txt"}:
        return [(None, path.read_text(encoding="utf-8-sig"))]

    if extension == ".pdf":
        reader = PdfReader(path)
        return [
            (page_number, page.extract_text() or "")
            for page_number, page in enumerate(reader.pages, start=1)
        ]

    if extension == ".docx":
        document = Document(path)
        parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text]
        parts.extend(
            "\t".join(cell.text for cell in row.cells)
            for table in document.tables
            for row in table.rows
        )
        return [(None, "\n\n".join(parts))]

    raise ValueError(f"Unsupported document type: {path.suffix}")


def build_index(
    documents_dir: Path = DOCUMENTS_DIR,
    index_path: Path = INDEX_PATH,
) -> dict[str, int]:
    documents_dir = documents_dir.resolve()
    files = sorted(
        (
            path
            for path in documents_dir.rglob("*")
            if not path.is_symlink()
            and path.is_file()
            and path.suffix.casefold() in SUPPORTED_EXTENSIONS
        ),
        key=lambda path: path.as_posix().casefold(),
    ) if documents_dir.exists() else []

    chunks: list[dict[str, str | int | None]] = []
    for path in files:
        source = path.relative_to(documents_dir).as_posix()
        for page, text in _extract_pages(path):
            for chunk_number, chunk_text in enumerate(_split_text(text), start=1):
                if _tokens(chunk_text):
                    chunks.append(
                        {
                            "source": source,
                            "page": page,
                            "chunk": chunk_number,
                            "text": chunk_text,
                        }
                    )

    index_path.parent.mkdir(parents=True, exist_ok=True)
    semantic_collection = _build_semantic_index(chunks, index_path)
    temporary_path = index_path.with_suffix(index_path.suffix + ".tmp")
    try:
        temporary_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "chunks": chunks,
                    "semantic_collection": semantic_collection,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary_path.replace(index_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return {"documents": len(files), "chunks": len(chunks)}


def _load_index_data(index_path: Path = INDEX_PATH) -> dict:
    if not index_path.exists():
        return {"version": 1, "chunks": []}

    data = json.loads(index_path.read_text(encoding="utf-8"))
    if data.get("version") != 1 or not isinstance(data.get("chunks"), list):
        raise ValueError(f"Unsupported or malformed RAG index: {index_path}")

    chunks = data["chunks"]
    collection_name = data.get("semantic_collection")
    if collection_name is not None and not isinstance(collection_name, str):
        raise ValueError(f"Malformed semantic collection name in RAG index: {index_path}")
    if any(
        not isinstance(chunk, dict)
        or not isinstance(chunk.get("source"), str)
        or not isinstance(chunk.get("text"), str)
        or (chunk.get("page") is not None and not isinstance(chunk["page"], int))
        for chunk in chunks
    ):
        raise ValueError(f"Malformed passage in RAG index: {index_path}")
    return data


def load_chunks(index_path: Path = INDEX_PATH) -> list[dict]:
    return _load_index_data(index_path)["chunks"]


def index_stats(index_path: Path = INDEX_PATH) -> dict[str, int | bool]:
    index = _load_index_data(index_path)
    chunks = index["chunks"]
    documents = {chunk["source"] for chunk in chunks}
    collection_name = index.get("semantic_collection")
    collection = (
        _get_semantic_collection(collection_name, index_path)
        if collection_name
        else None
    )
    return {
        "documents": len(documents),
        "chunks": len(chunks),
        "semantic_indexed": bool(collection and collection.count()),
    }


def _retrieve_bm25(
    query: str,
    chunks: list[dict],
    top_k: int,
    semantic_available: bool = False,
    semantic_matches_found: bool = False,
) -> list[Passage]:
    query_terms = set(_tokens(query))
    if not query_terms:
        return []

    tokenized_chunks = [_tokens(chunk["text"]) for chunk in chunks]
    if not chunks:
        return []

    document_frequency: dict[str, int] = {}
    for terms in tokenized_chunks:
        for term in set(terms):
            document_frequency[term] = document_frequency.get(term, 0) + 1

    if (
        semantic_available
        and not semantic_matches_found
        and query_terms - document_frequency.keys()
    ):
        return []

    average_length = sum(map(len, tokenized_chunks)) / len(tokenized_chunks) or 1
    minimum_overlap = 1 if len(query_terms) <= 2 else 2
    rare_term_limit = max(1, int(len(chunks) * 0.01))
    rare_query_terms = {
        term
        for term in query_terms
        if 0 < document_frequency.get(term, 0) <= rare_term_limit
    }
    scored: list[Passage] = []
    for chunk, terms in zip(chunks, tokenized_chunks):
        term_frequency: dict[str, int] = {}
        for term in terms:
            term_frequency[term] = term_frequency.get(term, 0) + 1

        score = 0.0
        matched_terms = 0
        for term in query_terms:
            frequency = term_frequency.get(term, 0)
            if not frequency:
                continue
            matched_terms += 1
            inverse_frequency = math.log(
                1
                + (
                    len(chunks) - document_frequency[term] + 0.5
                )
                / (document_frequency[term] + 0.5)
            )
            length_normalization = frequency + 1.2 * (
                1 - 0.75 + 0.75 * len(terms) / average_length
            )
            score += inverse_frequency * (frequency * 2.2) / length_normalization

        if (
            score >= MINIMUM_SCORE
            and matched_terms >= minimum_overlap
            and (
                not rare_query_terms
                or rare_query_terms.intersection(term_frequency)
            )
        ):
            scored.append(
                Passage(
                    source=chunk["source"],
                    page=chunk.get("page"),
                    chunk=chunk.get("chunk", 1),
                    text=chunk["text"],
                    score=score,
                )
            )

    scored.sort(key=lambda passage: (-passage.score, passage.source, passage.chunk))
    return scored[:top_k]


def _retrieve_semantic(
    query: str,
    collection_name: str | None,
    index_path: Path,
    top_k: int,
) -> list[Passage]:
    if not collection_name or not query.strip() or top_k <= 0:
        return []

    collection = _get_semantic_collection(collection_name, index_path)
    if collection is None:
        logger.warning(
            "ChromaDB collection %s is unavailable; using BM25 results only. "
            "Rebuild the knowledge index to restore hybrid retrieval.",
            collection_name,
        )
        return []
    collection_size = collection.count()
    if collection_size == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection_size),
        include=["documents", "metadatas", "distances"],
    )
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    passages: list[Passage] = []
    for rank, (text, metadata, distance) in enumerate(
        zip(documents, metadatas, distances),
        start=1,
    ):
        if text is None or metadata is None or distance is None:
            continue
        if distance > SEMANTIC_MAX_COSINE_DISTANCE:
            continue
        passages.append(
            Passage(
                source=str(metadata["source"]),
                page=metadata.get("page") if metadata.get("page", -1) >= 0 else None,
                chunk=int(metadata.get("chunk", 1)),
                text=text,
                score=1 / (RECIPROCAL_RANK_CONSTANT + rank),
            )
        )
    return passages


def retrieve(
    query: str,
    index_path: Path = INDEX_PATH,
    top_k: int = DEFAULT_TOP_K,
) -> list[Passage]:
    if top_k <= 0:
        return []

    index = _load_index_data(index_path)
    candidate_count = max(top_k, top_k * RETRIEVAL_CANDIDATE_MULTIPLIER)
    semantic_passages = _retrieve_semantic(
        query,
        index.get("semantic_collection"),
        index_path,
        candidate_count,
    )
    bm25_passages = _retrieve_bm25(
        query,
        index["chunks"],
        candidate_count,
        semantic_available=bool(index.get("semantic_collection")),
        semantic_matches_found=bool(semantic_passages),
    )

    fused: dict[tuple[str, int | None, int], Passage] = {}
    fused_scores: dict[tuple[str, int | None, int], float] = {}
    for ranked_passages in (bm25_passages, semantic_passages):
        for rank, passage in enumerate(ranked_passages, start=1):
            key = (passage.source, passage.page, passage.chunk)
            fused.setdefault(key, passage)
            fused_scores[key] = fused_scores.get(key, 0.0) + (
                1 / (RECIPROCAL_RANK_CONSTANT + rank)
            )

    ranked = [
        Passage(
            source=passage.source,
            page=passage.page,
            chunk=passage.chunk,
            text=passage.text,
            score=fused_scores[key],
        )
        for key, passage in fused.items()
    ]
    ranked.sort(
        key=lambda passage: (
            -passage.score,
            passage.source,
            passage.chunk,
        )
    )
    return ranked[:top_k]


def citations_for(passages: list[Passage]) -> list[dict[str, str | int | None]]:
    citations: list[dict[str, str | int | None]] = []
    seen: set[tuple[str, int | None]] = set()
    for passage in passages:
        key = (passage.source, passage.page)
        if key not in seen:
            seen.add(key)
            citations.append(passage.citation())
    return citations


if __name__ == "__main__":
    stats = build_index()
    print(
        f"Indexed {stats['documents']} supplied documents into "
        f"{stats['chunks']} hybrid BM25/ChromaDB passages at {INDEX_PATH}"
    )
