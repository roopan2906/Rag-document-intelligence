"""
Document ingestion: load -> clean -> chunk -> embed -> persist.

Supported formats: ``.pdf`` (PyMuPDF), ``.docx`` (python-docx), ``.txt``,
``.md`` / ``.markdown``.

Design notes
------------
* **Page-aware chunking.** Every chunk belongs to exactly one page (PDF) or one
  document (TXT/MD/DOCX without pagination), so citations can be precise
  (``[handbook.pdf, page 4]``) without guessing where a chunk came from.
* **Header/footer scrubbing.** Lines that repeat on >= 60% of a PDF's pages
  (running titles, footers, confidentiality stamps) and standalone page numbers
  are removed before chunking; they otherwise waste context and pollute
  embeddings.
* **Tunable chunking.** ``RecursiveCharacterTextSplitter`` with
  ``chunk_size=1000`` / ``chunk_overlap=200`` by default (see
  ``reports/evaluation_report.md`` for the tuning experiment).

CLI
---
    python src/ingest.py --docs data/sample_docs --save data/vector_store
    python src/ingest.py --docs data/sample_docs --chunk-size 700 --rebuild
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Allow `python src/ingest.py ...` in addition to `python -m src.ingest ...`.
# When the file is executed as a script there is no package context, so we add
# the repository root to sys.path and restore the package name for the relative
# imports below.
if __package__ in (None, ""):
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
    __package__ = "src"

import argparse
import hashlib
import re
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import (
    HEADER_FOOTER_REPEAT_RATIO,
    MIN_PAGE_CHARS,
    SUPPORTED_EXTENSIONS,
    Settings,
    get_settings,
)
from .logging_utils import configure_logging, get_logger
from .vector_store import RagIndex

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Cleaning primitives
# ---------------------------------------------------------------------------
_CTRL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INLINE_WS = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_HYPHEN_BREAK = re.compile(r"(?<=\w)-\n(?=\w)")
_PAGE_NUMBER_LINE = re.compile(
    r"^\s*(?:page\s*)?[-–—]?\s*\d{1,4}\s*(?:of\s*\d{1,4})?\s*[-–—]?\s*$", re.IGNORECASE
)
_BULLET_NOISE = re.compile(r"^\s*[•●▪◦]\s*")


def _normalise_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": " - ",
        "\u2026": "...",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\u00ad": "",  # soft hyphen
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def clean_text(text: str) -> str:
    """Normalise whitespace/unicode and repair PDF line-break artefacts."""
    if not text:
        return ""
    text = _normalise_unicode(text)
    text = _CTRL_CHARS.sub(" ", text)
    text = _HYPHEN_BREAK.sub("", text)  # "exam-\nple" -> "example"
    text = _INLINE_WS.sub(" ", text)
    lines = []
    for raw_line in text.split("\n"):
        line = _BULLET_NOISE.sub("- ", raw_line).rstrip()
        if _PAGE_NUMBER_LINE.match(line):
            continue
        lines.append(line)
    text = "\n".join(lines)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def _strip_repeated_lines(pages: Sequence[str]) -> list[str]:
    """
    Remove running headers/footers: lines that appear (near-identically) on a
    large share of a document's pages.
    """
    if len(pages) < 3:
        return list(pages)

    def signature(line: str) -> str:
        line = _INLINE_WS.sub(" ", line).strip().lower()
        return re.sub(r"\d+", "#", line)

    counts: Counter[str] = Counter()
    for page in pages:
        candidates = [ln for ln in page.split("\n") if ln.strip()]
        edge_lines = candidates[:2] + candidates[-2:]
        for line in set(signature(ln) for ln in edge_lines):
            if len(line) > 3:
                counts[line] += 1

    threshold = max(3, int(len(pages) * HEADER_FOOTER_REPEAT_RATIO))
    repeated = {sig for sig, count in counts.items() if count >= threshold}
    if not repeated:
        return list(pages)

    cleaned: list[str] = []
    for page in pages:
        kept = [
            ln
            for ln in page.split("\n")
            if signature(ln) not in repeated
        ]
        cleaned.append("\n".join(kept))
    logger.debug("Removed %d repeated header/footer patterns", len(repeated))
    return cleaned


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
@dataclass
class LoadedPage:
    """A unit of extracted text plus its provenance."""

    text: str
    page: int | None = None


@dataclass
class LoadedDocument:
    path: Path
    source: str
    doc_id: str
    file_type: str
    pages: list[LoadedPage] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return sum(len(p.text) for p in self.pages)

    @property
    def page_count(self) -> int:
        return len(self.pages)


def _file_hash(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:12]


def _load_pdf(path: Path) -> list[LoadedPage]:
    import pymupdf  # PyMuPDF >= 1.24 exposes the `pymupdf` name

    pages: list[LoadedPage] = []
    with pymupdf.open(path) as doc:
        raw_pages: list[str] = []
        for page in doc:
            try:
                raw_pages.append(page.get_text("text", sort=True) or "")
            except TypeError:  # very old PyMuPDF signature
                raw_pages.append(page.get_text("text") or "")
    raw_pages = _strip_repeated_lines(raw_pages)
    for number, text in enumerate(raw_pages, start=1):
        cleaned = clean_text(text)
        if len(cleaned) >= MIN_PAGE_CHARS:
            pages.append(LoadedPage(text=cleaned, page=number))
    return pages


def _load_docx(path: Path) -> list[LoadedPage]:
    import docx

    document = docx.Document(str(path))
    blocks: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "").lower()
        if style.startswith("heading") or style == "title":
            blocks.append(f"\n## {text}")
        else:
            blocks.append(text)
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))
    cleaned = clean_text("\n".join(blocks))
    return [LoadedPage(text=cleaned, page=None)] if cleaned else []


def _load_text(path: Path) -> list[LoadedPage]:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            raw = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - extremely rare
        raw = path.read_bytes().decode("utf-8", errors="replace")
    cleaned = clean_text(raw)
    return [LoadedPage(text=cleaned, page=None)] if cleaned else []


_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_text,
    ".md": _load_text,
    ".markdown": _load_text,
}


def load_document(path: Path) -> LoadedDocument:
    """Extract text from a single file, dispatching on extension."""
    suffix = path.suffix.lower()
    loader = _LOADERS.get(suffix)
    if loader is None:
        raise ValueError(
            f"unsupported file type '{suffix}' for {path.name}; "
            f"supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    pages = loader(path)
    if not pages:
        logger.warning("No extractable text found in %s (scanned/image-only PDF?)", path.name)
    return LoadedDocument(
        path=path,
        source=path.name,
        doc_id=f"{path.stem}-{_file_hash(path)}",
        file_type=suffix.lstrip("."),
        pages=pages,
    )


def discover_documents(docs_dir: Path | str) -> list[Path]:
    """Return every supported file under ``docs_dir`` (recursive, sorted)."""
    root = Path(docs_dir)
    if root.is_file():
        return [root]
    if not root.exists():
        raise FileNotFoundError(f"document directory not found: {root}")
    found = [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS and not path.name.startswith(".")
    ]
    return found


def load_documents(paths: Iterable[Path]) -> list[LoadedDocument]:
    documents: list[LoadedDocument] = []
    for path in paths:
        try:
            document = load_document(Path(path))
        except Exception as exc:  # noqa: BLE001 - one bad file must not kill ingestion
            logger.error("Failed to load %s: %s", path, exc)
            continue
        if document.pages:
            documents.append(document)
            logger.info(
                "Loaded %-42s %3d pages, %6d chars",
                document.source,
                document.page_count,
                document.char_count,
            )
        else:
            logger.warning("Skipped %s (no text)", path)
    return documents


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def make_splitter(chunk_size: int, chunk_overlap: int):
    """RecursiveCharacterTextSplitter tuned for prose + markdown + tables."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator=True,
        strip_whitespace=True,
    )


def chunk_documents(
    documents: Sequence[LoadedDocument],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict[str, Any]]:
    """Split documents into overlapping chunks with full provenance metadata."""
    splitter = make_splitter(chunk_size, chunk_overlap)
    chunks: list[dict[str, Any]] = []
    for document in documents:
        index = 0
        for page in document.pages:
            if not page.text.strip():
                continue
            pieces = splitter.split_text(page.text)
            for piece in pieces:
                piece = piece.strip()
                if len(piece) < 20:  # drop separator-only fragments
                    continue
                chunk_id = f"{document.doc_id}-{page.page or 0}-{index:04d}"
                chunks.append(
                    {
                        "text": piece,
                        "metadata": {
                            "chunk_id": chunk_id,
                            "doc_id": document.doc_id,
                            "source": document.source,
                            "file_type": document.file_type,
                            "page": page.page,
                            "chunk_index": index,
                            "char_count": len(piece),
                        },
                    }
                )
                index += 1
    return chunks


def document_registry(documents: Sequence[LoadedDocument], chunks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-document summary persisted in ``meta.json`` and served by /documents."""
    per_source = Counter(chunk["metadata"]["source"] for chunk in chunks)
    registry = []
    for document in documents:
        registry.append(
            {
                "source": document.source,
                "doc_id": document.doc_id,
                "file_type": document.file_type,
                "pages": document.page_count,
                "chars": document.char_count,
                "chunks": per_source.get(document.source, 0),
                "path": str(document.path),
            }
        )
    return registry


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
@dataclass
class IngestStats:
    documents: int
    pages: int
    chunks: int
    chars: int
    embed_seconds: float
    total_seconds: float
    embedder: str
    backend: str
    chunk_size: int
    chunk_overlap: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "documents": self.documents,
            "pages": self.pages,
            "chunks": self.chunks,
            "chars": self.chars,
            "embed_seconds": round(self.embed_seconds, 3),
            "total_seconds": round(self.total_seconds, 3),
            "embedder": self.embedder,
            "vector_backend": self.backend,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }


def ingest(
    docs_dir: Path | str | None = None,
    save_dir: Path | str | None = None,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    settings: Settings | None = None,
    rebuild: bool = True,
) -> tuple[RagIndex, IngestStats]:
    """
    Full ingestion run: load -> chunk -> embed -> persist.

    Returns the ready-to-query ``RagIndex`` and the run statistics.
    """
    settings = settings or get_settings()
    docs_dir = Path(docs_dir or settings.sample_docs_dir)
    save_dir = Path(save_dir or settings.vector_store_dir)
    chunk_size = int(chunk_size or settings.chunk_size)
    chunk_overlap = int(chunk_overlap if chunk_overlap is not None else settings.chunk_overlap)
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    started = time.perf_counter()

    paths = discover_documents(docs_dir)
    if not paths:
        raise RuntimeError(
            f"no supported documents found in {docs_dir} "
            f"(supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))})"
        )
    logger.info("Discovered %d document(s) in %s", len(paths), docs_dir)

    documents = load_documents(paths)
    if not documents:
        raise RuntimeError("all documents failed to produce text")

    chunks = chunk_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise RuntimeError("chunking produced no chunks")
    registry = document_registry(documents, chunks)
    logger.info("Created %d chunks (size=%d, overlap=%d)", len(chunks), chunk_size, chunk_overlap)

    from .embeddings import get_embedder

    embedder = get_embedder(settings)
    if not embedder.is_fitted:
        fit_started = time.perf_counter()
        embedder.fit([c["text"] for c in chunks])
        logger.info("Fitted embedder in %.2fs", time.perf_counter() - fit_started)

    index = RagIndex(settings=settings, directory=save_dir)
    embed_started = time.perf_counter()
    index.build(
        chunks,
        embedder=embedder,
        documents=registry,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    embed_seconds = time.perf_counter() - embed_started

    stats = IngestStats(
        documents=len(documents),
        pages=sum(d.page_count for d in documents),
        chunks=len(chunks),
        chars=sum(d.char_count for d in documents),
        embed_seconds=embed_seconds,
        total_seconds=time.perf_counter() - started,
        embedder=embedder.backend,
        backend=index.backend_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return index, stats


def build_from_settings(settings: Settings | None = None, *, rebuild: bool = True) -> RagIndex:
    """Convenience wrapper used by the API/tests: ingest the sample docs folder."""
    index, _ = ingest(settings=settings, rebuild=rebuild)
    return index


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_stats(stats: IngestStats) -> None:
    print("\n" + "=" * 62)
    print("  INGESTION COMPLETE")
    print("=" * 62)
    print(f"  documents loaded : {stats.documents}")
    print(f"  pages extracted  : {stats.pages}")
    print(f"  characters       : {stats.chars:,}")
    print(f"  chunks created   : {stats.chunks}")
    print(f"  chunk size/ovl   : {stats.chunk_size}/{stats.chunk_overlap}")
    print(f"  embedding time   : {stats.embed_seconds:.2f}s")
    print(f"  total time       : {stats.total_seconds:.2f}s")
    print(f"  embedder         : {stats.embedder}")
    print(f"  vector backend   : {stats.backend}")
    print("=" * 62 + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingest documents into the RAG vector store.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--docs", default="data/sample_docs", help="documents folder (or single file)")
    parser.add_argument("--save", default="data/vector_store", help="vector store output folder")
    parser.add_argument("--chunk-size", type=int, default=None, help="characters per chunk")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="chunk overlap in characters")
    parser.add_argument("--rebuild", action="store_true", help="force a full rebuild (default behaviour)")
    parser.add_argument("--embedding-backend", default=None, choices=["auto", "sentence-transformers", "offline"])
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    configure_logging(args.log_level)
    settings = get_settings()
    if args.embedding_backend:
        settings = settings.model_copy(update={"embedding_backend": args.embedding_backend})

    try:
        index, stats = ingest(
            args.docs,
            args.save,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            settings=settings,
            rebuild=True,
        )
    except Exception as exc:  # noqa: BLE001 - CLI should print a clean error
        logger.error("Ingestion failed: %s", exc)
        return 1

    _print_stats(stats)
    print(f"  index saved to   : {index.directory}")
    print(f"  vectors stored   : {index.count}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
