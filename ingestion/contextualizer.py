from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from langsmith import traceable

from llm.models import get_cached_llm
from llm.prompts import CONTEXTUALIZE_PROMPT
from utils.logger import get_logger

logger = get_logger(__name__)

# Cost note: one Gemini Flash call per chunk. A 150-page book yields
# ~300 chunks → ~300 calls. Acceptable as a one-time ingestion cost;
# never run this on a query path.

_MAX_WORKERS = 8


def _contextualize_one(chunk: Document) -> tuple[Document, bool]:
    """Return (document, contextualized?).

    The bool is True only when a non-empty header was prepended. On any
    failure the original chunk is returned unchanged with False, so the
    caller can count fallbacks instead of inferring success from length.
    """
    try:
        messages = CONTEXTUALIZE_PROMPT.format_messages(
            source=chunk.metadata.get("source", "unknown"),
            section=chunk.metadata.get("section") or "n/a",
            chunk=chunk.page_content,
        )
        # thinking_budget=0: without it, Gemini 2.5 Flash spends ~140 of the
        # 160-token budget on hidden thinking and emits 5-word truncated
        # headers ("This table on page 1 of" with no rest of the sentence).
        header = get_cached_llm(
            max_tokens=160, thinking_budget=0
        ).invoke(messages).content.strip()
        if not header:
            logger.warning("Empty header returned; keeping original chunk")
            return chunk, False
        return Document(
            page_content=f"{header}\n\n{chunk.page_content}",
            metadata=chunk.metadata,
        ), True
    except Exception as e:
        logger.warning(f"Contextualization failed ({e!r}); keeping original chunk")
        return chunk, False


@traceable(name="contextualize_chunks")
def contextualize_chunks(chunks: list[Document]) -> list[Document]:
    """Fan out across a thread pool; preserve input order."""
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        results = list(pool.map(_contextualize_one, chunks))
    out = [doc for doc, _ in results]
    contextualized = sum(ok for _, ok in results)
    fallback = len(out) - contextualized
    logger.info(
        f"Contextualized {contextualized}/{len(out)} chunk(s); "
        f"{fallback} kept unchanged"
    )
    return out