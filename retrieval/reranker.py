from typing import List
import math

from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document
from langsmith import traceable

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def build_cross_encoder() -> HuggingFaceCrossEncoder:
    """Create and return the local cross-encoder model."""
    return HuggingFaceCrossEncoder(model_name=settings.cross_encoder_model)


def sigmoid(score: float) -> float:
    """Convert a raw model logit into a confidence score between 0 and 1."""
    return 1.0 / (1.0 + math.exp(-score))


@traceable(name="rerank_and_filter")
def rerank_and_filter(
    query: str,
    docs: List[Document],
    cross_encoder: HuggingFaceCrossEncoder,
    top_n: int | None = None,
    threshold: float | None = None,
) -> List[Document]:
    """Rerank retrieved documents with a cross-encoder, then keep the strongest matches.

    Prose and tables are BOTH kept by rerank rank — no score threshold is applied.

    Why: MiniLM-MS-MARCO is web-search-trained and systematically underscores HR/
    policy passages. The pre-rerank inspector showed the correct chunk for informal
    queries (e.g. the Category 'A' classification list for "cab in chennai") lands
    in the candidate pool at rank ~8 but with cross-encoder score 0.0000 — strictly
    below any sensible threshold. The previous behaviour silently dropped these
    chunks even though BM25/vector retrieval had correctly surfaced them. Trusting
    the rerank ORDER (which is still informative within the top_n) while skipping
    the absolute-score filter is the only way these chunks reach the LLM.

    Tables are kept separately: there's no per-table score signal to trust at all
    (markdown grids score near-zero regardless of relevance), so they ride along
    with their document's best prose score and the top ``rerank_max_tables`` are
    kept. This carries rate/category tables into multi-hop answers.

    The ``threshold`` parameter is retained for API compatibility but is no longer
    consulted; ``settings.rerank_score_threshold`` is effectively dead.
    """
    if not docs:
        return []

    top_n = top_n if top_n is not None else settings.rerank_top_n
    max_tables = settings.rerank_max_tables

    pairs = [(query, doc.page_content) for doc in docs]
    raw_scores = cross_encoder.score(pairs)

    scored_docs = [(doc, sigmoid(float(score))) for doc, score in zip(docs, raw_scores)]
    scored_docs.sort(key=lambda item: item[1], reverse=True)

    prose = [(d, c) for d, c in scored_docs if not d.metadata.get("is_table")]
    tables = [(d, c) for d, c in scored_docs if d.metadata.get("is_table")]

    filtered_docs = []
    for doc, confidence in prose[:top_n]:
        doc.metadata["rerank_score"] = round(confidence, 4)
        filtered_docs.append(doc)

    # Best prose score per source = how relevant that document is to this query.
    # Tables inherit it so they sort with their document, not by their own (noisy)
    # cross-encoder score. Sources with no surviving prose fall back to 0.0.
    source_relevance: dict[str, float] = {}
    for doc, confidence in prose:
        src = doc.metadata.get("source")
        if confidence > source_relevance.get(src, 0.0):
            source_relevance[src] = confidence

    tables.sort(
        key=lambda item: (
            source_relevance.get(item[0].metadata.get("source"), 0.0),
            item[1],
        ),
        reverse=True,
    )

    n_tables_kept = 0
    for doc, confidence in tables[:max_tables]:
        doc.metadata["rerank_score"] = round(confidence, 4)
        filtered_docs.append(doc)
        n_tables_kept += 1

    logger.debug(
        "Rerank kept %d documents (prose=%d, tables=%d/%d, max_tables=%s)",
        len(filtered_docs),
        len(filtered_docs) - n_tables_kept,
        n_tables_kept,
        len(tables),
        max_tables,
    )
    return filtered_docs