from typing import Iterator, List
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langsmith import traceable

from ingestion.vector_store import load_vector_store, load_summary_store
from retrieval.retrievers import (
    build_bm25_retrievers,
    build_vector_retriever,
    hybrid_retrieve,
    dedupe_docs,
)
from retrieval.router import DocumentRouter
from retrieval.reranker import build_cross_encoder, rerank_and_filter
from retrieval.formatter import format_docs
from retrieval.hyde import generate_hyde
from retrieval.multi_query import generate_query_variants
from retrieval.decomposer import decompose_query
from retrieval.rewrite import rewrite_query
from retrieval.normalizer import normalize_query
from conversation.memory import ConversationMemory
from llm.models import get_llm
from llm.prompts import ANSWER_PROMPT
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

NO_CONTEXT_FALLBACK = (
    "I could not find anything in the documents that confidently answers "
    "this question. Try rephrasing or asking something more specific."
)


class RAGPipeline:
    """
    End-to-end retrieval pipeline. One class, built once, reused.
    Holds the heavy objects (vector store, BM25 indices, router,
    cross-encoder, LLM, memory). Everything else is a plain function.
    """

    def __init__(self) -> None:
        store = load_vector_store()
        self._store = store
        self.bm25_by_source = build_bm25_retrievers(store)
        self.cross_encoder = build_cross_encoder()
        self.llm = get_llm(streaming=True)
        self.memory = ConversationMemory(max_turns=settings.history_window)
        self.router = DocumentRouter(load_summary_store())
        self._last_kept: list = []
        # Real source PDFs (the "all" key is the global BM25 index, not a doc).
        self._sources_all = sorted(self.bm25_by_source.keys() - {"all"})
        logger.info("RAG pipeline initialized.")

    def _pick_bm25(self, sources: list[str] | None) -> BM25Retriever:
        """Choose the BM25 index for a source scope.

        When routing picked exactly one document that has its own index, use
        it; otherwise fall back to the global "all" index. Single source of
        truth for this decision — both hybrid retrieval and the multi-query
        BM25 pass call it, so they can never drift apart on which index a
        scoped query should hit.
        """
        if sources and len(sources) == 1 and sources[0] in self.bm25_by_source:
            return self.bm25_by_source[sources[0]]
        return self.bm25_by_source["all"]

    def _retrieve_candidates(
        self,
        bm25_query: str,
        vector_query: str,
        sources: list[str] | None,
    ) -> List[Document]:
        """
        Hybrid retrieval (BM25 + vector MMR) for a given source scope.
        `sources=None` searches the whole corpus (global BM25 + unfiltered
        vector). No reranking here — the caller reranks the merged pool.
        """
        vector = build_vector_retriever(self._store, sources=sources)
        return hybrid_retrieve(
            bm25_query=bm25_query,
            vector_query=vector_query,
            bm25_retriever=self._pick_bm25(sources),
            vector_retriever=vector,
        )

    def _should_do_global_pass(self, routed_sources: list[str]) -> bool:
        """
        Decide whether to run an additional global (cross-corpus) retrieval pass.

        With routing_strict_filter=True (default for multi-doc policy corpora):
          - Only do the global pass when the router is uncertain, i.e. it selected
            ALL available sources. A confident routing decision scopes all retrieval
            to the selected document(s), preventing cross-domain contamination.

        With routing_strict_filter=False (original safety-net behaviour):
          - Always do the global pass when routing picked a subset, so a wrong
            routing decision can still surface the correct chunk.
        """
        if len(self._sources_all) <= 1:
            return False  # single-doc corpus: global == routed, skip
        if settings.routing_strict_filter:
            # Global pass only when router couldn't pick a subset (uncertain).
            return set(routed_sources) == set(self._sources_all)
        else:
            # Original: global pass whenever routing is selective.
            return set(routed_sources) != set(self._sources_all)

    def _hybrid_pass(
        self, sub_queries: List[str], sources: list[str] | None
    ) -> List[Document]:
        """One full hybrid sweep over the given sub-queries at a source scope.

        HYDE is generated only for the primary sub-query (i == 0) for cost
        control; the rest use the sub-query text directly as the vector query.
        Shared by the routed pass and the global pass so they can't diverge.
        """
        out: List[Document] = []
        for i, sq in enumerate(sub_queries):
            vec_query = generate_hyde(sq) if (settings.hyde_enabled and i == 0) else sq
            out += self._retrieve_candidates(sq, vec_query, sources)
        return out

    def _multi_query_bm25(
        self, rewritten: str, sources: list[str]
    ) -> List[Document]:
        """Extra BM25-only passes with abbreviation-expanded / formally-phrased
        variants. Patches keyword gaps; semantics are covered by HYDE.

        Uses `_pick_bm25` under strict routing so a single-document route keeps
        multi-query scoped to that document and can't smuggle in chunks from
        other-domain documents; otherwise falls back to the global index.
        """
        mq_bm25 = (
            self._pick_bm25(sources)
            if settings.routing_strict_filter
            else self.bm25_by_source["all"]
        )
        out: List[Document] = []
        for variant in generate_query_variants(rewritten)[1:]:  # skip original
            out += mq_bm25.invoke(variant)
        return out

    @traceable(name="rag_pipeline.retrieve")
    def retrieve(self, rewritten: str) -> List[Document]:
        """Full retrieval for an already-rewritten, standalone query.

        decompose → per-sub-query HYDE + hybrid retrieve → optional global pass
        → multi-query BM25 → cross-encoder rerank + confidence filter.

        Returns the kept (reranked, filtered) chunks. This is the single source
        of truth for retrieval: both `stream_answer` and the eval harness call
        it, so an eval can never pass while production silently diverges.
        Routing is done by the caller and passed implicitly via `self.router`
        here so the trace records the routed scope.
        """
        sources = self.router.route(rewritten)

        sub_queries: List[str] = (
            decompose_query(rewritten) if settings.decomposer_enabled else [rewritten]
        )

        candidates = self._hybrid_pass(sub_queries, sources)

        # Optional global pass — retrieves across the full corpus.
        # Controlled by routing_strict_filter (see _should_do_global_pass).
        if self._should_do_global_pass(sources):
            candidates += self._hybrid_pass(sub_queries, None)

        candidates = dedupe_docs(candidates)

        if settings.multi_query_enabled:
            candidates += self._multi_query_bm25(rewritten, sources)
            candidates = dedupe_docs(candidates)
            logger.info("After multi-query BM25: %d candidates", len(candidates))

        # Rerank + confidence filter across the merged pool. Always scored
        # against the full (rewritten) question so the model weighs each chunk
        # against the complete information need.
        kept = rerank_and_filter(rewritten, candidates, self.cross_encoder)
        self._last_kept = kept
        return kept

    @traceable(
        name="rag_pipeline.answer",
        metadata={
            "retriever": "router+decompose+hyde+bm25+vector-mmr",
            "llm": "gemini-2.5-flash",
            "rerank": "ms-marco-MiniLM-L-6-v2",
        },
    )
    def stream_answer(self, query: str) -> Iterator[str]:
        """
        Run the full flow and yield the answer token-by-token.
        Updates memory after streaming completes.

        Flow:
            rewrite → retrieve() → rerank+filter → LLM
        """
        # 1. Normalize informal vocabulary (city nicknames, casual terms)
        #    BEFORE memory-rewrite so the rewrite operates on canonical names.
        normalized = normalize_query(query)
        # 2. Resolve follow-up pronouns into a standalone question.
        rewritten = rewrite_query(normalized, self.memory.turns())

        # 2. Retrieve (route → decompose → hyde → hybrid → multi-query → rerank).
        kept = self.retrieve(rewritten)

        # 3. Fallback when everything is filtered out.
        if not kept:
            logger.info("No chunks passed the confidence threshold.")
            yield NO_CONTEXT_FALLBACK
            self.memory.add(rewritten, NO_CONTEXT_FALLBACK)
            return

        # 4. Stream the answer from Gemini.
        context = format_docs(kept)
        messages = ANSWER_PROMPT.format_messages(
            context=context, question=rewritten
        )

        collected: list[str] = []
        for chunk in self.llm.stream(messages):
            # Gemini 2.5 Flash (thinking enabled) delivers chunk.content as
            # either a plain string or a list of content-part dicts.
            # Normalize to str so we never yield a list object.
            raw = getattr(chunk, "content", None)
            if isinstance(raw, str):
                piece = raw
            elif isinstance(raw, list):
                piece = "".join(
                    p.get("text", "") for p in raw
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            else:
                piece = ""
            if piece:
                collected.append(piece)
                yield piece

        # 5. Save the standalone (rewritten) question so future follow-ups
        #     resolve pronouns against the unambiguous version.
        self.memory.add(rewritten, "".join(collected))

    def reset(self) -> None:
        """Clear conversation memory for a fresh session."""
        self.memory.clear()

    def last_sources(self) -> list[tuple[str, int | str, str | None]]:
        """
        Unique (source, page, section) tuples from the most recent
        answer, preserving rerank order. Returns [] if the last call
        hit the fallback path.
        """
        seen: set = set()
        out: list[tuple[str, int | str, str | None]] = []
        for d in self._last_kept:
            key = (
                d.metadata.get("source", "unknown"),
                d.metadata.get("page", "?"),
                d.metadata.get("section"),
            )
            if key in seen:
                continue
            seen.add(key)
            out.append(key)
        return out
