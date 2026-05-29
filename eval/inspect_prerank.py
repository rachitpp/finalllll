"""
Pre-rerank candidate inspector.

Runs the production retrieval pipeline UP TO (not including) the cross-encoder
filter, then scores every candidate with the cross-encoder and prints the top-N
by score along with whether each would have passed `rerank_score_threshold`.

Use to diagnose whether the right chunks are surfacing as candidates but being
filtered out by the reranker (threshold problem) versus never being retrieved
(retrieval/vocab problem).

Usage:
    python eval/inspect_prerank.py "Am i entitled for cab in chennai"
    python eval/inspect_prerank.py "Am i entitled for cab in chennai" --top 20
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from config.settings import settings
from pipelines.rag_pipeline import RAGPipeline
from retrieval.normalizer import normalize_query
from retrieval.rewrite import rewrite_query
from retrieval.reranker import sigmoid


def inspect(query: str, top: int = 10) -> None:
    print(f"Loading pipeline... (threshold={settings.rerank_score_threshold})")
    pipeline = RAGPipeline()

    # Mirror the production pre-retrieval flow used in stream_answer and run_eval.
    normalized = normalize_query(query)
    rewritten = rewrite_query(normalized, [])

    print()
    print(f"Original  : {query}")
    print(f"Normalized: {normalized}")
    print(f"Rewritten : {rewritten}")
    print()

    # Replicate pipeline.retrieve() up to but not including rerank_and_filter.
    sources = pipeline.router.route(rewritten)
    print(f"Router routed to: {sources}")

    from retrieval.decomposer import decompose_query
    from retrieval.retrievers import dedupe_docs

    sub_queries = (
        decompose_query(rewritten) if settings.decomposer_enabled else [rewritten]
    )
    print(f"Sub-queries: {sub_queries}")

    candidates = pipeline._hybrid_pass(sub_queries, sources)
    if pipeline._should_do_global_pass(sources):
        candidates += pipeline._hybrid_pass(sub_queries, None)
    candidates = dedupe_docs(candidates)

    if settings.multi_query_enabled:
        candidates += pipeline._multi_query_bm25(rewritten, sources)
        candidates = dedupe_docs(candidates)

    print(f"\nTotal pre-rerank candidates: {len(candidates)}")

    # Score every candidate with the cross-encoder.
    pairs = [(rewritten, doc.page_content) for doc in candidates]
    raw_scores = pipeline.cross_encoder.score(pairs)
    scored = [
        (doc, float(raw), sigmoid(float(raw)))
        for doc, raw in zip(candidates, raw_scores)
    ]
    scored.sort(key=lambda t: t[2], reverse=True)

    threshold = settings.rerank_score_threshold
    print(f"\nTop {top} by cross-encoder score (threshold={threshold}):")
    print(f"{'rank':>4} {'score':>7} {'pass':>5} {'tbl':>4} {'source':<24} {'page':>4}  content")
    print("-" * 130)
    for i, (doc, raw, conf) in enumerate(scored[:top], 1):
        passed = "YES" if conf >= threshold else "no"
        is_table = "T" if doc.metadata.get("is_table") else " "
        src = (doc.metadata.get("source") or "?")[:24]
        page = doc.metadata.get("page", "?")
        content = doc.page_content.replace("\n", " ")[:90]
        print(f"{i:>4} {conf:>7.4f} {passed:>5} {is_table:>4} {src:<24} {page!s:>4}  {content}")

    # Always check: do specific expected chunks surface (by substring)?
    expected_substrings = [
        ("Cat A list",     "Delhi, Mumbai, Calcutta, Chennai"),
        ("1.1b row",       "Lowest category of App-based Cabs"),
        ("local conv. row","Band 7/8 - lowest category of App-based"),
    ]
    print(f"\nExpected-chunk presence in pre-rerank pool:")
    for label, sub in expected_substrings:
        hits = [
            (i, conf) for i, (doc, _, conf) in enumerate(scored, 1)
            if sub.lower() in doc.page_content.lower()
        ]
        if hits:
            for rank, conf in hits[:3]:
                passed = "PASS" if conf >= threshold else "FILTERED"
                print(f"  [{label:<16}] rank={rank:<4} score={conf:.4f}  {passed}")
        else:
            print(f"  [{label:<16}] NOT IN POOL")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="The user query to inspect")
    parser.add_argument("--top", type=int, default=10, help="Top-N to print")
    args = parser.parse_args()
    inspect(args.query, args.top)


if __name__ == "__main__":
    main()
