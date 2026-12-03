"""Retrieval-only evaluation (no LLM calls).

Measures whether the right knowledge-base chunks are retrieved, separately
from answer quality. Compares vector-only and hybrid (vector + BM25) retrieval.

Usage:
    python evaluation/retrieval_eval.py            # top_k=3
    python evaluation/retrieval_eval.py --top-k 5
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.hybrid_retriever import create_hybrid_retriever  # noqa: E402
from app.rag.loader import load_markdown_documents  # noqa: E402
from app.rag.retriever import create_retriever  # noqa: E402
from app.rag.splitter import split_documents  # noqa: E402
from app.rag.vector_store import create_vector_store  # noqa: E402

DATASET_PATH = ROOT / "evaluation/datasets/customer_questions.json"
RESULTS_DIR = ROOT / "evaluation/results"


def normalize(text: str) -> str:
    # Treat en/em dashes as hyphens so "3–5 days" matches "3-5 days".
    text = re.sub(r"[–—]", "-", str(text).casefold())
    return re.sub(r"\s+", " ", text).strip()


def evaluate_question(item: dict, documents: list) -> dict:
    sources = [doc.metadata.get("filename", "") for doc in documents]
    expected = item["expected_source"]
    rank = next((i for i, s in enumerate(sources, start=1) if s == expected), None)

    retrieved_text = normalize(" ".join(doc.page_content for doc in documents))
    facts = item.get("expected_facts", [])
    # An expected fact may list alternatives as "a|b"; any one of them counts.
    found = [f for f in facts if any(normalize(alt) in retrieved_text for alt in f.split("|"))]

    return {
        "id": item["id"],
        "language": item["language"],
        "question": item["question"],
        "expected_source": expected,
        "retrieved": [
            f"{doc.metadata.get('filename')} | {doc.metadata.get('section')}"
            for doc in documents
        ],
        "hit": rank is not None,
        "reciprocal_rank": 1 / rank if rank else 0.0,
        "facts_found": len(found),
        "facts_total": len(facts),
        "missing_facts": [f for f in facts if f not in found],
    }


def summarize(rows: list[dict]) -> dict:
    by_lang = defaultdict(list)
    for row in rows:
        by_lang[row["language"]].append(row)
    by_lang["all"] = rows

    summary = {}
    for lang, group in by_lang.items():
        facts_total = sum(r["facts_total"] for r in group)
        summary[lang] = {
            "questions": len(group),
            "hit_rate": round(sum(r["hit"] for r in group) / len(group), 3),
            "mrr": round(sum(r["reciprocal_rank"] for r in group) / len(group), 3),
            "fact_coverage": round(
                sum(r["facts_found"] for r in group) / facts_total, 3
            ) if facts_total else None,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    questions = [q for q in dataset if q.get("answerable") and q.get("expected_source")]

    chunks = split_documents(
        load_markdown_documents(ROOT / "knowledge_base"),
        chunk_size=1000,
        chunk_overlap=100,
    )
    vector_store = create_vector_store()
    indexed = vector_store._collection.count()
    if indexed != len(chunks):
        print(f"WARNING: index has {indexed} chunks but splitter produces {len(chunks)}. Reindex first.")

    retrievers = {
        "vector": create_retriever(vector_store, top_k=args.top_k),
        "hybrid": create_hybrid_retriever(vector_store, chunks, top_k=args.top_k),
    }

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "top_k": args.top_k,
        "indexed_chunks": indexed,
        "results": {},
    }

    for name, retriever in retrievers.items():
        rows = [evaluate_question(q, retriever.invoke(q["question"])) for q in questions]
        summary = summarize(rows)
        report["results"][name] = {"summary": summary, "questions": rows}

        print(f"\n=== {name.upper()} retrieval (top_k={args.top_k}) ===")
        for lang in ("en", "sw", "all"):
            if lang in summary:
                s = summary[lang]
                print(f"  {lang:>3}: n={s['questions']:>2}  hit@k={s['hit_rate']:.3f}  "
                      f"MRR={s['mrr']:.3f}  fact_coverage={s['fact_coverage']}")
        for row in rows:
            if not row["hit"] or row["missing_facts"]:
                print(f"  ✗ {row['id']} {row['question']}")
                print(f"      expected {row['expected_source']}; got {row['retrieved']}")
                if row["missing_facts"]:
                    print(f"      missing facts: {row['missing_facts']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RESULTS_DIR / f"retrieval_{stamp}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
