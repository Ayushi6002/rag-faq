"""Run all 26 eval questions through the real gateway and save eval/results.json."""

import csv
import json
from collections import Counter
from pathlib import Path

from rag_faqs.eval_retrieval import load_chunks
from rag_faqs.llm import OllamaProvider, Settings
from rag_faqs.qa import answer_question
from rag_faqs.retrieval.index import Retriever


def main() -> None:
    s = Settings()
    llm = OllamaProvider(s.ollama_base_url, s.ollama_api_key)
    ret = Retriever(load_chunks(), qdrant_path=None)

    with Path("eval/eval_questions.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results: list[dict[str, object]] = []
    by_type: Counter[str] = Counter()

    for idx, row in enumerate(rows, 1):
        q = row["question"]
        q_type = row["type"].strip()
        expected = row["expected_answer"]

        calls = 0
        orig_gen = llm.generate

        def counted_gen(messages: list[dict[str, str]], _orig=orig_gen) -> str:  # type: ignore[no-untyped-def]
            nonlocal calls
            calls += 1
            return str(_orig(messages))

        llm.generate = counted_gen  # type: ignore[method-assign]
        resp = answer_question(q, ret, llm, mode="hybrid_rerank", top_k=5)
        llm.generate = orig_gen  # type: ignore[method-assign]

        by_type[q_type] += 1
        rec = {
            "index": idx,
            "type": q_type,
            "question": q,
            "expected_answer": expected,
            "source": row["source"],
            "status": resp.status,
            "answer": resp.answer,
            "citations": [c.model_dump() for c in resp.citations],
            "llm_calls": calls,
        }
        results.append(rec)
        cids = [c.chunk_id for c in resp.citations]
        print(f"{idx:2d}. [{q_type}] {q}")
        print(f"    Expected: {expected}")
        print(f"    Actual:   [{resp.status}] (calls={calls}) {resp.answer}")
        print(f"    Citations: {cids}")

    Path("eval/results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved {len(results)} results to eval/results.json. Counts by type: {dict(by_type)}")


if __name__ == "__main__":
    main()
