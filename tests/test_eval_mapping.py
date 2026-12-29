from pathlib import Path

from rag_faqs.eval_retrieval import QUESTION_EVIDENCE, _normalize_for_match, load_chunks


def test_all_evidence_strings_exist_in_chunks() -> None:
    chunks = load_chunks(Path("data/chunks/chunks.jsonl"))
    all_norm = [_normalize_for_match(c.text) for c in chunks]
    for q, facts in QUESTION_EVIDENCE.items():
        for opts in facts:
            for ev in opts:
                ev_norm = _normalize_for_match(ev)
                assert any(ev_norm in t for t in all_norm), (
                    f"Evidence {ev!r} for {q!r} not found in any chunk"
                )
