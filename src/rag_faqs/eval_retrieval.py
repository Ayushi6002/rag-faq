"""Evaluate naive baseline and all 4 structured retrieval modes by fact evidence."""

import csv
import json
from pathlib import Path

from rag_faqs.models import Chunk
from rag_faqs.retrieval.baseline import NaiveRetriever, build_naive_chunks
from rag_faqs.retrieval.index import (
    RetrievalMode,
    Retriever,
    detect_products_in_query,
)

# Each question maps to a list of required facts.
# Each fact is a list of acceptable verbatim evidence strings (e.g. from either guide or FAQ).
QUESTION_EVIDENCE: dict[str, list[list[str]]] = {
    "How much storage does CloudVault Free include?": [["Free | 5 GB", "5 GB"]],
    "What does error HH-33 mean?": [["HH-33 | Device limit reached"]],
    "The lamp on my hub is flashing orange. What is wrong?": [["No internet"]],
    "What is the max file size on Business?": [["Business | 5 TB per user | 250 GB"]],
    "How many casual leave days do contract staff get?": [
        ["4 days per calendar year"]
    ],
    "Can a Plus user upload a 20 GB file in the browser?": [
        ["web uploader is limited to 10 GB"]
    ],
    "A Plus user deleted a file 45 days ago. Can it be restored?": [
        ["Plus 2 TB 50 GB 90 days 30 days", "30 on Plus"]
    ],
    "How long did CloudVault 2.x keep Plus trash?": [["60 days"]],
    "What hash did PayFlow v1 webhooks use?": [["HMAC-SHA1"]],
    "What is the retention period for history on HomeHub without a subscription?": [
        ["7 days locally"]
    ],
    "What is the INR value of amount 125000 in PayFlow?": [
        ["49900 means INR 499.00"]
    ],
    "Is a receipt needed for a INR 500 meal?": [["above INR 300"]],
    "Compare default history retention in CloudVault Free and HomeHub without a subscription.": [
        ["Free 5 GB 2 GB 7 days", "7 days on Free"],
        ["7 days locally"],
    ],
    "How do I turn on SMS two-factor in CloudVault 3.2?": [
        ["SMS codes are not supported"]
    ],
    "What does SI-31 mean?": [["SI-31 Out of memory"]],
    "Can I release to production on Sunday with a colleague approval?": [["on-call lead"]],
    "What is the default memory per ShipIt replica?": [["512 MB"]],
    "How long does a SwiftCart refund take?": [["5 to 7 working days"]],
    "Is SkyLine flight change free on Flex?": [["fare difference"]],
    "Someone stole my bank card, what now?": [["Block it"]],
    "Are accident related dental costs covered in the first week of a SecureLife policy?": [
        ["accidents"],
        ["dental"],
    ],
}


def load_chunks(path: Path = Path("data/chunks/chunks.jsonl")) -> list[Chunk]:
    """Load chunks from JSONL."""
    return [
        Chunk.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_source_mapping(chunks: list[Chunk]) -> list[dict[str, object]]:
    """Build fact-based source mapping for all 21 answerable questions."""
    with Path("eval/eval_questions.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    mapping: list[dict[str, object]] = []
    for row in rows:
        q_type = row["type"].strip().lower()
        if q_type in ("unanswerable", "ambiguous"):
            continue
        q = row["question"]
        evidences = QUESTION_EVIDENCE[q]
        prods = detect_products_in_query(q)
        facts: list[dict[str, object]] = []
        for ev_options in evidences:
            cids = [
                c.chunk_id
                for c in chunks
                if any(
                    _normalize_for_match(ev) in _normalize_for_match(c.text)
                    for ev in ev_options
                )
                and (not prods or c.product in prods)
            ]
            facts.append({"evidence_options": ev_options, "chunk_ids": cids})
        mapping.append(
            {
                "type": row["type"],
                "question": q,
                "source": row["source"],
                "required_facts": facts,
            }
        )
    return mapping


def _normalize_for_match(text: str) -> str:
    """Normalize away table pipes, bullets, line breaks, and extra spaces."""
    cleaned = text.replace("|", " ").replace("•", " ")
    return " ".join(cleaned.lower().split())


def _score_texts(
    top_texts: list[str], required_facts: list[list[str]]
) -> tuple[bool, bool, float]:
    """Return (hit_at_5, full_hit, mrr_contrib) using normalized evidence matching."""
    fact_norms = [[_normalize_for_match(e) for e in opts] for opts in required_facts]
    found_facts: set[int] = set()
    first_rank: int | None = None

    for rank, text in enumerate(top_texts, start=1):
        t_norm = _normalize_for_match(text)
        matched_any = False
        for idx, opts in enumerate(fact_norms):
            if any(ev in t_norm for ev in opts):
                found_facts.add(idx)
                matched_any = True
        if matched_any and first_rank is None:
            first_rank = rank

    hit = len(found_facts) > 0
    full_hit = len(found_facts) == len(fact_norms)
    mrr = (1.0 / first_rank) if first_rank is not None else 0.0
    return hit, full_hit, mrr


def main() -> None:
    chunks = load_chunks()
    mapping = build_source_mapping(chunks)
    Path("eval/source_mapping.json").write_text(
        json.dumps(mapping, indent=2), encoding="utf-8"
    )
    n = len(mapping)
    print(f"Answerable eval questions: {n} (source_mapping.json written)")

    # 1. Naive baseline (no product filter)
    naive_chunks = build_naive_chunks()
    naive_ret = NaiveRetriever(naive_chunks)
    n_hits = 0
    n_full = 0
    n_mrr = 0.0
    for item in mapping:
        q = str(item["question"])
        facts = item["required_facts"]
        assert isinstance(facts, list)
        evs = [list(f["evidence_options"]) for f in facts]
        res = naive_ret.search(q, top_k=5)
        hit, full, mrr = _score_texts([nc.text for nc, _ in res], evs)
        n_hits += int(hit)
        n_full += int(full)
        n_mrr += mrr
    print(
        f"\n[naive_baseline | no filter] Hit@5={n_hits}/{n} ({n_hits/n:.3f}) | "
        f"FullHit={n_full}/{n} ({n_full/n:.3f}) | MRR={n_mrr/n:.3f}"
    )

    # 2. Structured modes (both without filter and with auto-product filter)
    retriever = Retriever(chunks, qdrant_path=None)
    modes: list[RetrievalMode] = ["bm25", "vector", "hybrid", "hybrid_rerank"]
    for use_filter in (False, True):
        label = "auto-product filter" if use_filter else "no filter"
        print(f"\n--- Structured modes ({label}) ---")
        for mode in modes:
            hits = 0
            fulls = 0
            mrr_sum = 0.0
            misses: list[tuple[str, list[list[str]], list[str]]] = []
            for item in mapping:
                q = str(item["question"])
                facts = item["required_facts"]
                assert isinstance(facts, list)
                evs = [list(f["evidence_options"]) for f in facts]
                prods = detect_products_in_query(q) if use_filter else None
                res_s = retriever.search(q, mode=mode, top_k=5, products=prods)
                texts = [r.chunk.text for r in res_s]
                hit, full, mrr = _score_texts(texts, evs)
                hits += int(hit)
                fulls += int(full)
                mrr_sum += mrr
                if not full:
                    misses.append((q, evs, texts))
            print(
                f"[{mode}] Hit@5={hits}/{n} ({hits/n:.3f}) | "
                f"FullHit={fulls}/{n} ({fulls/n:.3f}) | MRR={mrr_sum/n:.3f}"
            )
            if use_filter and misses:
                print(f"  Misses ({len(misses)}):")
                for mq, mevs, mtexts in misses:
                    print(f"    Q: {mq}\n    Expected evidence: {mevs}")
                    for rank_i, mt in enumerate(mtexts, start=1):
                        flat = " ".join(mt.split())[:160]
                        print(f"      #{rank_i}: {flat}")


if __name__ == "__main__":
    main()
