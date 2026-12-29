import json
from pathlib import Path

from rag_faqs.ingest import ingest_all
from rag_faqs.llm import MockLLMProvider
from rag_faqs.qa import NOT_FOUND_TEXT, answer_question
from rag_faqs.retrieval.index import Retriever


def _make_retriever(tmp_path: Path) -> Retriever:
    chunks = ingest_all(out_path=tmp_path / "chunks.jsonl")
    return Retriever(chunks, qdrant_path=None)


def test_qa_answered_with_valid_citation(tmp_path: Path) -> None:
    ret = _make_retriever(tmp_path)
    hits = ret.search("How much space does CloudVault Free give?", product="CloudVault", top_k=3)
    cid = hits[0].chunk.chunk_id
    mock = MockLLMProvider(
        [
            json.dumps(
                {
                    "status": "answered",
                    "answer": "CloudVault Free includes 5 GB.",
                    "citations": [cid],
                }
            )
        ]
    )
    resp = answer_question("How much space does CloudVault Free give?", ret, mock)
    assert resp.status == "answered"
    assert "5 GB" in resp.answer
    assert len(resp.citations) == 1
    assert resp.citations[0].chunk_id == cid


def test_qa_ambiguous_needs_clarification(tmp_path: Path) -> None:
    ret = _make_retriever(tmp_path)
    mock = MockLLMProvider([])
    resp = answer_question("How do I reset it?", ret, mock)
    assert resp.status == "needs_clarification"
    assert len(mock.calls) == 0


def test_qa_abstention_not_found(tmp_path: Path) -> None:
    ret = _make_retriever(tmp_path)
    mock = MockLLMProvider(
        [json.dumps({"status": "not_found", "answer": NOT_FOUND_TEXT, "citations": []})]
    )
    resp = answer_question("What is the price of CloudVault Enterprise?", ret, mock)
    assert resp.status == "not_found"
    assert resp.answer == NOT_FOUND_TEXT


def test_qa_rejected_on_hallucinated_number(tmp_path: Path) -> None:
    ret = _make_retriever(tmp_path)
    hits = ret.search("How much space does CloudVault Free give?", product="CloudVault", top_k=3)
    cid = hits[0].chunk.chunk_id
    bad = json.dumps({"status": "answered", "answer": "It includes 999 GB.", "citations": [cid]})
    mock = MockLLMProvider([bad, bad])
    resp = answer_question("How much space does CloudVault Free give?", ret, mock)
    assert resp.status == "rejected"
    assert len(mock.calls) == 2


def test_ollama_provider_gateway_format_and_think_stripping(monkeypatch: object) -> None:
    import httpx
    import pytest

    from rag_faqs.llm import LLMError, OllamaProvider

    mp = pytest.MonkeyPatch()
    captured: dict[str, object] = {}

    def _fake_post(url: str, **kwargs: object) -> httpx.Response:
        captured["url"] = url
        captured["headers"] = kwargs.get("headers")
        captured["json"] = kwargs.get("json")
        captured["follow_redirects"] = kwargs.get("follow_redirects")
        return httpx.Response(
            200,
            json={
                "response": (
                    '<think>reasoning</think>{"status":"not_found","answer":"x","citations":[]}'
                )
            },
        )

    mp.setattr(httpx, "post", _fake_post)
    try:
        prov = OllamaProvider("https://gw.example.com/run", "secret-key")
        out = prov.generate(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
        )
        assert captured["url"] == "https://gw.example.com/run"
        assert captured["headers"] == {"Content-Type": "application/json", "apikey": "secret-key"}
        assert captured["json"] == {
            "prompt": "sys\n\nq",
            "temperature": 0,
            "max_tokens": 4096,
            "stream": False,
        }
        assert captured["follow_redirects"] is False
        assert out == '{"status":"not_found","answer":"x","citations":[]}'

        def _err_post(url: str, **kwargs: object) -> httpx.Response:
            return httpx.Response(502, text="bad")

        mp.setattr(httpx, "post", _err_post)
        with pytest.raises(LLMError) as exc_info:
            prov.generate([{"role": "user", "content": "q"}])
        assert "502" in str(exc_info.value)
        assert "secret-key" not in str(exc_info.value)
        assert "gw.example.com" not in str(exc_info.value)
    finally:
        mp.undo()


def test_qa_unknown_product_returns_not_found(tmp_path: Path) -> None:
    ret = _make_retriever(tmp_path)
    mock = MockLLMProvider([])
    resp = answer_question("What is the refund policy for NoteFlow?", ret, mock)
    assert resp.status == "not_found"


def test_qa_extracts_last_valid_json_after_echoed_schema(tmp_path: Path) -> None:
    ret = _make_retriever(tmp_path)
    hits = ret.search("How much space does CloudVault Free give?", product="CloudVault", top_k=3)
    cid = hits[0].chunk.chunk_id
    echoed = (
        '{"status": "answered" | "not_found", "answer": "<text>", '
        '"citations": ["<chunk_id>"]}.\n\n'
        + json.dumps(
            {
                "status": "answered",
                "answer": "CloudVault Free includes 5 GB.",
                "citations": [cid],
            }
        )
    )
    mock = MockLLMProvider([echoed])
    resp = answer_question("How much space does CloudVault Free give?", ret, mock)
    assert resp.status == "answered"
    assert resp.answer == "CloudVault Free includes 5 GB."


def test_number_validation_whole_numbers_and_conversions() -> None:
    from rag_faqs.qa import _is_number_supported

    assert not _is_number_supported("1", "amount 125000", ["no numbers"])
    assert not _is_number_supported("5", "default 512 MB", ["512 MB"])
    assert _is_number_supported("1,250.00", "1250", ["1250"])

    # Conversions
    assert _is_number_supported("1,250.00", "125000", ["49900 means INR 499.00"])
    assert not _is_number_supported("125.00", "125000", ["49900 means INR 499.00"])
    assert not _is_number_supported("1,250.00", "125000", ["unrelated text"])


def test_conversion_rejects_1_for_125000() -> None:
    from rag_faqs.qa import _is_number_supported

    assert not _is_number_supported(
        "1",
        "What is the INR value of amount 125000 in PayFlow?",
        ["You probably sent rupees instead of paise. Amounts are integers."],
    )
    assert _is_number_supported(
        "1,250.00",
        "What is the INR value of amount 125000 in PayFlow?",
        ["49900 means INR 499.00"],
    )


def test_number_re_parses_comma_decimal_as_one_number() -> None:
    from rag_faqs.qa import _is_number_supported, _numbers_in_text

    assert _numbers_in_text("INR 1,250.00") == ["1,250.00"]
    assert _is_number_supported(
        "1,250.00",
        "What is the INR value of amount 125000 in PayFlow?",
        ["49900 means INR 499.00"],
    )
    assert not _is_number_supported(
        "1,250.99",
        "What is the INR value of amount 125000 in PayFlow?",
        ["49900 means INR 499.00"],
    )
