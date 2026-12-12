import json
from pathlib import Path
from types import SimpleNamespace

from rag_eval.chunker import Chunk
from rag_eval.cli import main
from rag_eval.embeddings import EmbeddingRetriever, FakeEmbedder, OpenAIEmbedder

ROOT = Path(__file__).resolve().parent.parent


def chunk(chunk_id, text):
    return Chunk(id=chunk_id, doc=chunk_id.split("#")[0], heading="h", text=text)


class CountingEmbedder:
    """Wraps FakeEmbedder and records every text it is asked to embed."""

    def __init__(self, name="counting"):
        self.name = name
        self._inner = FakeEmbedder()
        self.texts = []

    def embed(self, texts):
        self.texts.extend(texts)
        return self._inner.embed(texts)


CHUNKS = [chunk("a#x", "perro gato"), chunk("b#x", "auto moto camion")]


def test_ranks_most_similar_chunk_first():
    retriever = EmbeddingRetriever(CHUNKS, FakeEmbedder())
    hits = retriever.search("gato", 2)
    assert hits[0].chunk_id == "a#x"
    assert hits[0].score > hits[1].score


def test_k_limits_results_and_returns_each_chunk_once():
    retriever = EmbeddingRetriever(CHUNKS, FakeEmbedder())
    assert len(retriever.search("gato", 1)) == 1
    assert sorted(h.chunk_id for h in retriever.search("gato", 10)) == ["a#x", "b#x"]


def test_ties_break_by_chunk_id():
    retriever = EmbeddingRetriever([chunk("b#x", "mismo texto"), chunk("a#x", "mismo texto")], FakeEmbedder())
    assert [h.chunk_id for h in retriever.search("texto", 2)] == ["a#x", "b#x"]


def test_empty_query_returns_empty_list():
    assert EmbeddingRetriever(CHUNKS, FakeEmbedder()).search("   ", 3) == []


def test_second_construction_reads_the_cache_and_embeds_nothing(tmp_path):
    first = CountingEmbedder()
    EmbeddingRetriever(CHUNKS, first, cache_dir=tmp_path).search("gato", 1)
    assert len(first.texts) == 3  # two chunks and one query

    second = CountingEmbedder()
    EmbeddingRetriever(CHUNKS, second, cache_dir=tmp_path).search("gato", 1)
    assert second.texts == []


def test_cache_is_not_shared_between_embedders(tmp_path):
    EmbeddingRetriever(CHUNKS, CountingEmbedder("one"), cache_dir=tmp_path)
    other = CountingEmbedder("two")
    EmbeddingRetriever(CHUNKS, other, cache_dir=tmp_path)
    assert len(other.texts) == 2


def test_openai_embedder_returns_vectors_in_input_order():
    calls = []

    def create(model, input):
        calls.append((model, list(input)))
        data = [SimpleNamespace(index=i, embedding=[float(i), 1.0]) for i in reversed(range(len(input)))]
        return SimpleNamespace(data=data)

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    embedder = OpenAIEmbedder("some-model", client=client)
    vectors = embedder.embed(["uno", "dos", "tres"])
    assert vectors == [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
    assert calls == [("some-model", ["uno", "dos", "tres"])]
    assert embedder.name == "openai:some-model"


def test_cli_retrieval_with_fake_embeddings(tmp_path):
    out = tmp_path / "emb.json"
    code = main(
        [
            "retrieval",
            "--retriever",
            "fake-embeddings",
            "--corpus",
            str(ROOT / "corpus"),
            "--questions",
            str(ROOT / "data" / "questions.jsonl"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["retriever"].startswith("embeddings:")
    assert data["n"] == 23
