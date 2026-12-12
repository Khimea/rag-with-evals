from pathlib import Path

from rag_eval.chunker import Chunk, load_corpus
from rag_eval.retrievers import BM25Retriever, tokenize

CORPUS = Path(__file__).resolve().parent.parent / "corpus"


def chunk(chunk_id, text):
    return Chunk(id=chunk_id, doc=chunk_id.split("#")[0], heading="h", text=text)


def test_tokenize_folds_accents_and_drops_stopwords():
    assert tokenize("La instalación de Node") == ["instalacion", "node"]


def test_ranks_matching_chunk_first():
    retriever = BM25Retriever([chunk("a#x", "perro gato"), chunk("b#x", "auto moto camion")])
    hits = retriever.search("gato", 2)
    assert [h.chunk_id for h in hits] == ["a#x"]
    assert hits[0].score > 0


def test_empty_and_stopword_only_query_return_empty_list():
    retriever = BM25Retriever([chunk("a#x", "perro gato")])
    assert retriever.search("", 3) == []
    assert retriever.search("el de la", 3) == []


def test_k_larger_than_corpus_returns_each_chunk_once():
    retriever = BM25Retriever(
        [chunk("a#x", "node uno"), chunk("b#x", "node dos"), chunk("c#x", "node tres")]
    )
    ids = [h.chunk_id for h in retriever.search("node", 10)]
    assert sorted(ids) == ["a#x", "b#x", "c#x"]


def test_ties_break_by_chunk_id():
    retriever = BM25Retriever([chunk("b#x", "mismo texto"), chunk("a#x", "mismo texto")])
    assert [h.chunk_id for h in retriever.search("texto", 2)] == ["a#x", "b#x"]


def test_accented_query_matches_unaccented_text():
    retriever = BM25Retriever([chunk("a#x", "instalacion de dependencias"), chunk("b#x", "otra cosa")])
    assert [h.chunk_id for h in retriever.search("instalación", 2)] == ["a#x"]


def test_real_corpus_known_question():
    retriever = BM25Retriever(load_corpus(CORPUS))
    ids = [h.chunk_id for h in retriever.search("valor por defecto de EXPECT_TIMEOUT", 3)]
    assert "Framework-Playwright#variables-de-entorno" in ids
