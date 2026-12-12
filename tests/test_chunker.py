from pathlib import Path

from rag_eval.chunker import chunk_markdown, load_corpus

CORPUS = Path(__file__).resolve().parent.parent / "corpus"


def test_splits_on_headings_and_keeps_heading_in_text():
    chunks = chunk_markdown("d", "# A\nx\n## B\ny")
    assert [c.id for c in chunks] == ["d#a", "d#b"]
    assert chunks[0].text.startswith("# A")
    assert chunks[1].text.startswith("## B")


def test_text_before_first_heading_is_intro():
    chunks = chunk_markdown("d", "hola\n# A\nx")
    assert chunks[0].id == "d#intro"
    assert chunks[1].id == "d#a"


def test_heading_inside_code_fence_is_ignored():
    chunks = chunk_markdown("d", "# A\n```\n# comment\n```\nx")
    assert [c.id for c in chunks] == ["d#a"]


def test_duplicate_slugs_get_suffix():
    chunks = chunk_markdown("d", "## Uso\na\n## Uso\nb")
    assert [c.id for c in chunks] == ["d#uso", "d#uso-2"]


def test_link_in_heading_is_stripped_from_id():
    chunks = chunk_markdown("d", "## Con [PactumJS](https://x)\ntexto")
    assert chunks[0].id == "d#con-pactumjs"


def test_real_corpus_has_41_chunks_and_unique_ids():
    chunks = load_corpus(CORPUS)
    ids = [c.id for c in chunks]
    assert len(chunks) == 41
    assert len(set(ids)) == 41
