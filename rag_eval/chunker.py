"""Split Markdown documents into chunks by heading. Chunk ids are `<doc>#<slug>`."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

_HEADING = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")  # [text](url) -> text, so ids stay short


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    heading: str
    text: str


def slugify(text: str) -> str:
    """Lowercase, strip accents, collapse anything non-alphanumeric to '-'."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", folded.lower()).strip("-") or "section"


def chunk_markdown(doc: str, text: str) -> list[Chunk]:
    """Split on headings of level 1 to 3 (outside code fences).

    Text before the first heading goes in `<doc>#intro`. Repeated slugs get -2, -3...
    A chunk's text includes its own heading line, so retrieval can match on it.
    """
    sections: list[tuple[str, list[str]]] = [("intro", [])]
    in_fence = False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            sections.append((m.group(2), [line]))
        else:
            sections[-1][1].append(line)

    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        slug = slugify(_LINK.sub(r"\1", heading))
        seen[slug] = seen.get(slug, 0) + 1
        if seen[slug] > 1:
            slug = f"{slug}-{seen[slug]}"
        chunks.append(Chunk(f"{doc}#{slug}", doc, heading, body))
    return chunks


def load_corpus(corpus_dir: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        chunks.extend(chunk_markdown(path.stem, path.read_text(encoding="utf-8")))
    return chunks
