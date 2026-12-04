import re
from dataclasses import dataclass
from pathlib import Path

from .norm import norm_tokens

# "## 4. Accommodation" -> top-level section number 4.
_SECTION_HEADING = re.compile(r"^##\s+(\d+)\.\s*(.*)$")
_SUB_HEADING = re.compile(r"^#{1,6}\s")
# Bullets and numbered items are atomic citation units; inside them only
# sentence-final punctuation splits. Colons must not split, or "Domestic
# hotels: maximum NGN 80,000 per night." becomes an unusable fragment.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|^[ \t]*(?:[-*]|\d+\.)\s+", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    doc_id: str
    section: str
    section_title: str
    text: str
    body: str
    tokens: list[str]
    sentences: list[str]


def split_sentences(body: str) -> list[str]:
    """Verbatim spans a quote can be anchored to, so quotes stay word-for-word."""
    out = []
    for raw in _SENTENCE_END.split(body.strip()):
        line = (raw or "").strip()
        if line:
            out.append(line)
    return out


def parse_markdown(doc_id: str, markdown: str) -> list[dict]:
    """Split a policy into one chunk per top-level '## N. Title' section.

    Section-level chunks match the contract's citation shape (doc_id + top-level
    section number + quote), which keeps every quote inside a single section.
    """
    sections: list[dict] = []
    number = None
    title = ""
    lines: list[str] = []
    preamble: list[str] = []

    def flush() -> None:
        if number is None:
            return
        body = "\n".join(lines).strip()
        if body:
            sections.append({"section": number, "title": title, "body": body})

    for line in markdown.splitlines():
        match = _SECTION_HEADING.match(line)
        if match:
            flush()
            number, title = match.group(1), match.group(2).strip()
            lines = []
        elif number is None:
            preamble.append(line)
        elif _SUB_HEADING.match(line):
            # A sub-heading is not a new top-level section; keep it as body text.
            lines.append(line)
        else:
            lines.append(line)
    flush()
    return sections


def load_corpus(policies_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(policies_dir.glob("*.md")):
        for section in parse_markdown(path.stem, path.read_text(encoding="utf-8")):
            body = section["body"]
            # The title is prepended for retrieval context only; the verbatim
            # body is what quotes are anchored to.
            text = f"## {section['section']}. {section['title']}\n{body}"
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    doc_id=path.stem,
                    section=section["section"],
                    section_title=section["title"],
                    text=text,
                    body=body,
                    tokens=norm_tokens(text),
                    sentences=split_sentences(body),
                )
            )
    return chunks
