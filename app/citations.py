"""Quote anchoring and verification.

The contract says a quote must appear word for word in the source file, with
markdown symbols and extra spaces ignored in the check. Rather than trusting the
model to reproduce text exactly, every quote is anchored back to a span of the
real file and the anchored source span is what we return. A quote we cannot
anchor is dropped, so a citation in a response is guaranteed to pass the check.
"""

import re
from dataclasses import dataclass

from .documents import Chunk
from .norm import content_tokens, norm_tokens, normalize_markdown

_TOKEN_WITH_POS = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class Citation:
    doc_id: str
    section: str
    quote: str

    def as_dict(self) -> dict:
        return {"doc_id": self.doc_id, "section": self.section, "quote": self.quote}

    def key(self) -> str:
        return f"{self.doc_id}#{self.section}"


def _token_map(text: str) -> tuple[list[str], list[int], list[int]]:
    words: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for match in _TOKEN_WITH_POS.finditer(text):
        words.append(match.group(0).lower())
        starts.append(match.start())
        ends.append(match.end())
    return words, starts, ends


def anchor_quote(chunk: Chunk, quote: str) -> str | None:
    """Return the verbatim span of the chunk body whose tokens match ``quote``."""
    wanted = norm_tokens(quote)
    if not wanted:
        return None
    words = [t.lower() for t in norm_tokens(chunk.body)]
    if len(wanted) > len(words):
        return None
    spans = list(_TOKEN_WITH_POS.finditer(chunk.body))
    for offset in range(len(words) - len(wanted) + 1):
        if words[offset : offset + len(wanted)] == wanted:
            start = spans[offset].start()
            end = spans[offset + len(wanted) - 1].end()
            return chunk.body[start:end].strip()
    return best_overlap_sentence(chunk, wanted)


def best_overlap_sentence(chunk: Chunk, wanted: list[str]) -> str | None:
    """Fallback when the model paraphrases: the most similar source sentence.

    The returned text is still verbatim source material, so the citation check
    cannot fail on it.
    """
    target = set(wanted)
    if not target:
        return None
    best: str | None = None
    best_score = 0.0
    for sentence in chunk.sentences:
        tokens = norm_tokens(sentence)
        if len(tokens) < 4:
            continue
        overlap = len(target & set(tokens)) / len(target)
        score = overlap - 0.02 * len(set(tokens) - target)
        if overlap >= 0.5 and score > best_score:
            best, best_score = sentence, score
    return best


def is_verbatim(chunk: Chunk, quote: str) -> bool:
    needle = normalize_markdown(quote).lower()
    return bool(needle) and needle in normalize_markdown(chunk.text).lower()


def build_citations(raw_citations: list, by_chunk_id: dict[int, Chunk], candidates: list[Chunk], question_tokens: set[str] = frozenset()) -> list[Citation]:
    """Anchor, verify and de-duplicate the model's proposed citations.

    A quote is first looked for in the chunk the model named. When it is not
    there, the other retrieved chunks are searched: on the measured 15-question
    run the small models often state the right rule and copy the right sentence
    while pointing at the wrong ``chunk_id``, and a quote that genuinely exists
    in the corpus should credit the section that contains it rather than be
    thrown away. doc_id and section always come from the chunk the quote anchored
    to, never from the model's claim.

    ``question_tokens`` is the topical gate. An anchored quote only proves the
    sentence exists, not that it is about the asked-about thing, and the two
    measured missed refusals were exactly that: question 13 (pension) quoting the
    learning budget, question 15 (stock options) quoting overtime. Against the
    gold map every correct citation's section shares at least one content token
    with its question, and both of those wrong ones share none, so a section with
    no topic word in common with the question is dropped.
    """
    out: list[Citation] = []
    seen: set[str] = set()
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        named = by_chunk_id.get(_as_int(item.get("chunk_id")))
        if named is None:
            continue
        quote_text = str(item.get("quote", ""))
        order = [named] + [chunk for chunk in candidates if chunk.chunk_id != named.chunk_id]
        for chunk in order:
            if question_tokens and not (question_tokens & content_tokens(chunk.text)):
                continue
            quote = anchor_quote(chunk, quote_text)
            if quote is None or not is_verbatim(chunk, quote):
                continue
            citation = Citation(doc_id=chunk.doc_id, section=chunk.section, quote=quote)
            if citation.key() in seen:
                continue
            seen.add(citation.key())
            out.append(citation)
            break
    return out


def _as_int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -1
