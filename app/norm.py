import re

_TOKEN = re.compile(r"[a-z0-9]+")

# Markdown characters the citation check ignores, per API_CONTRACT.md.
_MD_CHARS = re.compile(r"[#*_`>|~]+")


def normalize_markdown(text: str) -> str:
    """Strip markdown bullets/emphasis and collapse whitespace."""
    return re.sub(r"\s+", " ", _MD_CHARS.sub(" ", text)).strip()


def norm_tokens(text: str) -> list[str]:
    return _TOKEN.findall(normalize_markdown(text).lower())


# Words that carry no topic: enough to tell "days the office is expected" from
# "days of the year it is stated". Deliberately short — it only has to cover the
# function words that appear in every question and every policy sentence.
STOPWORDS = frozenset(
    """a an and are as at be been by can could did do does for from get got has have he her his how i if
    in is it its me my not of on or our out per should so than that the their them then there these they
    this to us was we were what when where which who will with would you your all any about after before
    between during each other more most much many""".split()
)


def content_tokens(text: str) -> set[str]:
    """Topic-bearing tokens: lowered, de-markdowned, stopwords and fragments removed."""
    return {token for token in norm_tokens(text) if token not in STOPWORDS and len(token) > 2}
