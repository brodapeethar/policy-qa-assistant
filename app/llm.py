"""Local generation via llama.cpp, so the service needs no API key and runs offline.

The model is a quantised GGUF file loaded in-process. Swapping providers means
replacing this one class: rag.py only calls chat() and available().

Generation is grammar-constrained. Asking a 0.5B model for JSON in the prompt and
parsing whatever comes back is not reliable enough to ship: on the measured
15-question run three requests returned HTTP 500 because the model wrote a quote
mark inside its own answer string, and one generated 400 tokens of repetition
before being cut off, taking 78s and breaking the contract's 60s ceiling. A GBNF
grammar makes both impossible — the decoder cannot emit a token that would leave
the grammar, so the response is always parseable and always ends when the object
closes.
"""

import json
import threading

from llama_cpp import Llama
from llama_cpp.llama_grammar import LlamaGrammar

# The shape rag.py's SYSTEM_PROMPT describes, plus two constraints that matter
# more than the shape on this hardware:
# - `ws` allows at most one space and no newline, so the model cannot spend 30
#   tokens pretty-printing indentation.
# - the array rule enumerates 0..max_citations elements instead of using `*`, so
#   an over-cited answer is unrepresentable rather than merely discouraged.
# Both bound the completion length, and completion length *is* latency here.
_GRAMMAR_TEMPLATE = r"""
root ::= ws "{" ws "\"answer\"" ws ":" ws string ws "," ws "\"citations\"" ws ":" ws array ws "}" ws
__ARRAY_RULE__
citation ::= "{" ws "\"chunk_id\"" ws ":" ws integer ws "," ws "\"quote\"" ws ":" ws string ws "}"
string ::= "\"" character* "\""
character ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
integer ::= "-"? ("0" | [1-9] [0-9]*)
ws ::= " "?
"""


def _array_rule(max_citations: int) -> str:
    options = ['"[" ws "]"']
    for count in range(1, max_citations + 1):
        body = "citation" + ' ("," ws citation)' * (count - 1)
        options.append(f'"[" ws {body} ws "]"')
    return "array ::= " + " | ".join(options)


def build_json_grammar(max_citations: int) -> str:
    return _GRAMMAR_TEMPLATE.replace("__ARRAY_RULE__", _array_rule(max_citations))


class ProviderUnavailable(RuntimeError):
    """The model backend cannot be used: the API must answer 500."""


class LocalChat:
    def __init__(self, model_path: str, context_tokens: int, max_new_tokens: int, threads: int = 4, grammar: str = ""):
        self.model_path = model_path
        self.context_tokens = context_tokens
        self.max_new_tokens = max_new_tokens
        self.threads = threads
        self._grammar_text = grammar
        self._grammar: LlamaGrammar | None = None
        self._llm: Llama | None = None
        # One Llama holds one KV cache, so two concurrent requests sharing it
        # interleave their tokens and both answers come out corrupted. The
        # endpoints run on a threadpool, so generation is serialised. A second
        # instance per core would buy throughput but not on a 3.8 GB box.
        self._lock = threading.Lock()

    def _compiled_grammar(self) -> LlamaGrammar | None:
        if self._grammar_text and self._grammar is None:
            # Built once and reused: compiling a GBNF grammar per request is pure
            # overhead on top of an already slow decode.
            self._grammar = LlamaGrammar.from_string(self._grammar_text, verbose=False)
        return self._grammar

    def _model(self) -> Llama:
        if self._llm is None:
            with self._lock:
                if self._llm is None:
                    try:
                        self._llm = Llama(model_path=self.model_path, n_ctx=self.context_tokens, n_threads=self.threads, verbose=False)
                    except Exception as exc:  # llama.cpp raises plain Exception for a missing/corrupt file
                        raise ProviderUnavailable(f"could not load the local model {self.model_path}: {exc}") from exc
        return self._llm

    def available(self) -> bool:
        try:
            self._model()
            return True
        except ProviderUnavailable:
            return False

    def chat(self, system: str, user: str) -> str:
        model = self._model()
        try:
            with self._lock:
                result = model.create_chat_completion(
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    temperature=0,
                    max_tokens=self.max_new_tokens,
                    grammar=self._compiled_grammar(),
                )
        except Exception as exc:
            raise ProviderUnavailable(f"generation failed: {exc}") from exc
        try:
            choice = result["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderUnavailable("the model returned an unexpected completion shape") from exc
        if choice.get("finish_reason") == "length":
            # The grammar guarantees the only way to run out of tokens mid-object
            # is a model that will not finish, which no downstream stage can
            # recover a citation from.
            raise ProviderUnavailable("the model did not finish its answer within the token budget")
        return content

    @staticmethod
    def parse_json(content: str) -> dict:
        text = content.strip()
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise ProviderUnavailable("model did not return a JSON object")
        try:
            data = json.loads(text[start : end + 1])
        except ValueError as exc:
            raise ProviderUnavailable(f"model returned unreadable JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ProviderUnavailable("model returned JSON that is not an object")
        return data
