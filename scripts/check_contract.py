"""Check the running service against every testable rule in API_CONTRACT.md.

This is the gate to run after starting the service; its output is what the
README quotes.

    python scripts/check_contract.py
"""

import os
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.norm import normalize_markdown  # noqa: E402

BASE = f"http://127.0.0.1:{os.environ.get('PORT', '8000')}"
TOP_LEVEL = re.compile(r"^##\s+(\d+)\.", re.MULTILINE)

checks: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{f' - {detail}' if detail else ''}")


def main() -> int:
    docs = {path.stem: path.read_text(encoding="utf-8") for path in sorted((ROOT / "policies").glob("*.md"))}
    sections = {name: set(TOP_LEVEL.findall(text)) for name, text in docs.items()}

    with httpx.Client(base_url=BASE, timeout=120.0) as client:
        response = client.get("/health")
        record("GET /health returns 200 {'status': 'ok'}", response.status_code == 200 and response.json() == {"status": "ok"}, f"{response.status_code} {response.text}")

        asked = []
        for question in [
            "How much paternity leave do I get?",
            "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?",
            "Can I bring my dog to the office?",
        ]:
            started = time.time()
            response = client.post("/ask", json={"question": question})
            elapsed = time.time() - started
            asked.append((question, response, elapsed))

        for question, response, elapsed in asked:
            short = question[:48]
            record(f"200 for a valid question ({short}...)", response.status_code == 200, f"HTTP {response.status_code}, {elapsed:.1f}s")
            record(f"  responds within 60s ({elapsed:.1f}s)", elapsed < 60, f"{elapsed:.1f}s")
            record("  Content-Type is application/json", "application/json" in response.headers.get("content-type", ""), response.headers.get("content-type", ""))
            payload = response.json()
            record("  response has exactly the four contract fields", set(payload) == {"question", "answered", "answer", "citations"}, str(sorted(payload)))
            record("  question echoed exactly as received", payload.get("question") == question)
            record("  answered is a boolean", isinstance(payload.get("answered"), bool))
            record("  citations is an array", isinstance(payload.get("citations"), list))

            citations = payload.get("citations") or []
            if payload.get("answered") is True:
                record("  answered=true has at least one citation", len(citations) >= 1, f"{len(citations)} citations")
                for citation in citations:
                    record("    every citation has exactly doc_id/section/quote", set(citation) == {"doc_id", "section", "quote"}, str(sorted(citation)))
                    record(f"    doc_id exists as a policy file: {citation.get('doc_id')}", citation.get("doc_id") in docs)
                    record(f"    section is a top-level heading in that doc: {citation.get('section')}", str(citation.get("section")) in sections.get(citation.get("doc_id"), set()), f"have {sorted(sections.get(citation.get('doc_id'), set()))}")
                    needle = normalize_markdown(citation.get("quote", "")).lower()
                    haystack = normalize_markdown(docs.get(citation.get("doc_id"), "")).lower()
                    record("    quote appears word for word in the source file", bool(needle) and needle in haystack, f"quote={citation.get('quote','')[:60]!r}")
                    # The quote must also sit under the section it is credited to.
                    body = docs.get(citation.get("doc_id"), "")
                    match = re.search(rf"^##\s+{re.escape(str(citation.get('section')))}\.(.*?)(?=^##\s+\d+\.|\Z)", body, re.MULTILINE | re.DOTALL)
                    scoped = normalize_markdown(match.group(1)).lower() if match else ""
                    record("    quote lies inside the cited section", bool(needle) and needle in scoped)
            else:
                record("  answered=false returns empty citations", citations == [], f"{len(citations)} citations")
                record("  answered=false states the documents do not cover it", "do not contain" in str(payload.get("answer", "")).lower() or "not cover" in str(payload.get("answer", "")).lower(), str(payload.get("answer", ""))[:60])

        # Error cases: the contract requires an error status, never 200 + answered:false.
        for name, body in [
            ("question missing", {}),
            ("question empty", {"question": ""}),
            ("question whitespace only", {"question": "   "}),
            ("question over 1000 chars", {"question": "a" * 1001}),
            ("question not a string", {"question": 42}),
            ("body is not an object", ["question"]),
            ("body is not JSON", None),
        ]:
            if body is None:
                response = client.post("/ask", content=b"not json", headers={"content-type": "application/json"})
            else:
                response = client.post("/ask", json=body)
            ok_status = response.status_code in (400, 422)
            try:
                shape = isinstance(response.json(), dict) and isinstance(response.json().get("error"), str) and bool(response.json().get("error"))
            except Exception:
                shape = False
            record(f"4xx with an error message: {name}", ok_status and shape, f"HTTP {response.status_code} body={response.text[:70]}")

        # A long-but-legal question must still work, and exactly 1000 chars is allowed.
        response = client.post("/ask", json={"question": "What is the annual leave entitlement? " + ("x" * 962)})
        record("1000-character question accepted", response.status_code == 200, f"HTTP {response.status_code}")

    passed = sum(1 for _, ok, _ in checks if ok)
    print(f"\n{passed}/{len(checks)} contract checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
