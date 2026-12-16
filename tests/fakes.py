"""Stand-ins for the LLM and the embedding model, so tests run offline."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading

from midhra import describe, judge


class FakeLLM:
    """Describes a function by the operations in its body; judges pairs by a rule.

    ``verdicts`` maps a frozenset of two function names to a judge answer.
    """

    def __init__(self, verdicts: dict | None = None, fail_on: str | None = None) -> None:
        self.verdicts = verdicts or {}
        self.fail_on = fail_on
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> str:
        with self._lock:
            self.calls.append(system)
        if self.fail_on and self.fail_on in user:
            raise RuntimeError("boom")
        if system == describe.SYSTEM:
            body = user.split("\n\n", 1)[1]
            body = body.split(":", 1)[1] if ":" in body.split("\n", 1)[0] else body
            words = sorted(set(re.findall(r"[a-z]+", body.split("\n", 1)[-1].lower())))
            return "Computes using " + " ".join(words)
        if system == judge.SYSTEM:
            names = re.findall(r"^### [AB]: (\S+)", user, re.M)
            key = frozenset(n.rsplit(".", 1)[-1] for n in names)
            answer = self.verdicts.get(key, {"verdict": "different", "keep": "A", "reason": "no"})
            return "```json\n" + json.dumps(answer) + "\n```"
        raise AssertionError("unexpected prompt")


def fake_embedder(texts):
    """Bag of words hashed into 64 dimensions, L2-normalized."""
    out = []
    for text in texts:
        v = [0.0] * 64
        for word in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / norm for x in v])
    return out
