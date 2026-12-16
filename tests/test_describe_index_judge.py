import pytest

from fakes import FakeLLM, fake_embedder
from midhra.describe import describe_functions
from midhra.index import Pair, VectorIndex
from midhra.judge import DIFFERENT, FUSABLE, IDENTICAL, judge_pair
from midhra.scanner import scan_source
from midhra.store import FunctionStore


@pytest.fixture
def store():
    with FunctionStore() as s:
        yield s


def add(store, path, lang, code):
    store.replace_file(scan_source(code.encode(), lang, path))


def test_describe_fills_every_description_and_survives_failures(store):
    add(store, "a.py", "python", "def a(x):\n    return x + 1\n\ndef b(y):\n    return y * 2\n")
    result = describe_functions(store, FakeLLM(fail_on="y * 2"), workers=4)
    assert result.described == 1 and len(result.failures) == 1
    assert [f.name for f in store.find(described=True)] == ["a"]
    again = describe_functions(store, FakeLLM(), workers=4)
    assert again.described == 1 and len(store.find(described=False)) == 0


def test_index_sync_is_incremental(store, tmp_path):
    add(store, "a.py", "python", "def a(x):\n    return x + 1\n")
    describe_functions(store, FakeLLM())
    index = VectorIndex(tmp_path / "chroma", embedder=fake_embedder)
    assert index.sync(store) == (1, 0)
    assert index.sync(store) == (0, 0)
    store.remove_file("a.py")
    assert index.sync(store) == (0, 1)
    assert len(index) == 0


def test_candidate_pairs(store, tmp_path):
    add(store, "a.py", "python",
        "def total(xs):\n    return sum(x.price for x in xs)\n\n"
        "def unrelated(path):\n    return open(path).read()\n")
    add(store, "b.py", "python", "def cart_sum(items):\n    return sum(x.price for x in items)\n")
    add(store, "c.js", "javascript", "function total(xs) { return sum(x.price for x in xs) }\n")
    add(store, "d.py", "python",
        "class A:\n    def __init__(self):\n        pass\n\n"
        "class B:\n    def __init__(self):\n        pass\n")
    describe_functions(store, FakeLLM())
    index = VectorIndex(tmp_path / "chroma", embedder=fake_embedder)
    index.sync(store)
    pairs = index.candidate_pairs(store, threshold=0.8)
    names = [{p.a.name, p.b.name} for p in pairs]
    assert {"total", "cart_sum"} in names
    assert all("__init__" not in n for n in names)  # constructors are never paired
    assert all(p.a.language == p.b.language for p in pairs if "c.js" in (p.a.path, p.b.path))
    assert not any({"total", "unrelated"} == n for n in names)

    pair = next(p for p in pairs if {p.a.name, p.b.name} == {"total", "cart_sum"})
    store.record_judgment(pair.a, pair.b, DIFFERENT, "kept-apart")
    assert pair not in index.candidate_pairs(store, threshold=0.8)
    assert pair in index.candidate_pairs(store, threshold=0.8, include_judged=True)


def _pair(store):
    a, b = list(store)
    return Pair(a, b, 0.9, "embedding")


def test_judge_parses_verdicts(store):
    add(store, "a.py", "python", "def a(x):\n    return x\n\ndef b(x):\n    return x\n")
    pair = _pair(store)
    llm = FakeLLM({frozenset({"a", "b"}): {"verdict": "identical", "keep": "B", "reason": "same"}})
    j = judge_pair(llm, pair)
    assert (j.verdict, j.keep.name, j.remove.name, j.error) == (IDENTICAL, "b", "a", None)

    llm = FakeLLM({frozenset({"a", "b"}): {"verdict": "fusable", "keep": "A", "reason": "",
                                            "fused_code": "def a(x, y=0):\n    return x + y"}})
    j = judge_pair(llm, pair)
    assert j.verdict == FUSABLE and j.fused_code.startswith("def a(x, y=0)")


@pytest.mark.parametrize("answer", [
    {"verdict": "maybe"},
    {"verdict": "fusable", "keep": "A"},
    {"verdict": "fusable", "keep": "A", "fused_code": "def other(): pass"},
])
def test_judge_rejects_bad_answers(store, answer):
    add(store, "a.py", "python", "def a(x):\n    return x\n\ndef b(x):\n    return x\n")
    j = judge_pair(FakeLLM({frozenset({"a", "b"}): answer}), _pair(store))
    assert j.verdict == DIFFERENT and j.error


def test_changing_the_embedding_model_reembeds(store, tmp_path):
    add(store, "a.py", "python", "def a(x):\n    return x + 1\n")
    describe_functions(store, FakeLLM())
    first = VectorIndex(tmp_path / "chroma", embedder=fake_embedder, model_name="m1")
    assert first.sync(store) == (1, 0)
    same = VectorIndex(tmp_path / "chroma", embedder=fake_embedder, model_name="m1")
    assert same.sync(store) == (0, 0)
    other = VectorIndex(tmp_path / "chroma", embedder=fake_embedder, model_name="m2")
    assert other.sync(store) == (1, 0)


def test_default_model_is_a_local_hf_model(monkeypatch):
    from midhra.index import DEFAULT_EMBED_MODEL, embed_model_name

    monkeypatch.delenv("MIDHRA_EMBED_MODEL", raising=False)
    assert embed_model_name() == DEFAULT_EMBED_MODEL == "BAAI/bge-small-en-v1.5"
    monkeypatch.setenv("MIDHRA_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    assert embed_model_name() == "sentence-transformers/all-MiniLM-L6-v2"
    assert embed_model_name("x/y") == "x/y"


def test_stubs_are_never_paired(store, tmp_path):
    add(store, "p.py", "python",
        "from typing import overload\n\n"
        "@overload\ndef f(x: int) -> int: ...\n\n@overload\ndef f(x: str) -> str: ...\n\n"
        "class P:\n    def a(self):\n        ...\n\n    def b(self):\n        pass\n")
    assert store.identical_bodies() == []
    describe_functions(store, FakeLLM())
    index = VectorIndex(tmp_path / "chroma", embedder=fake_embedder)
    index.sync(store)
    assert index.candidate_pairs(store, threshold=0.0) == []


def test_judge_retries_empty_answers(store):
    add(store, "a.py", "python", "def a(x):\n    return x\n\ndef b(x):\n    return x\n")

    class Flaky(FakeLLM):
        def complete(self, system, user, *, max_tokens=1024):
            if len(self.calls) < 2:
                self.calls.append(system)
                return ""
            return super().complete(system, user, max_tokens=max_tokens)

    llm = Flaky({frozenset({"a", "b"}): {"verdict": "identical", "keep": "A", "reason": "x"}})
    assert judge_pair(llm, _pair(store)).verdict == IDENTICAL


def test_describe_retries_short_answers(store):
    add(store, "a.py", "python", "def a(x):\n    return x + 1\n")

    class Terse(FakeLLM):
        def complete(self, system, user, *, max_tokens=1024):
            self.calls.append(system)
            return "Accepts" if len(self.calls) < 3 else "Adds one to the given number."

    assert describe_functions(store, Terse()).described == 1
    assert store.find()[0].description == "Adds one to the given number."


def test_decisions_judge_maps_choices_and_asks_chat_for_fused_code(monkeypatch):
    from fakes import FakeLLM
    from midhra.decisions import DecisionsJudge, is_decisions_model
    from midhra.index import Pair
    from midhra.judge import judge_pair
    from midhra.llm import LLMSettings
    from midhra.models import FunctionRecord

    assert is_decisions_model("google/gemini-decision-2")
    assert is_decisions_model("liquid/d1.3-ultra")
    assert not is_decisions_model("liquid/lfm-2.5-24b-a2b")
    assert not is_decisions_model("qwen/qwen4-35b-a3b")

    def rec(name):
        return FunctionRecord(id=name, name=name, qualified_name=name, kind="function",
                              language="python", path="m.py", start_line=1, end_line=2,
                              start_byte=0, end_byte=10, signature=f"def {name}(x):",
                              code=f"def {name}(x):\n    return x + 1\n", parent=None,
                              content_hash=name, body_hash="b")

    pair = Pair(rec("a"), rec("b"), 0.99, "embedding")
    judge = DecisionsJudge(LLMSettings(model="google/gemini-decision-2", api_key="k"),
                           chat=FakeLLM({frozenset({"a", "b"}): {
                               "verdict": "fusable", "keep": "B", "reason": "r",
                               "fused_code": "def b(x, y=0):\n    return x + 1 + y\n"}}))
    answers = {"verdict": {"type": "choice", "choice": "identical",
                           "probabilities": {"identical": 0.9}},
               "keep": {"type": "choice", "choice": "B"}}
    sent = []

    def decide(state, questions):
        sent.append((state, questions))
        return answers

    monkeypatch.setattr(judge, "decide", decide)
    j = judge_pair(judge, pair)
    assert (j.verdict, j.keep.name, j.remove.name) == ("identical", "b", "a")
    assert "p=0.90" in j.reason
    assert set(sent[0][1]) == {"verdict", "keep"}
    assert "return x + 1" in sent[0][0]["function_A"]["code"]

    answers["verdict"] = {"type": "choice", "choice": "fusable"}
    j = judge_pair(judge, pair)
    assert j.verdict == "fusable" and "y=0" in j.fused_code

    answers["verdict"] = {"type": "refusal"}
    j = judge_pair(judge, pair)
    assert j.verdict == "different" and j.error


def test_local_decisions_judge_batches_pairs(monkeypatch):
    from midhra.decisions import QUESTIONS, LocalDecisionsJudge
    from midhra.index import Pair
    from midhra.judge import judge_pairs
    from midhra.models import FunctionRecord

    def rec(name):
        return FunctionRecord(id=name, name=name, qualified_name=name, kind="function",
                              language="python", path="m.py", start_line=1, end_line=2,
                              start_byte=0, end_byte=10, signature=f"def {name}(x):",
                              code=f"def {name}(x):\n    return x + 1\n", parent=None,
                              content_hash=name, body_hash="b")

    class FakeModel:
        def __init__(self):
            self.batches = []

        def system_one_batch(self, items):
            self.batches.append(len(items))
            assert all(q is QUESTIONS for _, q in items)
            return [{"answers": {"verdict": {"type": "choice", "choice": "identical"},
                                 "keep": {"type": "choice", "choice": "B"}},
                     "usage": {"input_tokens": 10}} for _ in items]

        def system_one(self, state, questions):
            return {"answers": {"verdict": {"type": "choice", "choice": "different"}}}

    judge = LocalDecisionsJudge("LiquidAI/d1-3B", batch_size=2)
    judge._model = FakeModel()
    pairs = [Pair(rec(f"a{i}"), rec(f"b{i}"), 0.99, "embedding") for i in range(5)]
    out = judge_pairs(judge, pairs)
    assert judge._model.batches == [2, 2, 1]
    assert [j.verdict for j in out] == ["identical"] * 5
    assert out[0].keep.name == "b0"
    assert judge.usage["calls"] == 5 and judge.usage["prompt_tokens"] == 50
    assert judge.decide({}, QUESTIONS)["verdict"]["choice"] == "different"


def test_judge_lanes_share_pairs_and_retry_on_next_lane():
    from midhra.decisions import JudgeLanes
    from midhra.index import Pair
    from midhra.judge import judge_pairs
    from midhra.judge import Judgment

    class Lane:
        def __init__(self, name, fail=False):
            self.name, self.fail, self.seen = name, fail, []
            self.usage = {"calls": 0, "cost": 0.0}
            self.notes = [f"{name} note"]

        def judge(self, pair):
            self.seen.append(pair)
            self.usage["calls"] += 1
            self.usage["cost"] += 0.5
            if self.fail:
                return Judgment(pair, "different", pair.a, pair.b, "", None, error="429")
            return Judgment(pair, "identical", pair.a, pair.b, self.name)

    good, bad = Lane("good"), Lane("bad", fail=True)
    lanes = JudgeLanes([good, bad])
    pairs = [Pair(object(), object(), 0.9, "embedding") for _ in range(4)]
    out = judge_pairs(lanes, pairs, workers=1)
    assert all(j.verdict == "identical" and not j.error for j in out)
    assert len(bad.seen) >= 2 and len(good.seen) >= 4
    assert lanes.usage["calls"] == len(good.seen) + len(bad.seen)
    assert lanes.notes == ["good note", "bad note"]
