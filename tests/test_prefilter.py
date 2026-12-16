from midhra.models import FunctionRecord
from midhra.prefilter import prefilter_reason, shape_similarity, tokens


def fn(name, code, body_hash=None):
    return FunctionRecord(id=name, name=name, qualified_name=name, kind="function",
                          language="python", path="m.py", start_line=1, end_line=5,
                          start_byte=0, end_byte=len(code), signature=code.splitlines()[0],
                          code=code, parent=None, content_hash=name, body_hash=body_hash or name)


TOTAL = '''def total(items):
    """Sum the prices."""
    result = 0
    for item in items:  # every item
        result += item.price * item.qty
    return result
'''
RENAMED = '''def order_sum(rows):
    acc = 0
    for row in rows:
        acc += row.price * row.qty
    return acc
'''
OTHER = '''def render(request, template):
    context = {"user": request.user}
    with open(template) as fh:
        return fh.read().format(**context)
'''


def test_renamed_copies_score_high_and_unrelated_code_low():
    assert shape_similarity(fn("total", TOTAL), fn("order_sum", RENAMED)) > 0.9
    assert shape_similarity(fn("total", TOTAL), fn("render", OTHER)) < 0.5
    assert shape_similarity(fn("a", "def a(): pass", "h"), fn("b", "def b(): 1", "h")) == 1.0


def test_tokens_drop_comments_docstrings_and_own_name():
    toks = tokens(fn("total", TOTAL), abstract=True)
    assert "NAME" in toks and "total" not in toks
    assert "Sum" not in " ".join(toks) and "every" not in toks
    assert "v0" in toks and "price" in toks and "for" in toks and "return" in toks


def test_prefilter_reason_and_off_switch():
    a, b = fn("total", TOTAL), fn("render", OTHER)
    assert "too different" in prefilter_reason(a, b, 0.5)
    assert prefilter_reason(a, b, 0) is None
    assert prefilter_reason(a, fn("order_sum", RENAMED), 0.5) is None
