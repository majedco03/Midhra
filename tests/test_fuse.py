import sys
import textwrap

import pytest

from midhra.fuse import MergeRefused, merge, plan_merge
from midhra.scanner import Scanner
from midhra.store import FunctionStore


def project(tmp_path, files):
    for path, code in files.items():
        p = tmp_path / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(code).lstrip("\n"))
    store = FunctionStore()
    Scanner(tmp_path, use_gitignore=False).scan(store)
    return store


def fn(store, qualified_name):
    (f,) = [f for f in store if f.qualified_name == qualified_name]
    return f


def read(tmp_path, path):
    return (tmp_path / path).read_text()


def test_same_file_python(tmp_path):
    store = project(tmp_path, {"m.py": """
        def slug(s):
            return "-".join(s.lower().split())


        def make_slug(value):
            return "-".join(value.lower().split())


        def title(s):
            return make_slug(s) + make_slug(s.upper())
        """})
    out = merge(tmp_path, store, fn(store, "slug"), fn(store, "make_slug"))
    assert out.merged, out.detail
    assert read(tmp_path, "m.py") == textwrap.dedent("""\
        def slug(s):
            return "-".join(s.lower().split())

        make_slug = slug


        def title(s):
            return slug(s) + slug(s.upper())
        """)


def test_cross_module_python_rewrites_imports(tmp_path):
    store = project(tmp_path, {
        "src/pkg/__init__.py": "",
        "src/pkg/text.py": """
            def slug(s):
                return "-".join(s.lower().split())
            """,
        "src/pkg/util.py": """
            def make_slug(value):
                return "-".join(value.lower().split())


            def other():
                return 1
            """,
        "src/pkg/app.py": """
            from pkg.util import make_slug, other
            from .util import make_slug as ms


            def run():
                return make_slug("A B"), ms("C"), other()
            """,
        "src/pkg/sub/deep.py": """
            from ..util import make_slug


            def go():
                return make_slug("x")
            """,
        "src/pkg/text_user.py": """
            from pkg.text import slug
            from pkg.util import make_slug


            def both():
                return slug("a") + make_slug("b")
            """,
    })
    out = merge(tmp_path, store, fn(store, "slug"), fn(store, "make_slug"))
    assert out.merged, out.detail
    assert "make_slug" not in read(tmp_path, "src/pkg/util.py")
    assert read(tmp_path, "src/pkg/app.py").startswith(
        "from pkg.util import other\nfrom pkg.text import slug\nfrom .text import slug as ms\n"
    )
    assert 'return slug("A B"), ms("C"), other()' in read(tmp_path, "src/pkg/app.py")
    assert read(tmp_path, "src/pkg/sub/deep.py").startswith("from ..text import slug\n")
    assert 'return slug("x")' in read(tmp_path, "src/pkg/sub/deep.py")
    user = read(tmp_path, "src/pkg/text_user.py")
    assert user.count("from pkg.text import slug") == 2  # duplicate import is harmless
    assert 'slug("a") + slug("b")' in user


def test_importing_into_the_keepers_own_module_drops_the_import(tmp_path):
    store = project(tmp_path, {
        "a.py": """
            from b import twice


            def double(x):
                return x * 2


            def use():
                return twice(3)
            """,
        "b.py": """
            def twice(x):
                return x * 2
            """,
    })
    assert merge(tmp_path, store, fn(store, "double"), fn(store, "twice")).merged
    assert read(tmp_path, "a.py").startswith("def double(x):")
    assert "return double(3)" in read(tmp_path, "a.py")
    assert read(tmp_path, "b.py") == ""


def test_fused_method_is_reindented(tmp_path):
    store = project(tmp_path, {"m.py": """
        class Cart:
            def total(self):
                return sum(i.price for i in self.items)

            def total_with_tax(self, rate):
                return sum(i.price for i in self.items) * (1 + rate)

            def report(self):
                return self.total_with_tax(0.1)
        """})
    fused = "def total(self, rate=0.0):\n    return sum(i.price for i in self.items) * (1 + rate)"
    out = merge(tmp_path, store, fn(store, "Cart.total"), fn(store, "Cart.total_with_tax"), fused)
    assert out.merged, out.detail
    assert read(tmp_path, "m.py") == textwrap.dedent("""\
        class Cart:
            def total(self, rate=0.0):
                return sum(i.price for i in self.items) * (1 + rate)

            total_with_tax = total

            def report(self):
                return self.total(0.1)
        """)


def test_go_same_package_across_files(tmp_path):
    store = project(tmp_path, {
        "pkg/a.go": """
            package pkg

            func Sum(xs []int) int {
            	t := 0
            	for _, x := range xs {
            		t += x
            	}
            	return t
            }
            """,
        "pkg/b.go": """
            package pkg

            func Total(xs []int) int {
            	t := 0
            	for _, x := range xs {
            		t += x
            	}
            	return t
            }

            func Use() int { return Total([]int{1}) }
            """,
        "main.go": """
            package main

            import "x/pkg"

            func main() { pkg.Total(nil) }
            """,
    })
    assert merge(tmp_path, store, fn(store, "Sum"), fn(store, "Total")).merged
    assert "func Use() int { return Sum([]int{1}) }" in read(tmp_path, "pkg/b.go")
    assert "pkg.Sum(nil)" in read(tmp_path, "main.go")


def test_refuses_ambiguous_names(tmp_path):
    store = project(tmp_path, {
        "a.py": "def keep(x):\n    return x\n\n\ndef helper(x):\n    return x\n",
        "b.py": "class B:\n    def helper(self, x):\n        return x\n",
    })
    with pytest.raises(MergeRefused, match="also named 'helper'"):
        plan_merge(tmp_path, store, fn(store, "keep"), fn(store, "helper"))


def test_refuses_cross_module_outside_python(tmp_path):
    store = project(tmp_path, {
        "a.js": "export function add(a, b) { return a + b; }\n",
        "b.js": "export function plus(a, b) { return a + b; }\n",
    })
    with pytest.raises(MergeRefused, match="not supported yet"):
        plan_merge(tmp_path, store, fn(store, "add"), fn(store, "plus"))


def test_refuses_module_attribute_access(tmp_path):
    store = project(tmp_path, {
        "a.py": "def add(a, b):\n    return a + b\n",
        "b.py": "def plus(a, b):\n    return a + b\n",
        "c.py": "import b\n\n\ndef f():\n    return b.plus(1, 2)\n",
    })
    with pytest.raises(MergeRefused, match="module attribute"):
        plan_merge(tmp_path, store, fn(store, "add"), fn(store, "plus"))


def test_refuses_js_shorthand_keys(tmp_path):
    store = project(tmp_path, {"a.js": """
        function add(a, b) { return a + b; }
        function plus(a, b) { return a + b; }
        module.exports = { add, plus };
        """})
    with pytest.raises(MergeRefused, match="shorthand"):
        plan_merge(tmp_path, store, fn(store, "add"), fn(store, "plus"))


def test_refuses_stale_store(tmp_path):
    store = project(tmp_path, {"a.py": "def a():\n    return 1\n\n\ndef b():\n    return 1\n"})
    (tmp_path / "a.py").write_text("# edited\n" + read(tmp_path, "a.py"))
    out = merge(tmp_path, store, fn(store, "a"), fn(store, "b"))
    assert (out.merged, out.outcome) == (False, "refused")


def test_failing_tests_roll_everything_back(tmp_path):
    files = {
        "a.py": "def a():\n    return 1\n\n\ndef b():\n    return 2\n\n\ndef c():\n    return b()\n",
        "check.py": "import a\nassert a.c() == 2\n",
    }
    store = project(tmp_path, files)
    before = read(tmp_path, "a.py")
    out = merge(tmp_path, store, fn(store, "a"), fn(store, "b"),
                test_command=f"{sys.executable} check.py")
    assert out.outcome == "tests-failed"
    assert "AssertionError" in out.detail
    assert read(tmp_path, "a.py") == before


def test_passing_tests_keep_the_merge(tmp_path):
    store = project(tmp_path, {
        "a.py": "def a():\n    return 1\n\n\ndef b():\n    return 1\n\n\ndef c():\n    return b()\n",
        "check.py": "import a\nassert a.c() == 1\n",
    })
    out = merge(tmp_path, store, fn(store, "a"), fn(store, "b"),
                test_command=f"{sys.executable} check.py")
    assert out.merged, out.detail
    assert "def b" not in read(tmp_path, "a.py")


def test_broken_fused_code_is_rolled_back(tmp_path):
    store = project(tmp_path, {"a.py": "def a():\n    return 1\n\n\ndef b():\n    return 1\n"})
    before = read(tmp_path, "a.py")
    out = merge(tmp_path, store, fn(store, "a"), fn(store, "b"), "def a(:\n    return (")
    assert out.outcome == "syntax-error"
    assert read(tmp_path, "a.py") == before


def test_cross_module_adds_import_where_removed_was_used_locally(tmp_path):
    store = project(tmp_path, {
        "a.py": "def slug(s):\n    return s.lower()\n",
        "b.py": '"""Helpers."""\nimport os\n\n\ndef low(s):\n    return s.lower()\n\n\n'
                'def use():\n    return low(os.sep)\n',
        "pkg/__init__.py": "",
        "pkg/x.py": "def one():\n    return 1\n",
        "pkg/y.py": "def uno():\n    return 1\n\n\ndef use():\n    return uno()\n",
    })
    assert merge(tmp_path, store, fn(store, "slug"), fn(store, "low")).merged
    assert read(tmp_path, "b.py") == (
        '"""Helpers."""\nimport os\nfrom a import slug\n\n\ndef use():\n    return slug(os.sep)\n'
    )
    assert merge(tmp_path, store := project(tmp_path, {}), fn(store, "one"), fn(store, "uno")).merged
    assert read(tmp_path, "pkg/y.py").startswith("from .x import one\n\ndef use():\n    return one()")


def _old_refuses_methods_of_different_classes_in_one_file(tmp_path):
    store = project(tmp_path, {"m.py": """
        class A:
            def ok(self):
                return 1


        class B:
            def fine(self):
                return 1
        """})
    with pytest.raises(MergeRefused, match="different scopes"):
        plan_merge(tmp_path, store, fn(store, "A.ok"), fn(store, "B.fine"))


def test_methods_of_different_classes_share_one_body(tmp_path):
    files = {
        "shop/__init__.py": "",
        "shop/cart.py": """
            class Cart:
                @property
                def total(self):
                    # sum of prices
                    total = 0
                    for i in self.items:
                        total += i.price
                    return total


            def unrelated():
                return 1
            """,
        "shop/order.py": """
            class Order:
                @property
                def total(self):
                    total = 0
                    for item in self.items:
                        if item:
                            total += item.price
                    return total

                def count(self, *, paid=False):
                    return len(self.items)
            """,
        "check.py": """
            from shop.cart import Cart
            from shop.order import Order


            class I:
                price = 2


            c, o = Cart(), Order()
            c.items = o.items = [I(), I()]
            assert c.total == o.total == 4
            """,
    }
    store = project(tmp_path, files)
    out = merge(tmp_path, store, fn(store, "Cart.total"), fn(store, "Order.total"),
                test_command=f"{sys.executable} check.py")
    assert out.merged, out.detail
    cart = read(tmp_path, "shop/cart.py")
    assert "    @property\n    def total(self):\n        return _shared_total(self)\n" in cart
    assert "\n\n\ndef _shared_total(self):\n    # sum of prices\n" in cart
    assert cart.index("def _shared_total") < cart.index("def unrelated")
    order = read(tmp_path, "shop/order.py")
    # Imported at call time, so the two modules can still import each other.
    assert order.startswith("class Order:\n")
    assert ("    def total(self):\n        from .cart import _shared_total\n"
            "        return _shared_total(self)\n") in order

    # The two wrappers are delegations now, so they are never paired again.
    store = project(tmp_path, {})
    assert fn(store, "Cart.total").extra.get("trivial")
    assert fn(store, "Order.total").extra.get("trivial")


def test_shared_body_refuses_mismatched_parameters(tmp_path):
    store = project(tmp_path, {"m.py": """
        class C:
            def go(self, x, *, fast):
                return x


        class D:
            def go(self, x, y):
                return x
        """})
    with pytest.raises(MergeRefused, match="differently shaped"):
        plan_merge(tmp_path, store, fn(store, "C.go"), fn(store, "D.go"))


def test_shared_body_keeps_zero_argument_super_working(tmp_path):
    files = {
        "m.py": """
            class Base:
                def run(self, x):
                    return x * 10


            class A(Base):
                def run(self, x):
                    total = super().run(x)
                    total += 1
                    if __class__ is not A:
                        total = -1
                    return total


            class B(Base):
                def run(self, x):
                    total = super().run(x)
                    total += 1
                    if __class__ is not A:
                        total = -1
                    return total


            class A2(A):
                def run(self, x):
                    return super().run(x) * 2
            """,
        "check.py": """
            from m import A, A2, B
            assert A().run(2) == 21
            assert B().run(2) == -1
            assert A2().run(2) == 42
            """,
    }
    store = project(tmp_path, files)
    out = merge(tmp_path, store, fn(store, "A.run"), fn(store, "B.run"),
                test_command=f"{sys.executable} check.py")
    assert out.merged, out.detail
    code = read(tmp_path, "m.py")
    assert "def _shared_run(__class__, self, x):" in code
    assert "super(__class__, self).run(x)" in code
    assert code.count("return _shared_run(__class__, self, x)") == 2


def test_shared_body_survives_an_import_cycle(tmp_path):
    # cart imports order at load time; a top-level import of the helper back
    # into order would close the cycle and break the program on import.
    files = {
        "shop/__init__.py": "",
        "shop/cart.py": """
            from shop.order import TAX


            class Cart:
                def total(self):
                    total = 0
                    for i in self.items:
                        if i:
                            total += i.price
                    return total * TAX
            """,
        "shop/order.py": """
            TAX = 2


            class Order:
                def total(self):
                    total = 0
                    for i in self.items:
                        if i:
                            total += i.price
                    return total * TAX
            """,
        "check.py": """
            from shop.order import Order
            from shop.cart import Cart


            class I:
                price = 3


            c, o = Cart(), Order()
            c.items = o.items = [I()]
            assert c.total() == o.total() == 6
            """,
    }
    store = project(tmp_path, files)
    out = merge(tmp_path, store, fn(store, "Cart.total"), fn(store, "Order.total"),
                test_command=f"{sys.executable} check.py")
    assert out.merged, out.detail


def test_refuses_to_rename_a_function_looked_up_by_name(tmp_path):
    store = project(tmp_path, {"flags.py": """
        class Features:
            def supports_shift(self):
                return self.version >= (18, 0) and not self.legacy

            def supports_shift_v2(self):
                return self.version >= (18, 0) and not self.legacy


        def check(f):
            return getattr(f, "supports_shift_v2")()
        """})
    with pytest.raises(MergeRefused, match="string"):
        plan_merge(tmp_path, store, fn(store, "Features.supports_shift"),
                   fn(store, "Features.supports_shift_v2"))


def test_shared_body_refuses_bodies_too_short_to_save_lines(tmp_path):
    store = project(tmp_path, {"m.py": """
        class A:
            def path(self):
                return self.root + "/" + self.name


        class B:
            def path(self):
                return self.root + "/" + self.name
        """})
    with pytest.raises(MergeRefused, match="too short"):
        plan_merge(tmp_path, store, fn(store, "A.path"), fn(store, "B.path"))


def test_same_class_name_in_two_modules_shares_one_body(tmp_path):
    body = """
        class Operations:
            def convert(self, value):
                if value is None:
                    return None
                text = str(value).strip()
                parts = text.split("-")
                return "".join(parts)
        """
    files = {
        "backends/__init__.py": "",
        "backends/sqlite.py": body,
        "backends/postgres.py": body,
        "check.py": """
            from backends.postgres import Operations as P
            from backends.sqlite import Operations as S
            assert P().convert(" a-b ") == S().convert("a-b") == "ab"
            """,
    }
    store = project(tmp_path, files)
    keep = next(f for f in store if f.path == "backends/sqlite.py" and f.name == "convert")
    remove = next(f for f in store if f.path == "backends/postgres.py" and f.name == "convert")
    out = merge(tmp_path, store, keep, remove, test_command=f"{sys.executable} check.py")
    assert out.merged, out.detail
    assert "both methods now call" in out.detail


def test_a_group_of_identical_methods_shares_one_helper(tmp_path):
    from fakes import FakeLLM, fake_embedder
    from midhra.agent import fix
    from midhra.index import VectorIndex

    method = """
        class {name}:
            def render(self, rows):
                out = []
                for row in rows:
                    if row is not None:
                        out.append(str(row).strip())
                return ", ".join(out)
        """
    files = {"pkg/__init__.py": ""}
    for name in ("Alpha", "Beta", "Gamma"):
        files[f"pkg/{name.lower()}.py"] = method.format(name=name)
    files["check.py"] = """
        from pkg.alpha import Alpha
        from pkg.beta import Beta
        from pkg.gamma import Gamma
        for cls in (Alpha, Beta, Gamma):
            assert cls().render([" a", None, 2]) == "a, 2"
        """
    store = project(tmp_path, files)
    same = {"verdict": "identical", "keep": "A", "reason": "same"}
    llm = FakeLLM({frozenset({"render"}): same})
    index = VectorIndex(tmp_path / "chroma", embedder=fake_embedder)
    scanner = Scanner(tmp_path, use_gitignore=False)
    report = fix(tmp_path, store, index, llm, scanner, threshold=0.75,
                 test_command=f"{sys.executable} check.py", test_batch=5)
    assert report.merged >= 2, [(e.outcome, e.detail) for e in report.events]
    helpers = [f for f in store if f.name.startswith("_shared_render")]
    assert len(helpers) == 1
    for name in ("alpha", "beta", "gamma"):
        assert f"{helpers[0].name}(self, rows)" in read(tmp_path, f"pkg/{name}.py")


def test_a_removed_method_stays_reachable_by_name(tmp_path):
    files = {
        "cmds.py": """
            class Commands:
                def completions_code(self):
                    words = ["add", "drop"]
                    words.sort()
                    return words

                def completions_ask(self):
                    words = ["add", "drop"]
                    words.sort()
                    return words

                def complete(self, cmd):
                    return getattr(self, f"completions_{cmd}")()
            """,
        "check.py": """
            from cmds import Commands
            assert Commands().complete("ask") == ["add", "drop"]
            assert Commands().complete("code") == ["add", "drop"]
            """,
    }
    store = project(tmp_path, files)
    out = merge(tmp_path, store, fn(store, "Commands.completions_code"),
                fn(store, "Commands.completions_ask"),
                test_command=f"{sys.executable} check.py")
    assert out.merged, out.detail
    assert "alias" in out.detail
    code = read(tmp_path, "cmds.py")
    assert code.count("def completions_") == 1
    assert "        return words\n\n    completions_ask = completions_code\n\n    def complete" in code


def test_coincidental_flags_are_not_merged():
    from midhra.fuse import _coincidental
    from midhra.models import FunctionRecord

    def meth(name, sig, body):
        code = f"{sig}\n    {body}\n"
        return FunctionRecord(id=name, name=name, qualified_name=f"Features.{name}",
                              kind="method", language="python", path="f.py", start_line=1,
                              end_line=3, start_byte=0, end_byte=len(code), signature=sig,
                              code="    @cached_property\n" + code, parent="Features",
                              content_hash=name, body_hash="b")

    flag_a = meth("supports_transactions", "def supports_transactions(self):",
                  "return self.connection.features.x")
    flag_b = meth("can_introspect_foreign_keys", "def can_introspect_foreign_keys(self):",
                  "return self.connection.features.x")
    assert _coincidental(flag_a, flag_b)
    # Same name, private helpers, real parameters or longer bodies may still merge.
    assert not _coincidental(flag_a, meth("supports_transactions",
                                          "def supports_transactions(self):", "return 1"))
    assert not _coincidental(flag_a, meth("_flag", "def _flag(self):", "return 1"))
    assert not _coincidental(meth("add", "def add(self, a, b):", "return a + b"),
                             meth("plus", "def plus(self, a, b):", "return a + b"))
