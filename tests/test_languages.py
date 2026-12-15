"""Each supported language: the right functions, with the right names and kinds."""

import pytest

from midhra.languages import LANGUAGES, parser_for, spec_for_path
from midhra.scanner import scan_source

EXPECTED = {
    "sample.py": {
        ("add", "function"),
        ("Cart.__init__", "constructor"),
        ("Cart.total", "method"),
        ("Cart.total.price", "function"),
        ("square", "function"),
    },
    "sample.js": {
        ("add", "function"),
        ("multiply", "function"),
        ("utils.negate", "function"),
        ("Cart.constructor", "constructor"),
        ("Cart.total", "method"),
        ("subtract", "function"),
    },
    "sample.ts": {
        ("add", "function"),
        ("Base.describe", "method"),
        ("double", "function"),
        ("Geometry.circleArea", "function"),
        ("overloaded", "function"),
    },
    "sample.tsx": {("Greeting", "function"), ("Button", "function")},
    "Sample.java": {
        ("Cart.Cart", "constructor"),
        ("Cart.total", "method"),
        ("Cart.Item.price", "method"),
    },
    "sample.go": {("Add", "function"), ("Cart.Total", "method"), ("Cart.Len", "method")},
    "sample.rs": {
        ("add", "function"),
        ("Cart.new", "method"),
        ("Cart.total", "method"),
        ("Shape.describe", "method"),
        ("util.negate", "function"),
    },
    "sample.c": {("add", "function"), ("greet", "function")},
    "sample.cpp": {
        ("shop.Cart.Cart", "constructor"),
        ("shop.Cart.total", "method"),
        ("shop.Cart.count", "method"),
        ("shop.add", "function"),
        ("ref", "function"),
    },
    "Sample.cs": {
        ("Shop.Cart.Cart", "constructor"),
        ("Shop.Cart.Total", "method"),
        ("Shop.Cart.Total.Helper", "function"),
        ("Shop.Cart.Count", "method"),
    },
    "sample.rb": {
        ("Shop.Cart.initialize", "constructor"),
        ("Shop.Cart.total", "method"),
        ("Shop.Cart.empty", "method"),
        ("add", "function"),
    },
    "sample.php": {
        ("Cart.__construct", "constructor"),
        ("Cart.total", "method"),
        ("add", "function"),
    },
    "sample.kt": {
        ("Cart.constructor", "constructor"),
        ("Cart.total", "method"),
        ("Registry.lookup", "method"),
        ("add", "function"),
    },
    "sample.swift": {
        ("Cart.init", "constructor"),
        ("Cart.total", "method"),
        ("Point.length", "method"),
        ("add", "function"),
    },
    "sample.scala": {("Shop.add", "method"), ("Cart.total", "method")},
}


def test_every_language_has_a_fixture():
    covered = {spec_for_path(name).name for name in EXPECTED}
    assert covered == {spec.name for spec in LANGUAGES}


@pytest.mark.parametrize("spec", LANGUAGES, ids=lambda s: s.name)
def test_grammar_loads(spec):
    assert parser_for(spec).parse(b"").root_node is not None


@pytest.mark.parametrize("filename", sorted(EXPECTED))
def test_extracts_functions(fixtures, filename):
    scan = scan_source((fixtures / filename).read_bytes(), spec_for_path(filename), filename)
    assert not scan.has_errors
    found = {(f.qualified_name, f.kind) for f in scan.functions}
    assert found == EXPECTED[filename]


@pytest.mark.parametrize("filename", sorted(EXPECTED))
def test_records_point_at_their_source(fixtures, filename):
    source = (fixtures / filename).read_bytes()
    scan = scan_source(source, spec_for_path(filename), filename)
    lines = source.decode().splitlines()
    for f in scan.functions:
        assert source[f.start_byte : f.end_byte].decode() == f.code
        assert f.code.splitlines()[0] in lines[f.start_line - 1]
        assert f.name in f.code
        assert f.signature and f.signature in f.code
        assert len(f.id) == 16
    assert len({f.id for f in scan.functions}) == len(scan.functions)
