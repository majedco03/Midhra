from shop.cart import cart_total, receipt
from shop.pricing import apply_discount, format_price
from shop.users import clean_email_address, display_name, normalize_email


def test_format_price():
    assert format_price(1234.5) == "$1,234.50"


def test_apply_discount():
    assert apply_discount(80, 25) == 60.0


def test_cart_total():
    assert cart_total([(10, 2), (5, 1)], pct=10) == 22.5


def test_receipt():
    assert receipt([(1000, 1), (234.5, 1)]) == "Total: $1,234.50"


def test_emails():
    assert normalize_email("  Ann@Example.COM ") == "ann@example.com"
    assert clean_email_address("Bob@Mail.org  ") == "bob@mail.org"


def test_display_name():
    assert display_name(" ann ", "lee") == "Ann Lee"
