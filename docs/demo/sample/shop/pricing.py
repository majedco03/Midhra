def format_price(amount):
    """Format a number as dollars, e.g. 1234.5 -> $1,234.50."""
    return f"${amount:,.2f}"


def apply_discount(price, percent):
    """Take a percentage off a price, rounded to cents."""
    return round(price * (1 - percent / 100), 2)
