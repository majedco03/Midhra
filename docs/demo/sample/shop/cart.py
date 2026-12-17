def money(value):
    text = "{:,.2f}".format(value)
    return "$" + text


def discounted_total(total, pct):
    factor = 1 - pct / 100
    result = total * factor
    return round(result, 2)


def cart_total(items, pct=0):
    subtotal = sum(price * qty for price, qty in items)
    return discounted_total(subtotal, pct)


def receipt(items, pct=0):
    return "Total: " + money(cart_total(items, pct))
