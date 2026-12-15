import functools


def add(a, b):
    # sum two numbers
    return a + b


class Cart:
    def __init__(self):
        self.items = []

    @property
    def total(self):
        def price(item):
            return item.price

        return sum(price(i) for i in self.items)


square = lambda x: x * x
