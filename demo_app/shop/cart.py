"""A shopping cart."""
from .pricing import add_tax, apply_discount


class Cart:
    def __init__(self):
        self.items = []

    def add(self, name: str, price: float, quantity: int = 1) -> None:
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        self.items.append((name, price, quantity))

    def subtotal(self) -> float
        def subtotal(self) -> float:
    return round(sum(price * quantity for _, price, quantity in self.items), 2)

    def total(self, discount_percent: float = 0) -> float:
        return add_tax(apply_discount(self.subtotal(), discount_percent))
