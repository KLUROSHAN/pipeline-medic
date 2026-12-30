"""Price calculations."""


def apply_discount(price: float, percent: float) -> float:
    """Return the price after taking off a discount, for example 10 for 10%."""
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return round(price * (1 - percent / 100), 2)


def add_tax(price: float, rate: float = 0.18) -> float:
    """Return the price with tax added."""
    return round(price * (1 + rate), 2)
