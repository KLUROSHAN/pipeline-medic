"""Currency conversion. The exchange rate comes from a web service."""
import requests

RATES_URL = "https://open.er-api.com/v6/latest/{base}"


def fetch_rate(base: str, target: str, session=None) -> float:
    """Ask the rate service how many units of `target` one unit of `base` buys."""
    http = session or requests
    response = http.get(RATES_URL.format(base=base), timeout=10)
    response.raise_for_status()
    return float(response.json()["rates"][target])


def convert(amount: float, rate: float) -> float:
    return round(amount * rate, 2)
