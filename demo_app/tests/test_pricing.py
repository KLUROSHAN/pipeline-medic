import pytest

from demo_app.shop.pricing import add_tax, apply_discount


def test_apply_discount():
    assert apply_discount(100, 10) == 90.0


def test_discount_must_be_a_percentage():
    with pytest.raises(ValueError):
        apply_discount(100, 150)


def test_add_tax():
    assert add_tax(100) == 118.0
