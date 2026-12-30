from demo_app.shop.cart import Cart


def test_cart_total_with_discount():
    cart = Cart()
    cart.add("pen", 10, 5)
    cart.add("book", 50)
    assert cart.subtotal() == 100
    assert cart.total(discount_percent=10) == 106.2
