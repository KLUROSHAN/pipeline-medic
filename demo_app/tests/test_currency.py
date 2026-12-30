from demo_app.shop.currency import convert, fetch_rate


class FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {"rates": {"INR": 84.0}}


class FakeSession:
    def get(self, url, timeout):
        return FakeResponse()


def test_fetch_rate_reads_the_service_reply():
    assert fetch_rate("USD", "INR", session=FakeSession()) == 84.0


def test_convert():
    assert convert(10, 84.0) == 840.0
