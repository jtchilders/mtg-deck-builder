"""Tests for src.scryfall_client: typed results and batched collection lookup."""

from src import scryfall_client as sf


class _FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, get_handler=None, post_handler=None):
        self.headers = {}
        self._get_handler = get_handler
        self._post_handler = post_handler
        self.get_calls = []
        self.post_calls = []

    def get(self, url, **kwargs):
        self.get_calls.append((url, kwargs))
        return self._get_handler(url, **kwargs)

    def post(self, url, **kwargs):
        self.post_calls.append((url, kwargs))
        return self._post_handler(url, **kwargs)

    def close(self):
        pass


def _client(session):
    return sf.ScryfallClient(session=session)


def test_get_card_by_id_result_ok():
    session = _FakeSession(get_handler=lambda url, **kw: _FakeResponse(200, {"id": "abc", "name": "Test Bear"}))
    result = _client(session).get_card_by_id_result("abc")
    assert result.status == sf.STATUS_OK
    assert result.card["name"] == "Test Bear"


def test_get_card_by_id_result_not_found():
    session = _FakeSession(get_handler=lambda url, **kw: _FakeResponse(404, {"object": "error"}))
    result = _client(session).get_card_by_id_result("missing")
    assert result.status == sf.STATUS_NOT_FOUND
    assert result.card is None


def test_get_card_by_id_result_server_error():
    session = _FakeSession(get_handler=lambda url, **kw: _FakeResponse(500, {"object": "error"}))
    result = _client(session).get_card_by_id_result("boom")
    assert result.status == sf.STATUS_ERROR


def test_get_card_by_id_backwards_compatible():
    session = _FakeSession(get_handler=lambda url, **kw: _FakeResponse(200, {"id": "abc", "name": "Test Bear"}))
    assert _client(session).get_card_by_id("abc")["name"] == "Test Bear"

    session404 = _FakeSession(get_handler=lambda url, **kw: _FakeResponse(404, {}))
    assert _client(session404).get_card_by_id("missing") is None


def test_get_cards_by_ids_batches_and_maps_statuses():
    def post_handler(url, **kwargs):
        identifiers = kwargs["json"]["identifiers"]
        data = [{"id": ident["id"], "name": f"Card {ident['id']}"} for ident in identifiers if ident["id"] != "nope"]
        not_found = [{"id": ident["id"]} for ident in identifiers if ident["id"] == "nope"]
        return _FakeResponse(200, {"object": "list", "data": data, "not_found": not_found})

    session = _FakeSession(post_handler=post_handler)
    ids = [f"id{i}" for i in range(100)] + ["nope"]
    results = _client(session).get_cards_by_ids(ids)

    # 101 unique ids -> two batched POSTs of 75 and 26
    assert len(session.post_calls) == 2
    assert session.post_calls[0][0].endswith("/cards/collection")
    assert len(results) == 101
    assert results["id0"].status == sf.STATUS_OK
    assert results["id0"].card["name"] == "Card id0"
    assert results["nope"].status == sf.STATUS_NOT_FOUND


def test_get_cards_by_ids_marks_chunk_error_on_failure():
    session = _FakeSession(post_handler=lambda url, **kw: _FakeResponse(503, {"object": "error"}))
    results = _client(session).get_cards_by_ids(["a", "b"])
    assert results["a"].status == sf.STATUS_ERROR
    assert results["b"].status == sf.STATUS_ERROR


def test_batch_request_error_does_not_mark_cards_not_found():
    # A 400 is a request-level failure. It must NOT be attributed to the
    # individual cards, which would mark up to 75 valid cards as permanently
    # missing (and, in enrich_cards, as already completed).
    session = _FakeSession(post_handler=lambda url, **kw: _FakeResponse(400, {"object": "error"}))
    results = _client(session).get_cards_by_ids(["a", "b"])
    assert results["a"].status == sf.STATUS_ERROR
    assert results["b"].status == sf.STATUS_ERROR
