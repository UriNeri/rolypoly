import pytest
import requests

from rolypoly.commands.misc import get_external_data as gd


class FakeResponse:
    def __init__(self, payload=None, error=None):
        self.payload, self.error = payload, error

    def raise_for_status(self):
        if self.error:
            raise self.error

    def json(self):
        return self.payload


def test_source_order_pins_zenodo_before_nersc():
    assert gd.data_source_urls() == (gd.ZENODO_DATA_URL, gd.NERSC_DATA_URL)
    assert "/records/24709156/files/data.tar.gz" in gd.ZENODO_DATA_URL


def test_latest_url_goes_first_and_is_not_duplicated():
    latest = "https://zenodo.org/api/records/99/files/data.tar.gz/content"
    assert gd.data_source_urls(latest) == (latest, gd.ZENODO_DATA_URL, gd.NERSC_DATA_URL)
    assert gd.data_source_urls(gd.ZENODO_DATA_URL) == (gd.ZENODO_DATA_URL, gd.NERSC_DATA_URL)


def test_latest_url_resolved_through_concept_record(monkeypatch):
    seen = []
    record = {
        "id": 99,
        "metadata": {"version": "2030-01-01"},
        "files": [
            {"key": "data.tar.gz.sha256", "links": {"self": "https://x/sha"}},
            {"key": "data.tar.gz", "links": {"self": "https://x/data"}},
        ],
    }

    def fake_get(url, **kwargs):
        seen.append(url)
        return FakeResponse(record)

    monkeypatch.setattr(requests, "get", fake_get)
    assert gd.latest_zenodo_data_url() == "https://x/data"
    assert seen == [gd.ZENODO_LATEST_RECORD_API]
    assert gd.ZENODO_CONCEPT_ID in gd.ZENODO_LATEST_RECORD_API


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(error=requests.HTTPError("503")),
        FakeResponse({"files": []}),
        FakeResponse({"id": 1}),
    ],
)
def test_failed_lookup_returns_none_so_pinned_sources_are_used(monkeypatch, response):
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: response)
    assert gd.latest_zenodo_data_url() is None


def test_connection_error_returns_none(monkeypatch):
    def fail(url, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", fail)
    assert gd.latest_zenodo_data_url() is None
