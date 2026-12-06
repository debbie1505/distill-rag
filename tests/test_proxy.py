"""Proxy configuration: credentials from env vars only, passed through to transcript fetches."""

import pytest
from youtube_transcript_api.proxies import GenericProxyConfig, WebshareProxyConfig

from distill_rag import ingest as ingest_mod
from distill_rag.config import ConfigError, IngestConfig, load_config
from distill_rag.proxy import ProxyError, make_proxy_config
from distill_rag.sources import youtube
from distill_rag.store import DocumentStore
from test_pipeline import config_with, FakeAdapter

ENV = ("WEBSHARE_PROXY_USERNAME", "WEBSHARE_PROXY_PASSWORD", "DISTILL_PROXY_URL")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


def test_no_proxy_by_default():
    assert make_proxy_config(IngestConfig()) is None


def test_webshare_reads_credentials_from_env(monkeypatch):
    monkeypatch.setenv("WEBSHARE_PROXY_USERNAME", "user")
    monkeypatch.setenv("WEBSHARE_PROXY_PASSWORD", "secret")
    cfg = make_proxy_config(IngestConfig(proxy="webshare", proxy_locations=("us",)))
    assert isinstance(cfg, WebshareProxyConfig)
    assert "secret" in cfg.url and "us" in cfg.url  # rotating URL with a location filter


def test_missing_credentials_name_the_variables(monkeypatch):
    monkeypatch.setenv("WEBSHARE_PROXY_USERNAME", "user")
    with pytest.raises(ProxyError, match="WEBSHARE_PROXY_PASSWORD is not set"):
        make_proxy_config(IngestConfig(proxy="webshare"))


def test_generic_proxy_url(monkeypatch):
    monkeypatch.setenv("DISTILL_PROXY_URL", "http://u:p@proxy.example:8080")
    assert isinstance(make_proxy_config(IngestConfig(proxy="url")), GenericProxyConfig)


def test_unknown_proxy_type_rejected():
    with pytest.raises(ValueError):
        IngestConfig(proxy="tor")


@pytest.mark.parametrize("key", ["proxy_username", "proxy_password", "proxy_url"])
def test_credentials_in_config_file_are_refused(tmp_path, key):
    path = tmp_path / "kb.yaml"
    path.write_text(f"name: X\nsources:\n  - type: youtube\n    url: u\ningest:\n  proxy: webshare\n  {key}: oops\n")
    with pytest.raises(ConfigError, match="don't put proxy credentials"):
        load_config(path)


def test_proxy_settings_load_from_yaml(tmp_path):
    path = tmp_path / "kb.yaml"
    path.write_text("name: X\nsources:\n  - type: youtube\n    url: u\ningest:\n  proxy: webshare\n  proxy_locations: [US, ca]\n")
    cfg = load_config(path).ingest
    assert cfg.proxy == "webshare" and cfg.proxy_locations == ("us", "ca")


def test_ingest_passes_proxy_to_adapters(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_PROXY_URL", "http://u:p@proxy.example:8080")
    received = {}

    def factory(proxy=None):
        received["proxy"] = proxy
        return FakeAdapter(proxy)

    monkeypatch.setitem(ingest_mod.ADAPTERS, "fake", factory)
    cfg = config_with(["a"])
    cfg = type(cfg)(**{**cfg.__dict__, "ingest": IngestConfig(delay_seconds=0, proxy="url")})
    logs = []
    ingest_mod.ingest(cfg, DocumentStore(tmp_path), log=logs.append, sleep=lambda _: None)
    assert isinstance(received["proxy"], GenericProxyConfig)
    assert any("DISTILL_PROXY_URL" in line for line in logs)


def test_missing_proxy_credentials_stop_before_any_request(tmp_path, monkeypatch):
    called = []
    monkeypatch.setitem(ingest_mod.ADAPTERS, "fake", lambda proxy=None: called.append(1))
    cfg = config_with(["a"])
    cfg = type(cfg)(**{**cfg.__dict__, "ingest": IngestConfig(proxy="webshare")})
    with pytest.raises(ProxyError):
        ingest_mod.ingest(cfg, DocumentStore(tmp_path), log=lambda _: None, sleep=lambda _: None)
    assert called == []


def test_youtube_adapter_gives_proxy_to_transcript_client(monkeypatch):
    seen = {}
    monkeypatch.setattr(youtube, "YouTubeTranscriptApi",
                        lambda proxy_config=None, http_client=None: seen.update(p=proxy_config, http=http_client))
    marker = object()
    youtube.YouTubeAdapter(proxy=marker)
    assert seen["p"] is marker
    assert isinstance(seen["http"], youtube.TimeoutSession)  # never hang on a silent proxy
