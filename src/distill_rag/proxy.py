"""Proxy support for transcript downloads.

YouTube blocks an IP that fetches many transcripts (here, after ~24 in a few
minutes, for hours). A rotating residential proxy sends each request from a
different home IP, so the block doesn't stick.

Only transcript requests go through the proxy. Listing a channel or a search
is one cheap request that hasn't been blocked, and residential proxies bill
by bandwidth, so it stays on your own connection.

Credentials are read from environment variables, never from the config file,
so they can't end up in git:
    webshare:  WEBSHARE_PROXY_USERNAME, WEBSHARE_PROXY_PASSWORD
    url:       DISTILL_PROXY_URL   e.g. http://user:pass@host:port
"""

from __future__ import annotations

import os

from youtube_transcript_api.proxies import GenericProxyConfig, ProxyConfig, WebshareProxyConfig

from .config import IngestConfig

PROXY_TYPES = ("none", "webshare", "url")


class ProxyError(RuntimeError):
    """A proxy is configured but its credentials are missing."""


def _require_env(*names: str) -> list[str]:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise ProxyError(
            f"proxy is set in the config, but {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} "
            "not set. Add them to ~/.zshrc (see README), or set `proxy: none`."
        )
    return [os.environ[n] for n in names]


def make_proxy_config(cfg: IngestConfig) -> ProxyConfig | None:
    if cfg.proxy == "none":
        return None
    if cfg.proxy == "webshare":
        username, password = _require_env("WEBSHARE_PROXY_USERNAME", "WEBSHARE_PROXY_PASSWORD")
        return WebshareProxyConfig(
            proxy_username=username,
            proxy_password=password,
            filter_ip_locations=list(cfg.proxy_locations) or None,
        )
    if cfg.proxy == "url":
        (url,) = _require_env("DISTILL_PROXY_URL")
        return GenericProxyConfig(http_url=url, https_url=url)
    raise ProxyError(f"unknown proxy type {cfg.proxy!r}")


def describe(cfg: IngestConfig) -> str:
    if cfg.proxy == "webshare":
        where = f" (exit IPs in: {', '.join(cfg.proxy_locations)})" if cfg.proxy_locations else ""
        return f"Webshare rotating residential proxy{where}"
    if cfg.proxy == "url":
        return "proxy from DISTILL_PROXY_URL"
    return "no proxy"
