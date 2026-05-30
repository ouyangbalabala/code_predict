"""Thin wrapper around langchain-openai's ChatOpenAI pointing at the configured
OpenAI-compatible endpoint (e.g. zchat / gemini-3-pro).

Set DEG_AGENT_TRUST_ENV=0 in .env to force the underlying httpx client to
ignore HTTP(S)_PROXY / ALL_PROXY env vars; useful if you are running inside a
sandbox or behind a misbehaving local proxy.
"""

from __future__ import annotations

import os
from functools import lru_cache

import httpx
from langchain_openai import ChatOpenAI

import config


def _trust_env() -> bool:
    raw = os.environ.get("DEG_AGENT_TRUST_ENV", "1").strip().lower()
    return raw not in {"0", "false", "no"}


@lru_cache(maxsize=4)
def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    """Return a (cached) ChatOpenAI client for the configured endpoint.

    Note: `temperature` is accepted for backwards compatibility but no longer
    forwarded to the API — GPT-5 series only accepts the default value, and
    the zchat reverse-proxy explicitly drops sampling params.
    """
    del temperature  # accepted but intentionally unused
    if not config.OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY missing — copy .env.example to .env and fill in your key."
        )
    http_client = httpx.Client(
        timeout=60,
        trust_env=_trust_env(),  # if False, ignore HTTPS_PROXY / ALL_PROXY env
    )
    return ChatOpenAI(
        model=config.LLM_MODEL,
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        timeout=60,
        http_client=http_client,
    )
