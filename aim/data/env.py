"""Read secrets from the environment, then from the project .env file."""

from __future__ import annotations

import os
from pathlib import Path

from aim.config import PROJECT_ROOT


def read_env_file(path: Path | None = None) -> dict[str, str]:
    env_path = path or (PROJECT_ROOT / ".env")
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for line in env_path.read_text().splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        name, value = text.split("=", 1)
        values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def env_value(name: str, default: str | None = None, env_path: Path | None = None) -> str | None:
    """Process environment wins over `.env`."""
    current = os.environ.get(name, "").strip()
    if current:
        return current
    stored = read_env_file(env_path).get(name, "").strip()
    if stored:
        return stored
    return default


def fmp_api_key(env_path: Path | None = None) -> str | None:
    return env_value("FMP_API_KEY", env_path=env_path)
