"""Local instruction-model client. Results are cached by transcript hash and prompt version."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import requests

from aim.nlp.schema import LLMSchemaError, PROMPT_VERSION, extraction_prompt, validate_extraction


class LLMConnectionError(RuntimeError):
    """The local model server is not reachable."""


def cache_size(cache_dir: Path, prompt_version: str = PROMPT_VERSION) -> int:
    """JSON files already stored for this prompt version."""
    folder = Path(cache_dir) / prompt_version
    if not folder.is_dir():
        return 0
    return sum(1 for path in folder.glob("*.json") if path.is_file())


def transcript_hash(content: str, prompt_version: str = PROMPT_VERSION) -> str:
    digest = hashlib.sha256()
    digest.update(prompt_version.encode())
    digest.update(b"\0")
    digest.update(content.encode())
    return digest.hexdigest()


def _strip_fence(text: str) -> str:
    body = text.strip()
    if body.startswith("```"):
        lines = body.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        body = "\n".join(lines).strip()
    return body


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        cache_dir: Path,
        prompt_version: str = PROMPT_VERSION,
        timeout_s: float = 120,
        session: requests.Session | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.cache_dir = Path(cache_dir) / prompt_version
        self.prompt_version = prompt_version
        self.timeout_s = timeout_s
        self.session = session or requests.Session()
        self.connection_failed = False

    def cache_path(self, content: str) -> Path:
        return self.cache_dir / f"{transcript_hash(content, self.prompt_version)}.json"

    def extract(self, content: str, prepared: str, qa: str, prior_summary: str) -> dict:
        path = self.cache_path(content)
        if path.exists():
            return validate_extraction(json.loads(path.read_text()))
        prompt = extraction_prompt(prepared, qa, prior_summary)
        cleaned = None
        error: LLMSchemaError | None = None
        for attempt in range(2):
            text = prompt if attempt == 0 else prompt + "\n\nYour previous reply did not match the schema. Return only the JSON object."
            try:
                cleaned = validate_extraction(self._complete(text))
                error = None
                break
            except LLMSchemaError as exc:
                error = exc
        if error is not None or cleaned is None:
            raise error or LLMSchemaError("empty extraction")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cleaned))
        return cleaned

    def _complete(self, prompt: str) -> dict:
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "Return only a JSON object that matches the requested schema."},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        try:
            response = self.session.post(url, json=body, timeout=self.timeout_s)
        except requests.RequestException as exc:
            self.connection_failed = True
            raise LLMConnectionError(
                f"Local model server is not reachable at {self.base_url}. "
                "Start an OpenAI-compatible server on this machine and set LLM_BASE_URL if needed."
            ) from exc
        if response.status_code >= 400:
            self.connection_failed = True
            raise LLMConnectionError(f"Local model server returned HTTP {response.status_code}")
        self.connection_failed = False
        try:
            message = response.json()["choices"][0]["message"]["content"]
            return json.loads(_strip_fence(message))
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMSchemaError("model response was not JSON") from exc
