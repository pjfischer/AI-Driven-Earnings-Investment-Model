"""Download and score a few dozen names at a time.

The instruction-model cache is the checkpoint. A name is settled once every
stored transcript has a cache file, or once scoring was attempted and some
calls still failed the schema. Training stays off until the configured number
of transcripts are cached. A second process refuses to start while the pid
file belongs to a live process.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from aim.data.env import env_value
from aim.data.loader import data_root, update_all
from aim.data.store import read_table, replace_symbols, upsert, write_table
from aim.data.universe import Universe
from aim.nlp.llm import LLMClient, LLMConnectionError, cache_size, transcript_hash
from aim.nlp.schema import PROMPT_VERSION
from aim.nlp.score import score_calls
from aim.nlp.segment import parse_frame
from aim.nlp.sentiment import FinBERTScorer

log = logging.getLogger(__name__)


def min_cached_calls(cfg) -> int:
    try:
        return int(cfg.batch.min_cached_calls)
    except AttributeError:
        return 2000


def batch_size(cfg, override: int = 0) -> int:
    if override and override > 0:
        return int(override)
    try:
        return int(cfg.batch.size)
    except AttributeError:
        return 36


def prompt_version(cfg) -> str:
    return str(getattr(cfg.nlp, "prompt_version", "") or PROMPT_VERSION)


def cached_calls(root: Path, version: str) -> int:
    return cache_size(root / "nlp" / "cache", version)


def training_ready(root: Path, cfg) -> bool:
    return cached_calls(root, prompt_version(cfg)) >= min_cached_calls(cfg)


def pending_symbols(tickers: list[str], excluded: set[str], settled: set[str], size: int) -> list[str]:
    """Next names in constituent order that have not been screened out or finished."""
    chosen = []
    for ticker in tickers:
        if ticker in excluded or ticker in settled:
            continue
        chosen.append(ticker)
        if len(chosen) >= size:
            break
    return chosen


def settled_symbols(root: Path) -> set[str]:
    frame = read_table(root / "state" / "settled.parquet")
    if frame.empty or "symbol" not in frame.columns:
        return set()
    return set(frame["symbol"].astype(str))


def excluded_symbols(root: Path) -> set[str]:
    frame = read_table(root / "universe" / "exclusions.parquet")
    if frame.empty or "ticker" not in frame.columns:
        return set()
    return set(frame["ticker"].astype(str))


def forget_incomplete(root: Path) -> int:
    """Put schema-failed names back on the queue."""
    path = root / "state" / "settled.parquet"
    frame = read_table(path)
    if frame.empty or "reason" not in frame.columns:
        return 0
    dropped = int((frame["reason"] == "incomplete").sum())
    write_table(path, frame.loc[frame["reason"] != "incomplete"].reset_index(drop=True))
    return dropped


def settle_processed(root: Path, processed: list[str], version: str) -> dict[str, list[str]]:
    """Mark names with no transcript, a full cache, or a finished but incomplete score."""
    groups = {"no_transcript": [], "cached": [], "incomplete": []}
    if not processed:
        return groups
    raw = read_table(root / "transcripts" / "raw.parquet")
    for symbol in processed:
        name = str(symbol)
        if raw.empty or "symbol" not in raw.columns or "content" not in raw.columns:
            group = pd.DataFrame()
        else:
            group = raw.loc[raw["symbol"].astype(str) == name]
        if group.empty:
            groups["no_transcript"].append(name)
        elif _all_cached(group["content"].astype(str).tolist(), root / "nlp" / "cache", version):
            groups["cached"].append(name)
        else:
            groups["incomplete"].append(name)
    for reason, symbols in groups.items():
        _remember(root, symbols, reason)
    return groups


def _remember(root: Path, symbols: list[str], reason: str) -> None:
    if not symbols:
        return
    rows = pd.DataFrame({"symbol": symbols, "reason": reason})
    upsert(root / "state" / "settled.parquet", rows, ["symbol"])


def _all_cached(contents: list[str], cache_dir: Path, version: str) -> bool:
    if not contents:
        return False
    for content in contents:
        path = cache_dir / version / f"{transcript_hash(content, version)}.json"
        if not path.is_file():
            return False
    return True


class BatchLock:
    """One batch process at a time. A dead pid does not block the next start."""

    def __init__(self, root: Path):
        self.path = root / "state" / "batch.pid"
        self._held = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            pid = _read_pid(self.path)
            if pid and pid != os.getpid() and _alive(pid):
                raise RuntimeError(f"A batch is already running as pid {pid}. Leave that process running.")
        self.path.write_text(str(os.getpid()))
        self._held = True

    def release(self) -> None:
        if self._held and self.path.exists() and _read_pid(self.path) == os.getpid():
            self.path.unlink()
        self._held = False


def _read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def run_batches(
    cfg,
    client,
    until_cached: int = 0,
    max_batches: int = 1,
    size: int = 0,
    retry_incomplete: bool = False,
) -> dict:
    """Download, parse, and score the next names.

    ``until_cached`` above zero keeps going until that many transcripts are
    cached, the universe is finished, or FMP stops the download. ``max_batches``
    limits a single click. Passing ``until_cached`` does not train the model.
    """
    root = data_root(cfg)
    version = prompt_version(cfg)
    width = batch_size(cfg, size)
    goal = int(until_cached or 0)
    lock = BatchLock(root)
    lock.acquire()
    scorer = None
    llm = None
    completed = 0
    stopped = False
    try:
        if retry_incomplete:
            released = forget_incomplete(root)
            log.info("returned %d incomplete names to the queue", released)
        while max_batches <= 0 or completed < max_batches:
            count = cached_calls(root, version)
            if goal and count >= goal:
                log.info("cached %d transcripts; training stays a separate step", count)
                break
            symbols = _next_symbols(cfg, root, width)
            if not symbols:
                log.info("no names left; cached %d transcripts", count)
                break
            log.info("batch %d: %s", completed + 1, ", ".join(symbols))
            summary = update_all(cfg, client, symbols=symbols)
            log.info(
                "downloaded eligible %s, excluded %s, new transcripts %s",
                summary.get("eligible"),
                summary.get("excluded"),
                summary.get("transcripts"),
            )
            processed = [str(symbol) for symbol in summary.get("processed") or []]
            if processed:
                _parse_symbols(root, processed)
                scorer, llm = _score_symbols(cfg, root, processed, version, scorer, llm)
            groups = settle_processed(root, processed, version)
            completed += 1
            count = cached_calls(root, version)
            log.info(
                "cached %d / %d; settled cached %d, no transcript %d, incomplete %d",
                count,
                min_cached_calls(cfg),
                len(groups["cached"]),
                len(groups["no_transcript"]),
                len(groups["incomplete"]),
            )
            if summary.get("stopped"):
                stopped = True
                log.warning("FMP stopped the download. Run the same command again after the limit resets.")
                break
            if goal and count >= goal:
                log.info("cached %d transcripts; training stays a separate step", count)
                break
        count = cached_calls(root, version)
        return {
            "cached": count,
            "target": min_cached_calls(cfg),
            "batches": completed,
            "stopped": stopped,
            "ready_to_train": count >= min_cached_calls(cfg),
        }
    finally:
        lock.release()


def _next_symbols(cfg, root: Path, width: int) -> list[str]:
    universe = Universe(root / "universe" / "constituents.parquet", list(cfg.data.universe_sources))
    frame = universe.load(refresh=False)
    tickers = [str(ticker) for ticker in frame.index]
    return pending_symbols(tickers, excluded_symbols(root), settled_symbols(root), width)


def score_symbols(cfg, symbols: list[str]) -> int:
    """Parse and score these symbols. Cached calls are not sent to the model again."""
    root = data_root(cfg)
    version = prompt_version(cfg)
    lock = BatchLock(root)
    lock.acquire()
    try:
        _parse_symbols(root, symbols)
        _score_symbols(cfg, root, symbols, version, None, None)
    finally:
        lock.release()
    return len(symbols)


def _parse_symbols(root: Path, symbols: list[str]) -> None:
    transcripts = read_table(root / "transcripts" / "raw.parquet")
    if transcripts.empty or "symbol" not in transcripts.columns:
        return
    subset = transcripts.loc[transcripts["symbol"].astype(str).isin(symbols)]
    executives = read_table(root / "fundamentals" / "executives.parquet")
    segments = parse_frame(subset, executives)
    replace_symbols(root / "nlp" / "segments.parquet", segments, symbols)
    log.info("parsed %d turns", len(segments))


def _score_symbols(cfg, root: Path, symbols: list[str], version: str, scorer, llm: LLMClient | None):
    segments = read_table(root / "nlp" / "segments.parquet")
    if segments.empty or "symbol" not in segments.columns:
        return scorer, llm
    selected = segments.loc[segments["symbol"].astype(str).isin(symbols)]
    if selected.empty:
        return scorer, llm
    if scorer is None:
        log.info("loading FinBERT")
        scorer = FinBERTScorer().score
    if llm is None:
        llm = LLMClient(
            base_url=env_value("LLM_BASE_URL", str(cfg.nlp.base_url)),
            model=env_value("LLM_MODEL", str(cfg.nlp.model)),
            cache_dir=root / "nlp" / "cache",
            prompt_version=version,
            timeout_s=float(cfg.nlp.timeout_s),
        )
    transcripts = read_table(root / "transcripts" / "raw.parquet")
    scores_path = root / "nlp" / "scores.parquet"
    existing = read_table(scores_path)
    for symbol in symbols:
        group = selected.loc[selected["symbol"].astype(str) == symbol]
        if group.empty:
            continue
        scored = score_calls(
            group,
            scorer,
            llm,
            transcripts,
            max_chars=int(cfg.nlp.max_chars),
            existing=existing,
        )
        existing = upsert(scores_path, scored, ["symbol", "year", "quarter"])
        log.info("saved %s (%d calls); cache %d", symbol, len(scored), cached_calls(root, version))
        if llm.connection_failed:
            raise LLMConnectionError(
                "Local model server stopped during scoring. Cached calls are kept. "
                "Leave the server running and start the same command again."
            )
    return scorer, llm
