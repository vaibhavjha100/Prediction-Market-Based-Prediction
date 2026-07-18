"""Preprocess Kalshi markets: classify events as macro-relevant and pickle tickers.

Four resumable, memory-safe phases:

  A. Dedupe: scan the market parquet shards one at a time and write the unique
     (event_ticker, title, yes_sub_title) rows to ml/output/unique_events.parquet.
  T. Triage: bucket every unique event by its series code using deterministic
     rules (triage_rules.py) into relevant / irrelevant / uncertain; write
     ml/output/event_triage.parquet. Only "uncertain" events need the LLM.
  B. Classify: send only the uncertain events in batches through the Gemini
     macro agent, appending results to ml/output/event_classifications.jsonl.
  C. Expand: union rule-relevant events with Gemini-relevant events, re-scan
     the shards, and pickle every member contract ticker to
     ml/output/relevant_tickers.pkl.

Usage:
    python ml/preprocess_kalshi.py             # run all phases
    python ml/preprocess_kalshi.py --phase t   # run a single phase
    python ml/preprocess_kalshi.py --limit 500 # smoke test: classify only 500 events
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from macro_agent import BATCH_SIZE, RELEVANT, MacroClassifierAgent
import triage_rules

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MARKETS_DIR = PROJECT_ROOT / "data" / "data" / "kalshi" / "markets"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
UNIQUE_EVENTS_PATH = OUTPUT_DIR / "unique_events.parquet"
TRIAGE_PATH = OUTPUT_DIR / "event_triage.parquet"
CLASSIFICATIONS_PATH = OUTPUT_DIR / "event_classifications.jsonl"
RELEVANT_TICKERS_PATH = OUTPUT_DIR / "relevant_tickers.pkl"

SHARD_FILE_PATTERN = re.compile(r"markets_(\d+)_(\d+)\.parquet$", re.IGNORECASE)

logger = logging.getLogger("preprocess_kalshi")


def sorted_shard_files() -> list[Path]:
    files = [
        path
        for path in MARKETS_DIR.glob("*.parquet")
        if not path.name.startswith("._")
    ]

    def sort_key(path: Path) -> tuple[int, int, str]:
        match = SHARD_FILE_PATTERN.search(path.name)
        if match:
            return int(match.group(1)), int(match.group(2)), path.name
        return sys.maxsize, sys.maxsize, path.name

    return sorted(files, key=sort_key)


# ---------------------------------------------------------------------------
# Phase A: dedupe events across shards
# ---------------------------------------------------------------------------

def phase_a_dedupe() -> None:
    if UNIQUE_EVENTS_PATH.exists():
        meta = pq.read_metadata(UNIQUE_EVENTS_PATH)
        logger.info(
            "Phase A: %s already exists (%d events), skipping",
            UNIQUE_EVENTS_PATH.name, meta.num_rows,
        )
        return

    files = sorted_shard_files()
    logger.info("Phase A: deduping events across %d shards", len(files))
    events: dict[str, tuple[str, str]] = {}

    for i, path in enumerate(files, 1):
        table = pq.read_table(
            path, columns=["event_ticker", "title", "yes_sub_title"]
        )
        event_tickers = table.column("event_ticker").to_pylist()
        titles = table.column("title").to_pylist()
        subs = table.column("yes_sub_title").to_pylist()
        del table
        for event_ticker, title, sub in zip(event_tickers, titles, subs):
            if event_ticker and event_ticker not in events:
                events[event_ticker] = (title or "", sub or "")
        if i % 50 == 0 or i == len(files):
            logger.info("Phase A: %d/%d shards, %d unique events", i, len(files), len(events))

    out = pa.table({
        "event_ticker": list(events.keys()),
        "title": [v[0] for v in events.values()],
        "yes_sub_title": [v[1] for v in events.values()],
    })
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pq.write_table(out, UNIQUE_EVENTS_PATH)
    logger.info("Phase A: wrote %d unique events to %s", out.num_rows, UNIQUE_EVENTS_PATH)


# ---------------------------------------------------------------------------
# Phase T: rule-based triage of event series
# ---------------------------------------------------------------------------

def phase_t_triage() -> None:
    if TRIAGE_PATH.exists():
        meta = pq.read_metadata(TRIAGE_PATH)
        logger.info(
            "Phase T: %s already exists (%d events), skipping", TRIAGE_PATH.name, meta.num_rows
        )
        return
    if not UNIQUE_EVENTS_PATH.exists():
        raise FileNotFoundError(f"{UNIQUE_EVENTS_PATH} missing; run phase A first")

    reader = pq.ParquetFile(UNIQUE_EVENTS_PATH)
    event_tickers: list[str] = []
    series_list: list[str] = []
    buckets: list[str] = []
    counts: dict[str, int] = {}
    series_cache: dict[str, str] = {}

    for record_batch in reader.iter_batches(batch_size=65536, columns=["event_ticker"]):
        for event_ticker in record_batch.column(0).to_pylist():
            series = triage_rules.series_of(event_ticker)
            bucket = series_cache.get(series)
            if bucket is None:
                bucket = triage_rules.classify_series(series)
                series_cache[series] = bucket
            event_tickers.append(event_ticker)
            series_list.append(series)
            buckets.append(bucket)
            counts[bucket] = counts.get(bucket, 0) + 1
        del record_batch

    out = pa.table({
        "event_ticker": event_tickers,
        "series": series_list,
        "bucket": buckets,
    })
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pq.write_table(out, TRIAGE_PATH)
    logger.info(
        "Phase T: wrote %d events to %s | buckets: %s",
        out.num_rows, TRIAGE_PATH.name, counts,
    )


def load_triage_events(bucket: str) -> set[str]:
    """Return the event_tickers assigned to a triage bucket."""
    if not TRIAGE_PATH.exists():
        raise FileNotFoundError(f"{TRIAGE_PATH} missing; run phase T first")
    table = pq.read_table(TRIAGE_PATH, columns=["event_ticker", "bucket"])
    mask = pc.equal(table.column("bucket"), bucket)
    result = set(table.filter(mask).column("event_ticker").to_pylist())
    del table
    return result


# ---------------------------------------------------------------------------
# Phase B: classify uncertain events with the Gemini agent
# ---------------------------------------------------------------------------

def load_classified_ids() -> set[str]:
    done: set[str] = set()
    if CLASSIFICATIONS_PATH.exists():
        with CLASSIFICATIONS_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["event_ticker"])
                except (json.JSONDecodeError, KeyError):
                    logger.warning("Skipping malformed checkpoint line: %.100s", line)
    return done


def phase_b_classify(limit: int | None = None) -> None:
    if not UNIQUE_EVENTS_PATH.exists():
        raise FileNotFoundError(f"{UNIQUE_EVENTS_PATH} missing; run phase A first")

    uncertain = load_triage_events(triage_rules.UNCERTAIN)
    total_events = len(uncertain)
    done = load_classified_ids()
    logger.info(
        "Phase B: %d uncertain events, %d already classified; resuming",
        total_events, len(done),
    )

    agent = MacroClassifierAgent()
    reader = pq.ParquetFile(UNIQUE_EVENTS_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    classified_this_run = 0
    start = time.monotonic()
    pending: list[dict] = []

    with CLASSIFICATIONS_PATH.open("a", encoding="utf-8") as out:

        def flush(batch: list[dict]) -> None:
            nonlocal classified_this_run
            if not batch:
                return
            results = agent.classify_batch(batch)
            for event in batch:
                label = results.get(event["event_ticker"])
                if label is None:
                    continue  # left out of checkpoint; picked up on next run
                out.write(json.dumps(
                    {"event_ticker": event["event_ticker"], "label": label},
                    ensure_ascii=False,
                ) + "\n")
            out.flush()
            classified_this_run += len(results)
            done_total = len(done) + classified_this_run
            elapsed = time.monotonic() - start
            rate = classified_this_run / elapsed if elapsed > 0 else 0.0
            remaining = total_events - done_total
            eta_h = remaining / rate / 3600 if rate > 0 else float("inf")
            logger.info(
                "Phase B: %d/%d classified (%.1f events/s, ETA %.1fh)",
                done_total, total_events, rate, eta_h,
            )

        for record_batch in reader.iter_batches(batch_size=4096):
            rows = record_batch.to_pylist()
            del record_batch
            for row in rows:
                if row["event_ticker"] not in uncertain or row["event_ticker"] in done:
                    continue
                pending.append(row)
                if len(pending) >= BATCH_SIZE:
                    flush(pending)
                    pending = []
                    if limit is not None and classified_this_run >= limit:
                        logger.info("Phase B: reached --limit %d, stopping", limit)
                        return
        flush(pending)

    logger.info("Phase B: complete (%d classified this run)", classified_this_run)


# ---------------------------------------------------------------------------
# Phase C: expand relevant events to contract tickers and pickle
# ---------------------------------------------------------------------------

def phase_c_expand() -> None:
    relevant_events = load_triage_events(triage_rules.RELEVANT)
    n_rule = len(relevant_events)

    n_llm = 0
    n_overridden = 0
    total_labels = 0
    if CLASSIFICATIONS_PATH.exists():
        with CLASSIFICATIONS_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                total_labels += 1
                if rec.get("label") == RELEVANT:
                    event_ticker = rec["event_ticker"]
                    # Deterministic exclusions win over LLM labels, so rule
                    # updates (e.g. new price-level series) apply without
                    # re-running phase B.
                    series = triage_rules.series_of(event_ticker)
                    if triage_rules.classify_series(series) == triage_rules.IRRELEVANT:
                        n_overridden += 1
                        continue
                    relevant_events.add(event_ticker)
                    n_llm += 1
    logger.info(
        "Phase C: %d relevant events (%d rule-based + %d of %d LLM-labeled, "
        "%d LLM-relevant overridden by exclude rules)",
        len(relevant_events), n_rule, n_llm, total_labels, n_overridden,
    )

    files = sorted_shard_files()
    events_array = pa.array(list(relevant_events), type=pa.string())
    tickers: list[str] = []
    seen: set[str] = set()

    for i, path in enumerate(files, 1):
        table = pq.read_table(path, columns=["ticker", "event_ticker"])
        mask = pc.is_in(table.column("event_ticker"), value_set=events_array)
        matched = table.filter(mask).column("ticker").to_pylist()
        del table
        for ticker in matched:
            if ticker not in seen:
                seen.add(ticker)
                tickers.append(ticker)
        if i % 100 == 0 or i == len(files):
            logger.info(
                "Phase C: %d/%d shards, %d relevant tickers", i, len(files), len(tickers)
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with RELEVANT_TICKERS_PATH.open("wb") as f:
        pickle.dump(tickers, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(
        "Phase C: pickled %d relevant tickers to %s", len(tickers), RELEVANT_TICKERS_PATH
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=["a", "t", "b", "c"], default=None,
        help="Run a single phase (default: all phases in order)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Phase B: stop after classifying about this many events (smoke test)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.phase in (None, "a"):
        phase_a_dedupe()
    if args.phase in (None, "t"):
        phase_t_triage()
    if args.phase in (None, "b"):
        phase_b_classify(limit=args.limit)
    if args.phase in (None, "c"):
        phase_c_expand()


if __name__ == "__main__":
    main()
