"""Gemini-based agent that classifies Kalshi events as macro-relevant or not.

Each event is labeled either ``relevant_macro`` or ``irrelevant_non_macro``
according to a strict, economically informed rubric. Events are sent to the
model in small batches with structured (JSON) output so responses parse
deterministically.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import errors as genai_errors

logger = logging.getLogger(__name__)

RELEVANT = "relevant_macro"
IRRELEVANT = "irrelevant_non_macro"
VALID_LABELS = {RELEVANT, IRRELEVANT}

DEFAULT_MODEL = "gemini-3.1-flash-lite"
BATCH_SIZE = 100
MAX_RETRIES = 6

SYSTEM_PROMPT = """\
You are a financial economist classifying prediction-market contracts for an
event-based macro trading research project. For each contract you are given an
id and its market question text. You must decide whether the contract is about
a macroeconomic event or macro-financial policy/news that could plausibly
affect broad asset prices such as US equity indices, rates, FX, or volatility.

Label each contract with exactly one of:
- "relevant_macro"
- "irrelevant_non_macro"

A contract is relevant_macro if it concerns:
- Inflation: CPI, Core CPI, PCE, Core PCE, inflation rate, deflation, price
  index releases.
- Labor: nonfarm payrolls, unemployment rate, jobless claims, wage growth,
  labor-force data.
- Monetary policy: FOMC decisions, Fed hikes/cuts/holds, terminal rate,
  number/timing of cuts, dot plot implications if directly tied to Fed policy
  expectations.
- Growth/activity: GDP, retail sales, industrial production, PMIs/ISM,
  consumer spending, durable goods, housing starts, home sales, permits,
  productivity.
- Government macro policy with clear market impact: tariffs, taxes, major
  fiscal packages, debt ceiling, shutdown risk, Treasury issuance-related
  macro policy, trade war escalation if clearly macro.
- Central-bank or major scheduled macro releases from the US and possibly
  other major economies if the event is economically material.
- Broad macro indicators explicitly presented as economic indicators.

A contract is irrelevant_non_macro if it concerns:
- Sports, entertainment, weather, climate-only contracts, celebrity news,
  crime, court cases, culture-war topics, elections by themselves,
  geopolitics unless directly tied to a macroeconomic release or policy
  variable.
- Company-specific earnings or single-stock events unless they are clearly
  being used as a macro proxy, which should normally be classified as
  irrelevant_non_macro.
- Purely political prediction markets with no direct macro variable.
- Meme, novelty, social-media, or internet-culture markets.

Key principle: use a strict but economically informed definition of macro
relevance. A market is relevant_macro only if a reasonable macro trader or
financial economist would say: "yes, this contract is about an economic
indicator, monetary/fiscal policy, or a macro event that could be used in a
macro event study." When in doubt, classify as irrelevant_non_macro.

You will receive a JSON array of objects with fields "id" and "text".
Return a classification for every id you receive, in the same order.
"""

RESPONSE_SCHEMA = types.Schema(
    type=types.Type.ARRAY,
    items=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "id": types.Schema(type=types.Type.STRING),
            "label": types.Schema(
                type=types.Type.STRING,
                enum=[RELEVANT, IRRELEVANT],
            ),
        },
        required=["id", "label"],
    ),
)


class MacroClassifierAgent:
    """Classifies batches of Kalshi events as macro-relevant or not via Gemini."""

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None):
        if api_key is None:
            # Load .env from the project root (parent of ml/).
            load_dotenv(Path(__file__).resolve().parents[1] / ".env")
            api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not found in environment or .env")
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def classify_batch(self, events: list[dict]) -> dict[str, str]:
        """Classify a batch of events.

        ``events`` is a list of dicts with keys ``event_ticker``, ``title`` and
        optionally ``yes_sub_title``. Returns ``{event_ticker: label}``.
        Events the model fails to label after one re-request are omitted.
        """
        if len(events) > BATCH_SIZE:
            raise ValueError(f"Batch too large: {len(events)} > {BATCH_SIZE}")

        results = self._request(events)
        missing = [e for e in events if e["event_ticker"] not in results]
        if missing:
            logger.warning(
                "Model omitted %d/%d events; re-requesting once", len(missing), len(events)
            )
            results.update(self._request(missing))
            still_missing = [e["event_ticker"] for e in missing if e["event_ticker"] not in results]
            if still_missing:
                logger.error("Events unlabeled after retry: %s", still_missing)
        return results

    def _request(self, events: list[dict]) -> dict[str, str]:
        payload = json.dumps(
            [{"id": e["event_ticker"], "text": _event_text(e)} for e in events],
            ensure_ascii=False,
        )
        response = self._generate_with_backoff(payload)
        return self._parse(response, {e["event_ticker"] for e in events})

    def _generate_with_backoff(self, payload: str):
        delay = 2.0
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                return self._client.models.generate_content(
                    model=self._model,
                    contents=payload,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=RESPONSE_SCHEMA,
                        temperature=0.0,
                    ),
                )
            except genai_errors.APIError as exc:
                # Retry rate limits and transient server errors; fail fast otherwise.
                if exc.code not in (429, 500, 502, 503, 504) or attempt == MAX_RETRIES:
                    raise
                sleep_for = delay + random.uniform(0, delay / 2)
                logger.warning(
                    "Gemini error %s (attempt %d/%d), retrying in %.1fs",
                    exc.code, attempt, MAX_RETRIES, sleep_for,
                )
                time.sleep(sleep_for)
                delay = min(delay * 2, 60.0)
        raise RuntimeError("unreachable")

    @staticmethod
    def _parse(response, expected_ids: set[str]) -> dict[str, str]:
        try:
            items = json.loads(response.text)
        except (json.JSONDecodeError, TypeError) as exc:
            logger.error("Failed to parse Gemini response: %s", exc)
            return {}
        results: dict[str, str] = {}
        if not isinstance(items, list):
            logger.error("Unexpected response shape: %r", type(items))
            return results
        for item in items:
            if not isinstance(item, dict):
                continue
            event_id = item.get("id")
            label = item.get("label")
            if event_id in expected_ids and label in VALID_LABELS:
                results[event_id] = label
        return results


def _event_text(event: dict) -> str:
    title = (event.get("title") or "").strip()
    sub = (event.get("yes_sub_title") or "").strip()
    # Subtitles often duplicate the title; only append when they add information.
    if sub and sub not in title:
        return f"{title} | {sub}"
    return title
