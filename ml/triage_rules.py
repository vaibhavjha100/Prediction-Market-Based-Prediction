"""Deterministic series-level triage rules for Kalshi events.

The Kalshi series code is the part of ``event_ticker`` before the first
hyphen (e.g. ``KXECONSTATCPI-25DEC`` -> ``KXECONSTATCPI``). Most series are
unambiguously macro (CPI, FOMC, tariffs, ...) or unambiguously non-macro
(sports, crypto, weather, entertainment, continuous price markets), so they
can be bucketed without an LLM. Only series matching neither list are marked
``uncertain`` and sent to the Gemini agent.

Policy decisions encoded here:
- Macro release/policy events are relevant.
- Continuous price-level markets (FX, equity indices, commodities, Treasury
  note prices, crypto) are NOT relevant, per project decision.
- Speech/"mentions" novelty markets are NOT relevant.
"""

from __future__ import annotations

import re

RELEVANT = "relevant"
IRRELEVANT = "irrelevant"
UNCERTAIN = "uncertain"

# Macro releases and macro policy. Checked first, so it wins over the exclude
# list (e.g. KXTARIFFRATEPRC must not be caught by a broader pattern).
INCLUDE_SERIES_RE = re.compile(
    r"""^(KX)?(
        ECONSTAT\w*           # KXECONSTAT* umbrella econ-release series
      | A?CPI\w*              # CPI, ACPI, CPICORE, CPIYOY, CPISHELTER, ...
      | PCE\w*                # PCE, PCECORE, ...
      | CORECPI\w*
      | PAYROLLS?\w*          # PAYROLLS, KXPAYROLLS
      | NFP\w*
      | JOBLESS\w*            # JOBLESS, KXJOBLESSCLAIMS
      | UNRATE\w*
      | U3\w*
      | GDP\w*                # GDP, GDPW, GDPUSMIN, KXGDP
      | FED\w*                # FEDFUNDS, FEDDECISION, ...
      | FOMC\w*               # KXFOMCVOTE, ...
      | RATECUT\w*
      | RATEHIKE\w*
      | ISMPMI\w*
      | PMI\w*
      | RETAILSALES\w*
      | \w*TARIFF\w*          # KXTARIFFRATEPRC, KXCONGRESSTARIFFPASS, ...
      | DEBTCEIL\w*
      | \w*SHUTDOWN\w*        # KXVOTESHUTDOWNS, GOVSHUTDOWN, ...
      | \w*INFLATION\w*       # ARGINFLATIONM, KXARGINFLATIONM, ...
      | RECESSION\w*
      | MINWAGE\w*
      | TAX\w*
      | TREASURY\w*
    )$""",
    re.IGNORECASE | re.VERBOSE,
)

# Unambiguously non-macro series. Continuous price markets are excluded per
# the release/policy-yes, price-level-no decision.
EXCLUDE_SERIES_RE = re.compile(
    r"""^(KX)?(
        # -- sports ------------------------------------------------------
        MVE\w*                # multiverse sports parlays (also MVEMENTIONS*)
      | NFL\w* | NBA\w* | MLB\w* | NHL\w* | NCAA\w* | WNBA\w* | MLS\w*
      | ATP\w* | WTA\w* | UFC\w* | PGA\w* | F1\w* | NASCAR\w*
      | SOCCER\w* | EPL\w* | UCL\w* | UEL\w* | UECL\w* | FIFA\w*
      | GOLF\w* | TENNIS\w* | PICKLEBALL\w* | EUROLEAGUE\w*
      | LALIGA\w* | SERIEA\w* | LIGUE1\w* | BUNDESLIGA\w* | BRASILEIRO\w*
      | EFLCHAMPIONSHIP\w* | EREDIVISIE\w* | SUPERLIG\w* | BELGIANPL\w*
      | LIGAPORTUGAL\w* | CLUBWC\w* | MARMAD\w* | WMARMAD\w*
      | CSGO\w* | LOLGAME\w* | ESPORT\w*
      | FOMEN\w* | FOWOMEN\w*  # Formula/fitness competition series
      | \w+(GAME|GAMES|MATCH|SPREAD|TOTAL)  # generic sports suffixes
        # -- crypto ------------------------------------------------------
      | BTC\w* | ETH\w* | DOGE\w* | XRP\w* | SHIBA\w* | SOL | SOLD?
      | ADA\w* | LTC\w* | CRYPTO\w*
        # -- weather / climate -------------------------------------------
      | CITIESWEATHER\w*
      | HIGH[A-Z]{2,5} | LOW[A-Z]{2,5}
      | RAIN\w* | SNOW\w* | TEMP\w* | HURCAT\w* | HURRICANE\w*
        # -- entertainment / internet culture -----------------------------
      | OSCAR\w* | BAFTA\w* | GRAMMY\w* | EMMY\w*
      | SPOTIFY\w* | NETFLIXRANK\w* | TOPSONG\w* | TOPALBUM\w*
      | APPRANK\w* | BOXOFFICE\w* | ROTTEN\w* | BILLBOARD\w*
        # -- speech / mentions novelty markets -----------------------------
      | \w*MENTION\w*
        # -- continuous price-level markets --------------------------------
      | EURUSD\w* | USDJPY\w* | GBPUSD\w* | USDCAD\w* | AUDUSD\w*
      | EURO | EUROIMF\w* | GBP\w*
      | NASDAQ\w* | INX\w* | SPX\w* | DJI\w*
      | TNOTE\w* | WTI\w* | OIL\w* | GOLD\w* | SILVER\w*
      | NATGAS\w* | NGAS\w*
      | FEAR\w*               # Fear & Greed index (market-derived, continuous)
    )$""",
    re.IGNORECASE | re.VERBOSE,
)


def series_of(event_ticker: str) -> str:
    return (event_ticker or "").split("-", 1)[0]


def classify_series(series: str) -> str:
    """Bucket a Kalshi series code: relevant, irrelevant, or uncertain."""
    if INCLUDE_SERIES_RE.match(series):
        return RELEVANT
    if EXCLUDE_SERIES_RE.match(series):
        return IRRELEVANT
    return UNCERTAIN
