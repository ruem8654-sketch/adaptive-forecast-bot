"""
Pure helper functions for the adaptive forecast bot.

Nothing in this module calls the network or an LLM, so every function here
can be unit-tested offline (see tests/test_enhancements.py).

Three ideas live here:
1. Disagreement scores: how much the cheap first-pass forecasters disagree.
   High disagreement triggers an escalation to a stronger model.
2. Conditioning date forecasts on "has not happened yet": if a forecast puts
   probability on dates before today for an event that is still pending, we
   condition the distribution on the event happening after today.
3. Local-language research hints: questions centred on one country get an
   instruction to also search sources in that country's language.

It also restores real option names when a multiple-choice forecast comes back
labelled "Option_A", "Option_B", ... or just "A", "B", ...
"""

from __future__ import annotations

import math
import re
import statistics

Point = tuple[float, float]  # (percentile in 0..1, value)

# --------------------------------------------------------------------------
# Disagreement
# --------------------------------------------------------------------------

BINARY_LOGIT_SPREAD_THRESHOLD = 1.0  # e.g. 20% vs 40%, or 2% vs 6%
BINARY_ABS_SPREAD_THRESHOLD = 0.15  # 15 percentage points
MULTIPLE_CHOICE_SPREAD_THRESHOLD = 0.15  # one option differs by 15+ points
DISTRIBUTION_SPREAD_THRESHOLD = 0.5  # medians differ by half a 20-80 width


def _logit(probability: float) -> float:
    p = min(max(probability, 0.001), 0.999)
    return math.log(p / (1 - p))


def binary_disagreement(probabilities: list[float]) -> tuple[float, float]:
    """Return (log-odds spread, absolute spread) of binary forecasts."""
    if len(probabilities) < 2:
        return 0.0, 0.0
    logits = [_logit(p) for p in probabilities]
    return max(logits) - min(logits), max(probabilities) - min(probabilities)


def multiple_choice_disagreement(forecasts: list[dict[str, float]]) -> float:
    """Largest gap, over all options, between the highest and lowest probability."""
    if len(forecasts) < 2:
        return 0.0
    options: set[str] = set()
    for forecast in forecasts:
        options.update(forecast)
    return max(
        max(f.get(o, 0.0) for f in forecasts) - min(f.get(o, 0.0) for f in forecasts)
        for o in options
    )


def _sorted_points(points: list[Point]) -> list[Point]:
    return sorted(points, key=lambda pv: pv[0])


def value_at_percentile(points: list[Point], q: float) -> float:
    """Linear interpolation of the value at percentile q (extrapolates at the ends)."""
    pts = _sorted_points(points)
    if len(pts) == 1:
        return pts[0][1]
    if q <= pts[0][0]:
        (p0, v0), (p1, v1) = pts[0], pts[1]
    elif q >= pts[-1][0]:
        (p0, v0), (p1, v1) = pts[-2], pts[-1]
    else:
        for (p0, v0), (p1, v1) in zip(pts, pts[1:]):
            if p0 <= q <= p1:
                break
    if p1 == p0:
        return v0
    return v0 + (q - p0) * (v1 - v0) / (p1 - p0)


def percentile_at_value(points: list[Point], x: float) -> float:
    """Inverse of value_at_percentile: the cumulative probability at value x, clipped to [0, 1]."""
    pts = _sorted_points(points)
    if len(pts) == 1:
        return 0.0 if x < pts[0][1] else 1.0
    if x <= pts[0][1]:
        (p0, v0), (p1, v1) = pts[0], pts[1]
    elif x >= pts[-1][1]:
        (p0, v0), (p1, v1) = pts[-2], pts[-1]
    else:
        for (p0, v0), (p1, v1) in zip(pts, pts[1:]):
            if v0 <= x <= v1:
                break
    if v1 == v0:
        cdf = p1 if x >= v1 else p0
    else:
        cdf = p0 + (x - v0) * (p1 - p0) / (v1 - v0)
    return min(max(cdf, 0.0), 1.0)


def distribution_disagreement(distributions: list[list[Point]]) -> float:
    """Spread of the medians, measured in units of the average 20-80 percentile width."""
    if len(distributions) < 2:
        return 0.0
    medians = [value_at_percentile(d, 0.5) for d in distributions]
    widths = [
        value_at_percentile(d, 0.8) - value_at_percentile(d, 0.2)
        for d in distributions
    ]
    spread = max(medians) - min(medians)
    mean_width = statistics.mean(widths)
    if mean_width <= 0:
        return math.inf if spread > 0 else 0.0
    return spread / mean_width


def needs_escalation(kind: str, values: list) -> tuple[bool, float]:
    """
    Decide whether first-pass forecasts disagree enough to escalate.

    kind is "binary", "multiple_choice" or "distribution".
    values are probabilities, option->probability dicts, or percentile point lists.
    Returns (escalate?, score) where score is the main disagreement number.
    """
    if kind == "binary":
        logit_spread, abs_spread = binary_disagreement(values)
        escalate = (
            logit_spread >= BINARY_LOGIT_SPREAD_THRESHOLD
            or abs_spread >= BINARY_ABS_SPREAD_THRESHOLD
        )
        return escalate, logit_spread
    if kind == "multiple_choice":
        score = multiple_choice_disagreement(values)
        return score >= MULTIPLE_CHOICE_SPREAD_THRESHOLD, score
    if kind == "distribution":
        score = distribution_disagreement(values)
        return score >= DISTRIBUTION_SPREAD_THRESHOLD, score
    raise ValueError(f"Unknown kind: {kind}")


# --------------------------------------------------------------------------
# Date questions: condition on "has not happened yet"
# --------------------------------------------------------------------------

_FUTURE_EVENT_PATTERN = re.compile(
    r"\b(when will|by when will|on what date will|by what date will|what date will)\b",
    re.IGNORECASE,
)
# Dates of peaks/extremes can lie in the past even while the question is open
# (the peak is only identified later), so we never condition those.
_PAST_DATE_POSSIBLE_PATTERN = re.compile(
    r"\b(peak|peaks|peaked|highest|lowest|maximum|minimum|record high|record low|bottom)\b",
    re.IGNORECASE,
)


def is_pending_future_event_question(question_text: str) -> bool:
    """True for 'When will X happen?' style questions where X cannot already have happened."""
    return bool(_FUTURE_EVENT_PATTERN.search(question_text)) and not bool(
        _PAST_DATE_POSSIBLE_PATTERN.search(question_text)
    )


def condition_on_after(
    points: list[Point], now: float, min_gap: float = 3600.0
) -> list[Point] | None:
    """
    Condition a percentile forecast on the outcome being later than `now`.

    If F is the forecaster's CDF, the conditioned CDF is
    G(t) = (F(t) - F(now)) / (1 - F(now)) for t > now. For each declared
    percentile p we return the value t with F(t) = F(now) + p * (1 - F(now)).

    Returns None when no declared percentile is at or before `now`
    (nothing to change). If the whole forecast lies before `now`, the
    distribution is shifted so its first percentile starts after `now`,
    keeping its shape.
    """
    pts = _sorted_points(points)
    if not pts or pts[0][1] > now:
        return None

    if pts[-1][1] <= now:
        shift = now + min_gap - pts[0][1]
        shifted = [(p, v + shift) for p, v in pts]
        return _make_strictly_increasing(shifted, now, min_gap)

    cdf_now = percentile_at_value(pts, now)
    conditioned = [
        (p, value_at_percentile(pts, cdf_now + p * (1 - cdf_now))) for p, _ in pts
    ]
    return _make_strictly_increasing(conditioned, now, min_gap)


PENDING_EVENT_ANCHOR_PERCENTILE = 0.005


def add_pending_event_anchor(
    points: list[Point],
    now: float,
    anchor_percentile: float = PENDING_EVENT_ANCHOR_PERCENTILE,
    min_gap: float = 3600.0,
) -> list[Point]:
    """
    Pin the cumulative probability at `now` to a tiny value.

    The forecasting-tools CDF spreads the mass below the first declared
    percentile (usually 10%) linearly from the question's lower bound. For a
    pending event whose lower bound is in the past, that puts roughly 10-20%
    of the probability on dates that have already passed. Adding a declared
    point (anchor_percentile, now) keeps that mass to about anchor_percentile.
    """
    pts = _sorted_points(points)
    if not pts or pts[0][0] <= anchor_percentile:
        return pts
    if pts[0][1] <= now + min_gap:
        # The first percentile is already at (or before) now; nothing to pin.
        return pts
    return [(anchor_percentile, now)] + pts


def _make_strictly_increasing(
    points: list[Point], floor: float, min_gap: float
) -> list[Point]:
    result: list[Point] = []
    previous = floor
    for p, v in points:
        v = max(v, previous + min_gap)
        result.append((p, v))
        previous = v
    return result


# --------------------------------------------------------------------------
# Local-language research hints
# --------------------------------------------------------------------------

# (pattern, country, language). English-speaking countries are left out.
_COUNTRY_LANGUAGES: list[tuple[str, str, str]] = [
    (r"north korea\w*|pyongyang|kim jong", "North Korea", "Korean"),
    (r"south korea\w*|\bkorea\b|korean|seoul|yoon suk|lee jae", "South Korea", "Korean"),
    (r"japan\w*|tokyo|nikkei|\bboj\b", "Japan", "Japanese"),
    (r"taiwan\w*|taipei", "Taiwan", "Traditional Chinese"),
    (r"\bchina\b|chinese|beijing|\bprc\b|xi jinping|\bccp\b", "China", "Simplified Chinese"),
    (r"russia\w*|kremlin|moscow|putin", "Russia", "Russian"),
    (r"ukrain\w*|kyiv|zelensk\w*", "Ukraine", "Ukrainian"),
    (r"german\w*|bundestag|berlin", "Germany", "German"),
    (r"\bfrance\b|french|macron", "France", "French"),
    (r"\bital(y|ian)\b|meloni", "Italy", "Italian"),
    (r"\bspain\b|spanish|madrid", "Spain", "Spanish"),
    (r"(?<!new )mexic\w*", "Mexico", "Spanish"),
    (r"argentin\w*|milei", "Argentina", "Spanish"),
    (r"colombia\w*", "Colombia", "Spanish"),
    (r"venezuela\w*|maduro", "Venezuela", "Spanish"),
    (r"\bchile\b|chilean", "Chile", "Spanish"),
    (r"\bperu\b|peruvian", "Peru", "Spanish"),
    (r"brazil\w*|\blula\b", "Brazil", "Portuguese"),
    (r"portug\w*", "Portugal", "Portuguese"),
    (r"turkey|türkiye|turkish|erdo\w*an|ankara", "Turkey", "Turkish"),
    (r"\biran\w*|tehran", "Iran", "Persian"),
    (r"israel\w*|netanyahu|knesset", "Israel", "Hebrew"),
    (r"saudi\w*|riyadh", "Saudi Arabia", "Arabic"),
    (r"egypt\w*|cairo", "Egypt", "Arabic"),
    (r"\bpoland\b|polish|warsaw", "Poland", "Polish"),
    (r"netherlands|\bdutch\b|amsterdam", "Netherlands", "Dutch"),
    (r"hungar\w*|orb[aá]n|budapest", "Hungary", "Hungarian"),
    (r"indonesia\w*|jakarta", "Indonesia", "Indonesian"),
    (r"vietnam\w*|hanoi", "Vietnam", "Vietnamese"),
    (r"thailand|\bthai\b|bangkok", "Thailand", "Thai"),
    (r"\bsweden\b|swedish", "Sweden", "Swedish"),
    (r"\bgreece\b|greek|athens", "Greece", "Greek"),
    (r"romania\w*", "Romania", "Romanian"),
]


def detect_local_languages(text: str, max_languages: int = 2) -> list[tuple[str, str]]:
    """
    Return up to `max_languages` (country, language) pairs the text is about,
    ordered by first mention. Returns [] when more countries are mentioned than
    max_languages + 1, since a multi-country question is not "local".
    """
    hits: list[tuple[int, str, str]] = []
    seen_languages: set[str] = set()
    seen_countries: set[str] = set()
    for pattern, country, language in _COUNTRY_LANGUAGES:
        match = re.search(pattern, text, re.IGNORECASE)
        if not match or country in seen_countries:
            continue
        # "Korean" alone matches South Korea; skip it if North Korea already matched.
        if language in seen_languages and country == "South Korea":
            continue
        seen_countries.add(country)
        seen_languages.add(language)
        hits.append((match.start(), country, language))
    if len(hits) > max_languages + 1:
        return []
    hits.sort()
    unique: list[tuple[str, str]] = []
    languages: set[str] = set()
    for _, country, language in hits:
        if language not in languages:
            unique.append((country, language))
            languages.add(language)
    return unique[:max_languages]


def local_language_instruction(text: str) -> str:
    """A research-prompt addition asking for local-language sources, or '' if none apply."""
    pairs = detect_local_languages(text)
    if not pairs:
        return ""
    described = " and ".join(f"{country} ({language})" for country, language in pairs)
    languages = " and ".join(language for _, language in pairs)
    return (
        f"\nThis question centres on {described}. In addition to English sources, "
        f"search for and read {languages}-language sources such as local news outlets, "
        f"government statements and official statistics, since English coverage can "
        f"miss local developments. Report what they say in English and name the sources.\n"
    )


# --------------------------------------------------------------------------
# Multiple-choice option labels
# --------------------------------------------------------------------------


def _position_label(index: int) -> str:
    return chr(ord("A") + index) if index < 26 else str(index + 1)


def option_label_key(options: list[str]) -> str:
    """One line per option, e.g. "Option_A = Google"."""
    return "\n".join(
        f"Option_{_position_label(i)} = {name}" for i, name in enumerate(options)
    )


def restore_option_names(names: list[str], options: list[str]) -> list[str]:
    """
    Replace position labels ("A", "Option_B", "option c") with option names.

    Only acts when every name is a position label and together they cover each
    option exactly once. Anything else is returned unchanged, so a real
    mismatch still fails loudly later instead of being guessed at.
    """
    if set(names) == set(options):
        return names
    by_label = {
        _position_label(i).lower(): option for i, option in enumerate(options)
    }
    labels = [
        re.sub(r"^option[\s_\-]*", "", name.strip(), flags=re.IGNORECASE).lower()
        for name in names
    ]
    if len(labels) != len(options) or set(labels) != set(by_label):
        return names
    return [by_label[label] for label in labels]
