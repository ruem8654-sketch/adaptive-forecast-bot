"""Offline tests for the adaptive bot additions. Run with: uv run pytest -q"""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    GeneralLlm,
    NumericDistribution,
    Percentile,
    ReasonedPrediction,
)
from forecasting_tools.data_models.forecast_report import ResearchWithPredictions

import main
from enhancements import (
    condition_on_after,
    detect_local_languages,
    distribution_disagreement,
    is_pending_future_event_question,
    local_language_instruction,
    needs_escalation,
    percentile_at_value,
    value_at_percentile,
)

PCTS = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]

# ----------------------------------------------------------------- disagreement


def test_binary_agreement_does_not_escalate():
    assert needs_escalation("binary", [0.30, 0.33, 0.35])[0] is False


def test_binary_big_absolute_gap_escalates():
    assert needs_escalation("binary", [0.30, 0.50, 0.40])[0] is True


def test_binary_tail_gap_escalates_in_log_odds():
    # 2% vs 7% is small in absolute terms but large in log-odds
    assert needs_escalation("binary", [0.02, 0.07, 0.03])[0] is True


def test_multiple_choice():
    agree = [{"A": 0.5, "B": 0.5}, {"A": 0.55, "B": 0.45}]
    disagree = [{"A": 0.5, "B": 0.5}, {"A": 0.75, "B": 0.25}]
    assert needs_escalation("multiple_choice", agree)[0] is False
    assert needs_escalation("multiple_choice", disagree)[0] is True


def test_distribution_disagreement():
    a = list(zip(PCTS, [10, 20, 30, 40, 50, 60]))
    b = list(zip(PCTS, [12, 22, 32, 42, 52, 62]))
    c = list(zip(PCTS, [40, 50, 60, 70, 80, 90]))
    assert distribution_disagreement([a, b]) < 0.5
    assert needs_escalation("distribution", [a, b])[0] is False
    assert needs_escalation("distribution", [a, c])[0] is True


def test_interpolation_round_trip():
    pts = list(zip(PCTS, [10, 20, 30, 40, 50, 60]))
    assert value_at_percentile(pts, 0.5) == pytest.approx(35)
    assert percentile_at_value(pts, 35) == pytest.approx(0.5)
    assert value_at_percentile(pts, 0.95) == pytest.approx(65)  # extrapolated


# ------------------------------------------------------------ date conditioning


def test_pending_event_detection():
    assert is_pending_future_event_question(
        "When will martial law be lifted in at least 3/4 of Ukraine?"
    )
    assert not is_pending_future_event_question(
        "When will US unemployment peak in this cycle?"
    )
    assert not is_pending_future_event_question("What will the GDP be in 2027?")


def test_condition_on_after_does_nothing_when_all_future():
    now = 1_000.0
    pts = list(zip(PCTS, [2_000.0, 3_000.0, 4_000.0, 5_000.0, 6_000.0, 7_000.0]))
    assert condition_on_after(pts, now) is None


def test_condition_on_after_removes_past_mass():
    day = 86_400.0
    now = 100 * day
    # Forecaster put 10-20% before "now"
    values = [90 * day, 105 * day, 150 * day, 200 * day, 300 * day, 400 * day]
    adjusted = condition_on_after(list(zip(PCTS, values)), now)
    assert adjusted is not None
    adjusted_values = [v for _, v in adjusted]
    assert all(v > now for v in adjusted_values)
    assert adjusted_values == sorted(adjusted_values)
    assert len(set(adjusted_values)) == len(adjusted_values)
    # Later percentiles move only a little; the 90th stays close to the original
    assert adjusted_values[-1] == pytest.approx(values[-1], rel=0.15)


def test_condition_on_after_shifts_when_everything_is_past():
    day = 86_400.0
    now = 100 * day
    pts = list(zip(PCTS, [d * day for d in [10, 20, 30, 40, 50, 60]]))
    adjusted = condition_on_after(pts, now)
    values = [v for _, v in adjusted]
    assert values[0] > now
    # Shape (spacing) is preserved
    assert values[-1] - values[0] == pytest.approx(50 * day)


def test_conditioned_dates_build_a_valid_distribution():
    now = datetime.now(timezone.utc)
    question = DateQuestion(
        question_text="When will X happen?",
        lower_bound=now - timedelta(days=365),
        upper_bound=now + timedelta(days=3 * 365),
        open_lower_bound=False,
        open_upper_bound=True,
    )
    values = [
        (now + timedelta(days=d)).timestamp() for d in [-40, -10, 30, 90, 200, 400]
    ]
    adjusted = condition_on_after(list(zip(PCTS, values)), now.timestamp())
    distribution = NumericDistribution.from_question(
        [Percentile(percentile=p, value=v) for p, v in adjusted], question
    )
    assert len(distribution.get_cdf()) > 0


# ------------------------------------------------------------- local languages


def test_language_detection():
    assert detect_local_languages("Will the Bank of Korea cut rates in 2027?") == [
        ("South Korea", "Korean")
    ]
    assert detect_local_languages("Will Japan's Nikkei close above 50,000?") == [
        ("Japan", "Japanese")
    ]
    assert detect_local_languages("Will New Mexico pass the bill?") == []
    assert detect_local_languages("Will the US Senate pass the budget?") == []
    assert local_language_instruction("Will the Fed cut rates?") == ""
    assert "Ukrainian" in local_language_instruction(
        "When will martial law be lifted in Ukraine?"
    )


def test_many_countries_is_not_local():
    text = "Will Germany, France, Italy, Spain or Poland leave the EU?"
    assert detect_local_languages(text) == []


# ------------------------------------------------------------- escalation flow


def _make_bot(max_escalations: int = 5) -> main.AdaptiveForecastBot:
    return main.AdaptiveForecastBot(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        publish_reports_to_metaculus=False,
        llms={
            "default": GeneralLlm(model="openrouter/cheap"),
            "summarizer": GeneralLlm(model="openrouter/cheap"),
            "researcher": GeneralLlm(model="openrouter/cheap:online"),
            "parser": GeneralLlm(model="openrouter/cheap"),
        },
        strong_llm=GeneralLlm(model="openrouter/strong"),
        max_escalations_per_run=max_escalations,
    )


def _patch_first_pass(monkeypatch, values):
    async def fake_first_pass(self, question):
        return ResearchWithPredictions(
            research_report="first research",
            summary_report="summary",
            predictions=[
                ReasonedPrediction(prediction_value=v, reasoning="cheap")
                for v in values
            ],
        )

    async def fake_second_research(self, question):
        return "second research"

    async def fake_make_prediction(self, question, research):
        # The value tells us which model the override handed to the forecaster.
        model = self.get_llm("default", "llm").model
        assert "second research" in research
        return ReasonedPrediction(
            prediction_value=0.9 if model == "openrouter/strong" else 0.0,
            reasoning=model,
        )

    monkeypatch.setattr(
        main.FallTemplateBot2026, "_research_and_make_predictions", fake_first_pass
    )
    monkeypatch.setattr(
        main.AdaptiveForecastBot, "_run_second_research", fake_second_research
    )
    monkeypatch.setattr(
        main.AdaptiveForecastBot, "_make_prediction", fake_make_prediction
    )


def test_escalation_uses_strong_model_and_counts_it_twice(monkeypatch):
    _patch_first_pass(monkeypatch, [0.2, 0.5, 0.3])
    bot = _make_bot()
    question = BinaryQuestion(question_text="Will X happen?")

    async def run():
        result = await bot._research_and_make_predictions(question)
        values = [p.prediction_value for p in result.predictions]
        aggregate = await bot._aggregate_predictions(values, question)
        return result, values, aggregate

    result, values, aggregate = asyncio.run(run())
    assert values == [0.2, 0.5, 0.3, 0.9, 0.9]
    assert "second research" in result.research_report
    # median of [0.2, 0.5, 0.3, 0.9, 0.9, 0.9, 0.9] (strong counted twice)
    assert aggregate == pytest.approx(0.9)
    # The override must not leak outside the escalation
    assert bot.get_llm("default", "llm").model == "openrouter/cheap"


def test_no_escalation_when_forecasts_agree(monkeypatch):
    _patch_first_pass(monkeypatch, [0.30, 0.32, 0.31])
    bot = _make_bot()
    question = BinaryQuestion(question_text="Will X happen?")
    result = asyncio.run(bot._research_and_make_predictions(question))
    assert len(result.predictions) == 3


def test_escalation_cap(monkeypatch):
    _patch_first_pass(monkeypatch, [0.2, 0.5, 0.3])
    bot = _make_bot(max_escalations=1)

    async def run():
        q1 = BinaryQuestion(question_text="Will X happen?")
        q2 = BinaryQuestion(question_text="Will Y happen?")
        r1 = await bot._research_and_make_predictions(q1)
        r2 = await bot._research_and_make_predictions(q2)
        return len(r1.predictions), len(r2.predictions)

    assert asyncio.run(run()) == (5, 3)


def test_anchor_keeps_mass_off_past_dates():
    from forecasting_tools.data_models.numeric_report import NumericReport

    from enhancements import add_pending_event_anchor

    now = datetime.now(timezone.utc)
    question = DateQuestion(
        question_text="When will X happen?",
        lower_bound=now - timedelta(days=4 * 365),
        upper_bound=now + timedelta(days=200),
        open_lower_bound=False,
        open_upper_bound=False,
    )
    days = [80, 120, 180, 200, 200, 200]  # all after today, several at the upper bound
    points = [
        (p, (now + timedelta(days=d)).timestamp()) for p, d in zip(PCTS, days)
    ]

    def mass_before_now(pts):
        dist = NumericDistribution.from_question(
            [Percentile(percentile=p, value=v) for p, v in pts], question
        )
        aggregate = asyncio.run(NumericReport.aggregate_predictions([dist], question))
        return max(
            [c.percentile for c in aggregate.get_cdf() if c.value <= now.timestamp()]
            or [0.0]
        )

    assert mass_before_now(points) > 0.08  # the template behaviour
    assert mass_before_now(add_pending_event_anchor(points, now.timestamp())) < 0.05
