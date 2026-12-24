"""Regression tests for multiple-choice forecasts labelled by position."""

import asyncio

import pytest
from forecasting_tools import (
    GeneralLlm,
    MultipleChoiceQuestion,
    PredictedOptionList,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption

import main
from enhancements import option_label_key, restore_option_names

OPTIONS = ["Google (incl. Google DeepMind)", "Anthropic", "Someone else"]


def test_label_key_lists_options_in_order():
    assert option_label_key(OPTIONS).splitlines() == [
        "Option_A = Google (incl. Google DeepMind)",
        "Option_B = Anthropic",
        "Option_C = Someone else",
    ]


@pytest.mark.parametrize(
    "names",
    [["A", "B", "C"], ["Option_A", "Option_B", "Option_C"], ["option a", "b", "C"]],
)
def test_position_labels_become_option_names(names):
    assert restore_option_names(names, OPTIONS) == OPTIONS


def test_labels_are_matched_by_letter_not_by_position_in_the_list():
    assert restore_option_names(["C", "A", "B"], OPTIONS) == [
        OPTIONS[2],
        OPTIONS[0],
        OPTIONS[1],
    ]


@pytest.mark.parametrize(
    "names", [["A", "B"], ["A", "B", "D"], ["A", "A", "B"], ["A", "Anthropic", "C"]]
)
def test_incomplete_or_mixed_labels_are_left_alone(names):
    assert restore_option_names(names, OPTIONS) == names


def test_options_that_really_are_letters_are_left_alone():
    assert restore_option_names(["B", "A"], ["B", "A"]) == ["B", "A"]


def test_forecast_uses_real_names_when_parser_returns_letters(monkeypatch):
    seen = {}

    async def fake_structure_output(**kwargs):
        seen["instructions"] = kwargs["additional_instructions"]
        return PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.7),
                PredictedOption(option_name="B", probability=0.2),
                PredictedOption(option_name="C", probability=0.1),
            ]
        )

    async def fake_invoke(self, prompt):
        return "Option_A: 0.7\nOption_B: 0.2\nOption_C: 0.1"

    monkeypatch.setattr(main, "structure_output", fake_structure_output)
    monkeypatch.setattr(GeneralLlm, "invoke", fake_invoke)
    bot = main.FallTemplateBot2026(
        llms={
            "default": GeneralLlm(model="openrouter/test/model"),
            "summarizer": GeneralLlm(model="openrouter/test/model"),
            "researcher": "no_research",
            "parser": GeneralLlm(model="openrouter/test/model"),
        }
    )
    question = MultipleChoiceQuestion(
        question_text="Who leads?", options=OPTIONS, page_url="https://example.com"
    )
    result = asyncio.run(bot._multiple_choice_prompt_to_forecast(question, "prompt"))

    assert {
        o.option_name: o.probability for o in result.prediction_value.predicted_options
    } == {OPTIONS[0]: 0.7, OPTIONS[1]: 0.2, OPTIONS[2]: 0.1}
    assert "Option_B = Anthropic" in seen["instructions"]
