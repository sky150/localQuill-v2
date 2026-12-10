"""Model and temperature per task and writing style (src/models.<provider>.json, src/config.py).

The tests compare against the JSON files or made-up values, never against a winning model name,
so a new evaluation run can change the winners without breaking them.
"""

import json
import runpy
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src import config
from src.api.main import app

STYLES = ("formal", "fiction")
EVALUATED_TASKS = ("grammar", "qa", "feedback")
# Autocomplete was not evaluated; its model is picked by hand but still set per provider file.
FILE_TASKS = (*EVALUATED_TASKS, "autocomplete")
PROVIDERS = ("ollama", "lmstudio")

FAKE_MODELS = {
    style: {task: {"model": f"{style}-{task}", "temperature": temperature} for task in EVALUATED_TASKS}
    for style, temperature in (("formal", 0.15), ("fiction", 0.85))
}


def read_models(provider):
    path = Path(config.__file__).with_name(f"models.{provider}.json")
    return json.loads(path.read_text(encoding="utf-8"))


def load_config_as(provider, monkeypatch):
    """Run src/config.py as a fresh copy, the way an app start with this LLM_PROVIDER would.

    Reloading the module would leave other modules with stale objects. The copy skips load_dotenv,
    so the developer's .env cannot set the provider or a model.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    if provider is None:
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("LLM_PROVIDER", provider)
    return runpy.run_path(config.__file__)


@pytest.fixture(autouse=True)
def no_env_overrides(monkeypatch):
    """The local .env and the tasks/lmstudio conftests set these for the whole process."""
    for task in config.TASKS:
        monkeypatch.delenv(f"{task.upper()}_MODEL", raising=False)
        monkeypatch.delenv(f"{task.upper()}_TEMPERATURE", raising=False)
        monkeypatch.delenv(f"{task.upper()}_MAX_TOKENS", raising=False)


@pytest.fixture
def fake_models(monkeypatch):
    monkeypatch.setattr(config, "STYLE_MODELS", FAKE_MODELS)


# The JSON files

@pytest.mark.parametrize("provider", PROVIDERS)
def test_file_names_every_style_and_file_task(provider):
    """get_config ignores a misspelled name and falls back to TASKS, so only this test catches it."""
    names = {style: set(tasks) for style, tasks in read_models(provider).items()}
    assert names == {style: set(FILE_TASKS) for style in STYLES}


@pytest.mark.parametrize("provider", PROVIDERS)
def test_file_entries_hold_a_model_and_a_temperature(provider):
    for style, tasks in read_models(provider).items():
        for task, entry in tasks.items():
            where = f"{provider}/{style}/{task}"
            assert set(entry) == {"model", "temperature"}, where
            assert isinstance(entry["model"], str) and entry["model"].strip(), where
            assert type(entry["temperature"]) in (int, float), where
            assert 0 <= entry["temperature"] <= 1, where


@pytest.mark.parametrize("provider", PROVIDERS)
def test_fiction_feedback_equals_formal_feedback(provider):
    """The evaluation covered feedback on formal texts only."""
    models = read_models(provider)
    assert models["fiction"]["feedback"] == models["formal"]["feedback"]


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("task", EVALUATED_TASKS)
def test_providers_share_the_temperature_but_not_the_model_name(style, task):
    ollama, lmstudio = (read_models(provider)[style][task] for provider in PROVIDERS)
    assert ollama["temperature"] == lmstudio["temperature"]
    assert ollama["model"] != lmstudio["model"]


# LLM_PROVIDER

@pytest.mark.parametrize("provider, file", [(None, "ollama"), ("ollama", "ollama"), ("lmstudio", "lmstudio")])
def test_provider_selects_the_file(provider, file, monkeypatch):
    get_config = load_config_as(provider, monkeypatch)["get_config"]
    for style, tasks in read_models(file).items():
        for task, entry in tasks.items():
            result = get_config(task, style)
            assert {"model": result.model, "temperature": result.temperature} == entry, f"{style}/{task}"


@pytest.mark.parametrize("style", STYLES)
def test_openai_uses_the_task_defaults_unless_env_overrides(style, monkeypatch):
    fresh = load_config_as("openai", monkeypatch)
    for task, default in fresh["TASKS"].items():
        result = fresh["get_config"](task, style)
        assert (result.model, result.temperature) == (default.model, default.temperature), task

    monkeypatch.setenv("QA_MODEL", "env-model")
    assert fresh["get_config"]("qa", style).model == "env-model"


# get_config

@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("task", ["test", "autocomplete"])
def test_task_absent_from_the_file_uses_its_defaults(task, style, fake_models):
    assert config.get_config(task, style) == config.TASKS[task]


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("task, retrieves", [("grammar", True), ("qa", False), ("feedback", True)])
def test_file_entry_replaces_only_model_and_temperature(task, retrieves, style, fake_models, monkeypatch):
    # Values that differ from the TaskConfig defaults, so a dropped field shows up
    default = replace(config.TASKS[task], think=False, top_k=7, max_tokens=11)
    monkeypatch.setitem(config.TASKS, task, default)

    collection = config.STYLE_COLLECTIONS[style] if retrieves else None
    expected = replace(default, collection=collection, **FAKE_MODELS[style][task])
    assert config.get_config(task, style) == expected


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("task", EVALUATED_TASKS)
@pytest.mark.parametrize("env, overrides", [
    ({"MODEL": "env-model"}, {"model": "env-model"}),
    ({"TEMPERATURE": "0.45"}, {"temperature": 0.45}),
    ({"TEMPERATURE": "0"}, {"temperature": 0.0}),
    ({"MODEL": "env-model", "TEMPERATURE": "0.45"}, {"model": "env-model", "temperature": 0.45}),
    ({"MODEL": "", "TEMPERATURE": ""}, {}),
])
def test_env_overrides_the_file_for_that_task_only(env, overrides, task, style, fake_models, monkeypatch):
    before = {name: config.get_config(name, style) for name in config.TASKS}
    for suffix, value in env.items():
        monkeypatch.setenv(f"{task.upper()}_{suffix}", value)

    after = {name: config.get_config(name, style) for name in config.TASKS}
    assert after == before | {task: replace(before[task], **overrides)}


# GET /api/config

def test_api_config_lists_every_style_and_task(fake_models):
    response = TestClient(app).get("/api/config")
    assert response.status_code == 200

    fields = ("model", "temperature", "collection", "top_k")
    assert response.json()["tasks"] == {
        style: {
            task: {field: getattr(config.get_config(task, style), field) for field in fields}
            for task in config.TASKS
        }
        for style in STYLES
    }
