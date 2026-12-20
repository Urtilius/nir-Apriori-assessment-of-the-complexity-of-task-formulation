"""Small synthetic name sets and an end-to-end local MLflow run."""

import json
from pathlib import Path

import mlflow
import pytest

from spec_uncertainty import jaccard as j
from spec_uncertainty import webgen as w
from spec_uncertainty.config import Settings


def test_distances() -> None:
    assert j.distance(set(), set()) == 0
    assert j.distance(set(), {"x"}) == 1
    assert j.distance({"a"}, {"b"}) == 1
    assert j.distance({"a", "b"}, {"a", "c"}) == pytest.approx(2 / 3)
    assert j.spelling("  Search_FOR---BOOKS  ") == "search for books"


def records() -> list[j.Row]:
    return [
        dict(
            id="x",
            seed=i,
            run_id="source",
            parsed=dict(functions=[dict(name=label, behavior="example") for label in labels]),
        )
        for i, labels in enumerate(
            [["Read-item", "Read-item"], ["read item"], ["open"], ["open", "write"], ["write"]], 1
        )
    ]


def rules() -> j.Dictionary:
    return j.Dictionary(version="test", tasks={"x": {"read item": ["open"], "write": []}})


def test_sets_and_order() -> None:
    summary, pairs, details = j.compare(records(), rules())
    assert len(pairs) == 10 and len(details) == 7
    assert (pairs[0]["raw"], pairs[0]["format"], pairs[0]["normalized"]) == (1, 0, 0)
    assert pairs[1]["format"] == 1 and pairs[1]["normalized"] == 0
    assert pairs[2]["normalized"] == 0.5
    assert pairs[2]["normalized_only_b"] == ["write"]
    assert summary[0]["identical_normalized"] == 3
    assert (summary, pairs, details) == j.compare(list(reversed(records())), rules())


def test_incomplete_or_duplicate() -> None:
    rows = records()
    for bad in [rows[:-1], rows + [rows[0]], rows[:-1] + [rows[1]]]:
        with pytest.raises(ValueError, match="seeds"):
            j.compare(bad, rules())


def test_unknown_and_conflicting_aliases() -> None:
    with pytest.raises(ValueError, match="ambiguous"):
        j.lookup({"a": ["b"], "b": []})
    rows = records()
    rows[0]["parsed"]["functions"][0]["name"] = "unseen"
    with pytest.raises(ValueError, match="unseen"):
        j.compare(rows, rules())


def test_pilot_relationships() -> None:
    path = Path(__file__).resolve().parents[1] / "configs/jaccard-v1.json"
    d = j.Dictionary.model_validate_json(path.read_bytes())
    short = j.lookup(d.tasks["000030"])
    assert short[j.spelling("view-solutions")] == short[j.spelling("View solution")]
    assert len({short[n] for n in ("post comment", "read comments", "exchange messages")}) == 3
    long = j.lookup(d.tasks["000057"])
    assert long["manage student profile"] != long["manage qualifications"]
    assert long["contact student"] != long["promote program"]


def test_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(j, "git", lambda *a: "" if a[0] == "status" else "test")
    settings = Settings(
        data_dir=tmp_path / "data",
        results_dir=tmp_path / "results",
        mlflow_experiment_name="test",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'local.db'}",
    )
    folder = settings.data_dir / "pilot" / "series-8192-stream"
    (folder / "runs").mkdir(parents=True)
    ids = ["000030", "000039", "000057"]
    (folder / "tasks.json").write_text(
        json.dumps([dict(id=i, instruction="example", word_count=1) for i in ids])
    )
    (folder / "manual.json").write_text(
        json.dumps(
            [dict(id=i, finished=True, since=None, branches=[dict(place="example")]) for i in ids]
        )
    )
    config = Path("mock.json")
    cfg = w.Protocol.model_validate_json(
        (Path(__file__).resolve().parents[1] / "configs/webgen-qwen.json").read_bytes()
    ).model_copy(update={"stream": True, "max_tokens": 8192})
    config.write_text(cfg.model_dump_json())
    dictionary = Path("rules.json")
    dictionary.write_text(
        j.Dictionary(version="test", tasks={i: {"read": ["open"]} for i in ids}).model_dump_json()
    )
    log = folder / "runs" / "qwen.jsonl"
    for job in w.plan(folder, cfg):
        label = "open" if job["seed"] < 3 else "read"
        parsed = dict(
            entities=[], screens=[], assumptions=[], functions=[dict(name=label, behavior="x")]
        )
        response = dict(
            model=cfg.model,
            choices=[dict(finish_reason="stop", message=dict(content=json.dumps(parsed)))],
        )
        w.append(log, dict(job, response=response, parsed=parsed, run_id="example", commit="abc"))
    out = j.run(settings, config, dictionary, 8192, 3)
    summary = json.loads((out / "report.json").read_text())["summary"]
    assert summary[-1]["pairs"] == 30
    assert summary[-1]["normalized"] == 0 and summary[-1]["raw"] == 0.6
    run = mlflow.get_run(out.name)
    assert run.data.metrics["raw_all"] == 0.6 and run.data.tags["pr"] == "3"
    assert (settings.results_dir / "jaccard" / f"run-{out.name}.json").exists()
    log.write_bytes(log.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="Incomplete"):
        j.run(settings, config, dictionary, 8192, 3)
