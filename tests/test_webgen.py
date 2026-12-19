"""Offline regression tests. No API credentials, benchmark data or external requests."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from spec_uncertainty import webgen as w

CONFIG = Path(__file__).resolve().parents[1] / "configs"
GOOD = w.encode(
    dict(
        entities=["Item"],
        functions=[dict(name="View item", behavior="Show details.")],
        screens=[],
        assumptions=[],
    )
)


def reply(content: str = GOOD, reason: str = "stop") -> w.Record:
    return {"choices": [dict(finish_reason=reason, message=dict(content=content))]}


@pytest.fixture
def jobs(tmp_path: Path) -> list[w.Record]:
    ids = ("000030", "000039", "000057")
    tasks = [dict(id=i, instruction=f"Test {i}", word_count=2) for i in ids]
    manual = [
        dict(id=i, finished=True, since=None, branches=[dict(place="Test", question="HIDDEN")])
        for i in ids
    ]
    (tmp_path / "tasks.json").write_text(w.encode(tasks))
    (tmp_path / "manual.json").write_text(w.encode(manual))
    return w.plan(
        tmp_path, w.Protocol.model_validate_json((CONFIG / "webgen-qwen.json").read_bytes())
    )


def test_independent_inputs(jobs: list[w.Record], tmp_path: Path) -> None:
    other = w.plan(
        tmp_path, w.Protocol.model_validate_json((CONFIG / "webgen-gpt.json").read_bytes())
    )
    assert len(jobs) == len(other) == 15
    assert len({(job["id"], job["seed"]) for job in jobs}) == 15
    assert len({job["request"]["messages"][0]["content"] for job in jobs}) == 1
    for job, second in zip(jobs, other, strict=True):
        req = job["request"]
        assert req | {"model": second["request"]["model"]} == second["request"]
        assert req["seed"] == job["seed"]
        assert len(req["messages"]) == 2
        assert req["messages"][1] == {"role": "user", "content": "Test " + job["id"]}
        assert "HIDDEN" not in w.encode(req)


@pytest.mark.parametrize(
    "bad",
    [
        reply(GOOD, "length"),
        reply("{}"),
        reply("not JSON"),
        reply(GOOD.replace("View item", " ")),
        reply(GOOD.replace('{"assumptions"', '{"assumptions": [], "assumptions"')),
        reply(GOOD.replace('{"assumptions"', '{"extra": [], "assumptions"')),
    ],
)
def test_bad_answer(bad: w.Record) -> None:
    with pytest.raises(ValueError):
        w.parse(bad)


def test_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list[w.Record]) -> None:
    out = tmp_path / "out.jsonl"
    mock = Mock(side_effect=[reply(), reply(GOOD, "length")])
    monkeypatch.setattr(w, "query", mock)
    with pytest.raises(SystemExit):
        w.collect(out, jobs, "stub", "test", "test")
    assert len(w.remaining(out, jobs)) == 14
    assert "length" in out.with_suffix(".failed.jsonl").read_text()
    mock = Mock(return_value=reply())
    monkeypatch.setattr(w, "query", mock)
    w.collect(out, jobs, "stub", "test", "test")
    w.collect(out, jobs, "stub", "test", "test")
    assert mock.call_count == 14 and w.remaining(out, jobs) == []
    assert "stub" not in out.read_text()
    with pytest.raises(ValueError):
        w.remaining(out, [dict(job, manual_sha256="changed") for job in jobs])
    out.write_bytes(out.read_bytes() * 2)
    with pytest.raises(ValueError):
        w.remaining(out, jobs)
