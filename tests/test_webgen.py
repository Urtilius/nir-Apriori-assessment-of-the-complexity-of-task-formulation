"""Offline regression tests. No API credentials, benchmark data or external requests."""

import json
from pathlib import Path
from unittest.mock import Mock

import httpx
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


def test_sdk_limit_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    jobs: list[w.Record],
) -> None:
    sent: list[w.Record] = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == jobs[0]["endpoint"]
        assert request.headers["authorization"] == "Bearer offline-test"
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={**reply(), "provider_field": "kept"})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, req: respond(req))
    path = tmp_path / "runs.jsonl"
    w.collect(path, jobs, "offline-test", "run-1", "test", limit=1)
    assert sent == [jobs[0]["request"]]
    assert len(w.remaining(path, jobs)) == 14
    w.collect(path, jobs, "offline-test", "run-2", "test")
    assert sent == [job["request"] for job in jobs]
    assert not w.remaining(path, jobs)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["run_id"] for r in rows] == ["run-1"] + ["run-2"] * 14
    assert all(r["response"]["provider_field"] == "kept" for r in rows)
    assert "offline-test" not in path.read_text()


@pytest.mark.parametrize("status", [403, 429, 503])
def test_sdk_error_no_retry_or_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list[w.Record], status: int
) -> None:
    handler = Mock(return_value=httpx.Response(status, json={"error": {"message": "offline-test"}}))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handler)
    path = tmp_path / "out.jsonl"
    with pytest.raises(SystemExit) as exc:
        w.collect(path, jobs, "offline-test", "run-1", "test", limit=1)
    assert handler.call_count == 1
    assert not path.exists()
    log = path.with_suffix(".failed.jsonl").read_text()
    assert json.loads(log)["http_status"] == status
    assert "offline-test" not in log + str(exc.value)
    assert str(status) in str(exc.value)


def test_isolated_series_and_targeted_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    jobs: list[w.Record],
) -> None:
    base = w.Protocol.model_validate_json((CONFIG / "webgen-qwen.json").read_bytes())
    original = tmp_path / "runs" / "qwen.jsonl"
    original.parent.mkdir()
    mock = Mock(return_value=reply())
    monkeypatch.setattr(w, "query", mock)
    w.collect(original, jobs, "stub", "initial", "test", 9)
    failed = original.with_suffix(".failed.jsonl")
    w.append(failed, dict(jobs[9], finish_reason="length"))
    snapshot = (original.read_bytes(), failed.read_bytes())
    folder, cfg = w.series_inputs(tmp_path, base, 8192)
    assert w.series_inputs(tmp_path, base, None) == (tmp_path, base)
    new_jobs = w.plan(folder, cfg)
    assert len(new_jobs) == 15
    for old, new in zip(jobs, new_jobs, strict=True):
        assert new == old | {"request": old["request"] | {"max_tokens": 8192}}
    path = folder / "runs" / "qwen.jsonl"
    assert not path.parent.exists()
    path.parent.mkdir()
    mock.reset_mock()
    w.collect(path, new_jobs, "stub", "target", "test", only="000039:5")
    w.collect(path, new_jobs, "stub", "target", "test", only="000039:5")
    mock.assert_called_once_with(new_jobs[9], "stub")
    assert len(w.remaining(path, new_jobs)) == 14
    w.collect(path, new_jobs, "stub", "rest", "test")
    assert len(w.remaining(path, new_jobs)) == 0
    assert mock.call_count == 15
    assert snapshot == (original.read_bytes(), failed.read_bytes())
    assert len(w.remaining(original, jobs)) == 6


def test_series_input_drift(tmp_path: Path, jobs: list[w.Record]) -> None:
    cfg = w.Protocol.model_validate_json((CONFIG / "webgen-qwen.json").read_bytes())
    folder, _ = w.series_inputs(tmp_path, cfg, 8192)
    frozen = (folder / "manual.json").read_bytes()
    (tmp_path / "manual.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="manual.json"):
        w.series_inputs(tmp_path, cfg, 8192)
    assert (folder / "manual.json").read_bytes() == frozen


def packet(text: str, reason: str | None = None) -> str:
    choice = dict(index=0, delta=dict(content=text), finish_reason=reason)
    return "data: " + w.encode(dict(model="mock", choices=[choice]))


def test_streaming_sdk(
    tmp_path: Path, jobs: list[w.Record], monkeypatch: pytest.MonkeyPatch
) -> None:
    base = w.Protocol.model_validate_json((CONFIG / "webgen-qwen.json").read_bytes())
    cfg = base.model_copy(update={"stream": True})
    folder, cfg = w.series_inputs(tmp_path, cfg, 8192)
    assert folder.name == "series-8192-stream"
    stream_jobs = w.plan(folder, cfg)
    expected = jobs[9]["request"] | {
        "max_tokens": 8192,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert stream_jobs[9]["request"] == expected
    visible = GOOD.replace("Item", "Домен")
    frames = [
        ": ping",
        'data: {"choices":[{"index":0,"delta":{"reasoning":"ignored"}}]}',
        packet(visible[:15]),
        packet(visible[15:]),
        packet("", "stop"),
        'data: {"choices":[],"usage":{"completion_tokens":54}}',
        "data: [DONE]",
    ]
    wire = ("\r\n\r\n".join(frames) + "\r\n\r\n").encode()
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=iter(wire[i : i + 7] for i in range(0, len(wire), 7)),
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, req: respond(req))
    path = folder / "qwen.jsonl"
    for _ in range(2):
        w.collect(path, stream_jobs, "offline", "test-run", "local", only="000039:5")
    assert calls == [expected]
    row = json.loads(path.read_bytes())
    assert row["parsed"] == json.loads(visible)
    assert row["response"]["usage"]["completion_tokens"] == 54
    assert "ignored" not in path.read_text(encoding="utf-8")
    assert len(w.remaining(path, stream_jobs)) == 14


@pytest.mark.parametrize(
    "frames",
    [
        [packet(GOOD, "stop"), ""],
        [packet(GOOD), "", "data: [DONE]", ""],
        [packet(GOOD, "stop"), "", 'data: {"error":"interrupted"}', "", "data: [DONE]", ""],
        [packet(GOOD, "stop"), "", packet("extra"), "", "data: [DONE]", ""],
        [packet(GOOD, "stop"), "", "event: error", "", "data: [DONE]", ""],
    ],
)
def test_reject_incomplete_stream(frames: list[str]) -> None:
    with pytest.raises(w.IncompleteStreamError):
        w.assemble(frames)


def test_stream_length_is_not_accepted() -> None:
    reply = w.assemble([packet(GOOD, "length"), "", "data: [DONE]", ""])
    with pytest.raises(ValueError):
        w.parse(reply)
    assert w.failure_info(ValueError(), reply)["finish_reason"] == "length"


def test_stream_524(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jobs: list[w.Record]) -> None:
    cfg = w.Protocol.model_validate_json((CONFIG / "webgen-qwen.json").read_bytes())
    jobs = w.plan(tmp_path, cfg.model_copy(update={"stream": True}))
    handler = Mock(return_value=httpx.Response(524, text="sensitive gateway error"))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handler)
    path = tmp_path / "qwen.jsonl"
    with pytest.raises(SystemExit) as exc:
        w.collect(path, jobs, "offline", "test", "test", only="000039:5")
    assert not path.exists()
    assert handler.call_count == 1
    log = path.with_suffix(".failed.jsonl").read_text()
    assert json.loads(log)["http_status"] == 524
    assert "sensitive gateway error" not in log + str(exc.value)
