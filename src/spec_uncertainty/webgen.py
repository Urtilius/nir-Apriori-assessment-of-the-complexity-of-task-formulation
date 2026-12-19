"""Plan, collect and validate independent WebGen-Bench pilot interpretations."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import subprocess
import warnings
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Annotated, Any, Literal

import httpx
import openai
from pydantic import BaseModel, ConfigDict, StringConstraints

from spec_uncertainty.config import Settings

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Record = dict[str, Any]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Function(StrictModel):
    name: Text
    behavior: Text


class Interpretation(StrictModel):
    entities: list[Text]
    functions: list[Function]
    screens: list[Text]
    assumptions: list[Text]


class Protocol(StrictModel):
    endpoint: Literal["https://api.duckduck.cloud/v1/chat/completions"]
    family: Literal["qwen", "gpt"]
    model: Text
    temperature: float
    max_tokens: int
    seeds: list[int]
    system: Text
    stream: bool = False


def encode(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def unique(pairs: list[tuple[str, Any]]) -> Record:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def parse(reply: Record) -> Record:
    choices = reply["choices"]
    if len(choices) != 1 or choices[0]["finish_reason"] != "stop":
        raise ValueError("Expected one complete response")
    raw = json.loads(choices[0]["message"]["content"], object_pairs_hook=unique)
    return Interpretation.model_validate(raw).model_dump()


def plan(folder: Path, cfg: Protocol) -> list[Record]:
    tasks = json.loads((folder / "tasks.json").read_bytes())
    manual = (folder / "manual.json").read_bytes()
    labels = json.loads(manual)
    ids = ["000030", "000039", "000057"]
    if [t["id"] for t in tasks] != ids or [t["id"] for t in labels] != ids:
        raise ValueError("Unexpected task IDs or order")
    if cfg.seeds != list(range(1, 6)) or not 0 <= cfg.temperature <= 2 or cfg.max_tokens < 1:
        raise ValueError("Invalid protocol")
    system = cfg.system + "\nJSON Schema:\n" + encode(Interpretation.model_json_schema())
    jobs = []
    for task, row in zip(tasks, labels, strict=True):
        original = task["instruction"]
        if not row["finished"] or row["since"] is not None or not row["branches"]:
            raise ValueError("Incomplete human annotation")
        if any(b["place"] not in original for b in row["branches"]):
            raise ValueError("Unknown source anchor")
        if len(original.split()) != task["word_count"]:
            raise ValueError("Task length changed")
        for seed in cfg.seeds:
            request = {
                "model": cfg.model,
                "temperature": cfg.temperature,
                "max_tokens": cfg.max_tokens,
                "seed": seed,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": original},
                ],
            }
            if cfg.stream:
                request["stream"] = True
                request["stream_options"] = {"include_usage": True}
            jobs.append(
                dict(
                    id=task["id"],
                    seed=seed,
                    manual_sha256=sha(manual),
                    endpoint=cfg.endpoint,
                    request=request,
                )
            )
    return jobs


def append(path: Path, row: Record) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as out:
        out.write(encode(row) + "\n")
        out.flush()
        os.fsync(out.fileno())


def remaining(path: Path, jobs: list[Record]) -> list[Record]:
    pending = {(j["id"], j["seed"]): j for j in jobs}
    models = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line, object_pairs_hook=unique)
            job = pending.pop((row["id"], row["seed"]), None)
            if job is None or any(row[k] != v for k, v in job.items()):
                raise ValueError("Duplicate or incompatible run. Check protocol and inputs.")
            if parse(row["response"]) != row["parsed"]:
                raise ValueError("Parsed data differs from raw response")
            models.add(row["response"].get("model"))
    if len(models) > 1:
        raise ValueError("Provider returned different models. Review the series.")
    return list(pending.values())


def series_inputs(root: Path, cfg: Protocol, tokens: int | None) -> tuple[Path, Protocol]:
    """Freeze source inputs in a separate directory without copying results."""
    if tokens is None and not cfg.stream:
        return root, cfg
    if tokens is None:
        tokens = cfg.max_tokens
    if tokens < 1:
        raise ValueError("Token limit must be positive")
    folder = root / (f"series-{tokens}" + ("-stream" if cfg.stream else ""))
    folder.mkdir(exist_ok=True)
    for name in ("tasks.json", "manual.json"):
        source = (root / name).read_bytes()
        dest = folder / name
        if dest.exists():
            if dest.read_bytes() != source:
                raise ValueError(f"{name} differs from the original series snapshot")
        else:
            with dest.open("xb") as out:
                out.write(source)
    return folder, cfg.model_copy(update={"max_tokens": tokens})


def select_pending(
    path: Path, jobs: list[Record], limit: int | None, only: str | None
) -> list[Record]:
    pending = remaining(path, jobs)
    if only is None:
        return pending[:limit]
    return [j for j in pending if f"{j['id']}:{j['seed']}" == only]


class IncompleteStreamError(ValueError):
    """The provider did not send a complete sequence of events."""


def events(lines: Iterable[str]) -> Iterator[str]:
    """Collect SSE data fields, ignoring comments and keep-alive lines."""
    data: list[str] = []
    for line in lines:
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif line.startswith("event:") and line[6:].strip() == "error":
            raise IncompleteStreamError("Server error event")
    if data:
        yield "\n".join(data)


def assemble(lines: Iterable[str]) -> Record:
    """Keep the visible answer and metadata. Never treat EOF as a successful completion."""
    result: Record = {}
    parts: list[str] = []
    finish: str | None = None
    for event in events(lines):
        if event.strip() == "[DONE]":
            if not finish:
                raise IncompleteStreamError("Missing finish reason")
            result["choices"] = [
                dict(
                    index=0,
                    finish_reason=finish,
                    message=dict(role="assistant", content="".join(parts)),
                )
            ]
            return result
        chunk = json.loads(event, object_pairs_hook=unique)
        if not isinstance(chunk, dict) or chunk.get("error") is not None:
            raise IncompleteStreamError("Invalid response event")
        for field in ("model", "id", "created", "system_fingerprint", "usage"):
            if chunk.get(field) is not None:
                if field == "model" and field in result and result[field] != chunk[field]:
                    raise IncompleteStreamError("Model changed")
                result[field] = chunk[field]
        choices = chunk.get("choices", [])
        if not isinstance(choices, list) or len(choices) > 1:
            raise IncompleteStreamError("Unexpected choices")
        if not choices:
            continue
        choice = choices[0]
        if choice.get("index", 0) != 0:
            raise IncompleteStreamError("Unexpected index")
        content = (choice.get("delta") or {}).get("content")
        if content is not None and not isinstance(content, str):
            raise IncompleteStreamError("Invalid content")
        if content:
            if finish is not None:
                raise IncompleteStreamError("Content after finish")
            parts.append(content)
        reason = choice.get("finish_reason")
        if reason is not None:
            if finish is not None and finish != reason:
                raise IncompleteStreamError("Conflicting finish reasons")
            finish = reason
    raise IncompleteStreamError("Missing end marker")


def query(job: Record, key: str) -> Record:
    base_url = job["endpoint"].removesuffix("/chat/completions")
    with httpx.Client(timeout=180, follow_redirects=False) as transport:
        client = openai.OpenAI(
            api_key=key, base_url=base_url, max_retries=0, http_client=transport, timeout=180
        )
        if job["request"].get("stream"):
            with client.chat.completions.with_streaming_response.create(
                **job["request"]
            ) as response:
                print("Stream opened", flush=True)
                return assemble(response.iter_lines())
        # Keep the provider's JSON, including extra fields and its model identifier.
        raw = client.chat.completions.with_raw_response.create(**job["request"])
        result: Record = raw.http_response.json()
        return result


def failure_info(err: Exception, response: Any) -> Record:
    # Do not log SDK exception text, headers or HTTP error bodies that might echo a key.
    info: Record = {"error": type(err).__name__, "http_status": None}
    if isinstance(err, openai.APIStatusError):
        info["http_status"] = err.status_code
    elif isinstance(response, dict):
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            reason = choices[0].get("finish_reason")
            if reason in ("length", "stop", "content_filter", "tool_calls"):
                info["finish_reason"] = reason
    return info


def collect(
    path: Path,
    jobs: list[Record],
    key: str,
    run_id: str,
    commit: str,
    limit: int | None = None,
    only: str | None = None,
) -> None:
    for job in select_pending(path, jobs, limit, only):
        print(job["id"], "seed", job["seed"], flush=True)
        record = dict(
            job,
            run_id=run_id,
            commit=commit,
            timestamp=datetime.now(UTC).isoformat(),
            openai_version=openai.__version__,
            httpx_version=httpx.__version__,
        )
        started = monotonic()
        try:
            response = query(job, key)
            record["elapsed_s"] = round(monotonic() - started, 3)
            record["response"] = response
            record["parsed"] = parse(response)
        except (
            openai.APIError,
            httpx.HTTPError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            OSError,
            AttributeError,
        ) as err:
            info = failure_info(err, record.get("response"))
            info["elapsed_s"] = round(monotonic() - started, 3)
            record.update(info)
            append(path.with_suffix(".failed.jsonl"), record)
            raise SystemExit(f"Stopped. {encode(info)}") from None
        append(path, record)
        remaining(path, jobs)


def live(
    settings: Settings,
    cfg: Protocol,
    config: Path,
    path: Path,
    jobs: list[Record],
    pr: int,
    limit: int | None = None,
    only: str | None = None,
) -> None:
    import mlflow

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"]):
        raise SystemExit("Use a clean committed checkout for collection.")
    print(cfg.endpoint, cfg.model, "temperature", cfg.temperature, "max_tokens", cfg.max_tokens)
    selected = select_pending(path, jobs, limit, only)
    if not selected:
        print("No selected requests pending.")
        return
    print("Maximum requests this run:", len(selected))
    if input("Requests can incur charges. Type yes to proceed: ") != "yes":
        return
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        key = (os.getenv("LITELLM_API_KEY") or getpass.getpass("LITELLM_API_KEY: ")).strip()
    if not key:
        raise SystemExit("Missing key")
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name + "/webgen")
    with mlflow.start_run(
        run_name=f"{branch}-{cfg.family}",
        description=(
            "Independent interpretations of three WebGen-Bench tasks with fixed inputs and schema."
        ),
    ) as run:
        mlflow.set_tags(
            dict(
                stage="baseline",
                dataset="WebGen-Bench/test",
                model_family=cfg.family,
                pr=str(pr),
                commit=commit,
            )
        )
        mlflow.log_params(
            dict(
                model=cfg.model,
                temperature=cfg.temperature,
                seeds=cfg.seeds,
                max_tokens=cfg.max_tokens,
                stream=cfg.stream,
                config=str(config),
                openai_version=openai.__version__,
                httpx_version=httpx.__version__,
                request_limit=limit if limit is not None else len(selected),
                selected_job=only or "all_pending",
                series=path.parent.parent.name,
                protocol_sha256=sha(encode(jobs).encode()),
            )
        )
        mlflow.log_artifact(str(config))
        mlflow.log_dict(cfg.model_dump(), "effective-config.json")
        mlflow.log_dict(Interpretation.model_json_schema(), "schema.json")
        before = len(remaining(path, jobs))
        print("MLflow", run.info.run_id)
        try:
            collect(path, jobs, key, str(run.info.run_id), commit, limit, only)
        finally:
            after = len(remaining(path, jobs))
            print(cfg.model, "valid", len(jobs) - after, "pending", after)
            mlflow.log_metrics(
                dict(valid_this_run=before - after, valid_total=len(jobs) - after, remaining=after)
            )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["plan", "collect", "verify"])
    cli.add_argument("--config", type=Path, default=Path("configs/webgen-qwen.json"))
    cli.add_argument("--pr", type=int)
    cli.add_argument("--limit", type=int, help="Maximum new requests for this collection run")
    cli.add_argument("--series-tokens", type=int, help="Isolate a series with this token limit")
    cli.add_argument("--only", metavar="ID:SEED", help="Collect just one specific pending job")
    cli.add_argument("--stream", action="store_true", help="Use a separate streaming series")
    args = cli.parse_args()
    if args.series_tokens is not None and args.series_tokens < 1:
        cli.error("--series-tokens requires a positive integer")
    if args.only is not None and (args.step != "collect" or args.limit is not None):
        cli.error("--only requires collect without --limit")
    if args.limit is not None and (args.step != "collect" or args.limit < 1):
        cli.error("--limit requires collect and a positive integer")
    settings = Settings()
    cfg = Protocol.model_validate_json(args.config.read_bytes())
    if args.stream:
        cfg = cfg.model_copy(update={"stream": True})
    folder, cfg = series_inputs(settings.data_dir / "pilot", cfg, args.series_tokens)
    print("Series", folder, "max_tokens", cfg.max_tokens)
    jobs = plan(folder, cfg)
    if args.only is not None and args.only not in {f"{j['id']}:{j['seed']}" for j in jobs}:
        cli.error("Unknown ID:SEED")
    path = folder / "runs" / f"{cfg.family}.jsonl"
    left = remaining(path, jobs)
    print(cfg.model, "valid", len(jobs) - len(left), "pending", len(left))
    if args.step == "plan":
        preview = folder / f"plan-{cfg.family}.jsonl"
        preview.write_text("".join(encode(j) + "\n" for j in jobs), encoding="utf-8")
        print(preview, sha(encode(jobs).encode()))
    elif args.step == "verify" and left:
        raise SystemExit("Incomplete series")
    elif args.step == "collect" and left:
        if not select_pending(path, jobs, args.limit, args.only):
            print("Selected request already complete.")
            return
        if not args.pr or args.pr < 1:
            cli.error("Supply the experiment PR number with --pr")
        path.parent.mkdir(exist_ok=True)
        lock = path.with_suffix(".lock")
        lock.touch(exist_ok=False)
        try:
            live(settings, cfg, args.config, path, jobs, args.pr, args.limit, args.only)
        finally:
            lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
