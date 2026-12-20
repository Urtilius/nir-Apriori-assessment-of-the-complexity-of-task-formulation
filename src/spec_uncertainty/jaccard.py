"""Reproducible, offline comparison of function names in the WebGen-Bench pilot."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import unicodedata
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

import mlflow
from pydantic import BaseModel, ConfigDict

from spec_uncertainty import webgen
from spec_uncertainty.config import Settings

Row = dict[str, Any]
STAGES = ("raw", "format", "normalized")


class Dictionary(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    version: str
    tasks: dict[str, dict[str, list[str]]]


def spelling(name: str) -> str:
    name = unicodedata.normalize("NFKC", name).casefold()
    return re.sub(r"[\s_-]+", " ", name).strip()


def lookup(groups: dict[str, list[str]]) -> dict[str, str]:
    table = {}
    for canonical, aliases in groups.items():
        for label in [canonical, *aliases]:
            if not label or spelling(label) != label or label in table:
                raise ValueError(f"Empty, unformatted or ambiguous dictionary entry: {label!r}")
            table[label] = canonical
    return table


def distance(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a ^ b) / len(union) if union else 0.0


def compare(rows: list[Row], rules: Dictionary) -> tuple[list[Row], list[Row], list[Row]]:
    """One vote per distinct function label, ten unordered pairs per task."""
    keys = [(r["id"], r["seed"]) for r in rows]
    expected = {(task, seed) for task in rules.tasks for seed in range(1, 6)}
    if not expected or set(keys) != expected or len(keys) != len(expected):
        raise ValueError("Expected seeds 1-5 exactly once per task in the dictionary")
    details: list[Row] = []
    pairs: list[Row] = []
    unknown: set[tuple[str, str]] = set()
    for task, groups in sorted(rules.tasks.items()):
        table = lookup(groups)
        sets: dict[int, dict[str, set[str]]] = {}
        for record in sorted((r for r in rows if r["id"] == task), key=lambda r: r["seed"]):
            seed = record["seed"]
            sets[seed] = {s: set() for s in STAGES}
            for fn in record["parsed"]["functions"]:
                name = fn["name"]
                token = spelling(name)
                if token not in table:
                    unknown.add((task, token))
                    continue
                labels = {"raw": name, "format": token, "normalized": table[token]}
                for stage, label in labels.items():
                    sets[seed][stage].add(label)
                details.append(
                    dict(
                        task=task,
                        seed=seed,
                        **labels,
                        behavior=fn["behavior"],
                        source_run_id=record["run_id"],
                    )
                )
        for i, j in combinations(sorted(sets), 2):
            pair: Row = dict(task=task, seed_a=i, seed_b=j)
            for stage in STAGES:
                a, b = sets[i][stage], sets[j][stage]
                pair[stage] = distance(a, b)
                pair[stage + "_intersection"] = len(a & b)
                pair[stage + "_union"] = len(a | b)
                pair[stage + "_only_a"] = sorted(a - b)
                pair[stage + "_only_b"] = sorted(b - a)
            pair["reduction"] = pair["raw"] - pair["normalized"]
            pairs.append(pair)
    if unknown:
        raise ValueError(f"Review unmapped labels in a new dictionary version: {sorted(unknown)}")
    summaries = []
    for task in [*sorted(rules.tasks), "all"]:
        subset = [p for p in pairs if task == "all" or p["task"] == task]
        values = {stage: mean(p[stage] for p in subset) for stage in (*STAGES, "reduction")}
        summaries.append(
            dict(
                task=task,
                pairs=len(subset),
                **values,
                identical_normalized=sum(p["normalized"] == 0 for p in subset),
            )
        )
    return summaries, pairs, details


def cell(value: Any) -> Any:
    if isinstance(value, list):
        return webgen.encode(value)
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def save_csv(path: Path, rows: list[Row], fields: list[str] | None = None) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: cell(v) for k, v in row.items()})


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def run(settings: Settings, config: Path, dictionary: Path, tokens: int, pr: int) -> Path:
    if git("status", "--porcelain"):
        raise SystemExit("Commit changes before analysis to preserve provenance")
    commit = git("rev-parse", "HEAD")
    cfg = webgen.Protocol.model_validate_json(config.read_bytes()).model_copy(
        update={"max_tokens": tokens, "stream": True}
    )
    folder = settings.data_dir / "pilot" / f"series-{tokens}-stream"
    path = folder / "runs" / f"{cfg.family}.jsonl"
    jobs = webgen.plan(folder, cfg)
    source = path.read_bytes()
    if webgen.remaining(path, jobs):
        raise ValueError("Incomplete series. Verify collection first.")
    if source != path.read_bytes():
        raise ValueError("Journal changed during validation")
    rows = [
        json.loads(line, object_pairs_hook=webgen.unique) for line in source.decode().splitlines()
    ]
    if any(r["response"].get("model") != cfg.model for r in rows):
        raise ValueError("Returned model does not match the requested model")
    mapping = dictionary.read_bytes()
    rules = Dictionary.model_validate(json.loads(mapping, object_pairs_hook=webgen.unique))
    summary, pairs, details = compare(rows, rules)
    meta: Row = dict(
        commit=commit,
        config=config.as_posix(),
        model=cfg.model,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        stream=cfg.stream,
        seeds=cfg.seeds,
        seed=settings.seed,
        series=folder.name,
        dictionary=dictionary.as_posix(),
        dictionary_version=rules.version,
        dictionary_sha256=webgen.sha(mapping),
        journal_sha256=webgen.sha(source),
        collection_run_ids=sorted({r["run_id"] for r in rows}),
        collection_commits=sorted({r["commit"] for r in rows}),
        pr=pr,
    )
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name + "/jaccard")
    with mlflow.start_run(
        run_name=git("branch", "--show-current") + "-jaccard-" + cfg.family,
        description="Within-task Jaccard distances for three label representations. "
        "A task-specific dictionary was derived from the Qwen pilot.",
    ) as active:
        rid = str(active.info.run_id)
        mlflow.set_tags(
            dict(
                stage="baseline",
                dataset="WebGen-Bench/test",
                model_family=cfg.family,
                pr=str(pr),
                commit=commit,
            )
        )
        mlflow.log_params(meta)
        mlflow.log_artifact(str(dictionary))
        mlflow.log_artifact(str(config))
        mlflow.log_dict(cfg.model_dump(), "effective-config.json")
        mlflow.log_metrics(
            {
                f"{key}_{r['task']}": float(value)
                for r in summary
                for key, value in r.items()
                if key != "task"
            }
        )
        out = folder / "jaccard" / cfg.family / rid
        out.mkdir(parents=True, exist_ok=False)
        meta["run_id"] = rid
        for group in (summary, pairs, details):
            for row in group:
                row["analysis_run_id"] = rid
        for name, group in [("summary", summary), ("pairs", pairs), ("mapping", details)]:
            fields = (
                None
                if group
                else [
                    "task",
                    "seed",
                    "raw",
                    "format",
                    "normalized",
                    "behavior",
                    "source_run_id",
                    "analysis_run_id",
                ]
            )
            save_csv(out / f"{name}.csv", group, fields)
        report = {"meta": meta, "summary": summary, "pairs": pairs, "mapping": details}
        (out / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        mlflow.log_artifact(str(out / "summary.csv"))
        mlflow.log_artifact(str(out / "pairs.csv"))
        mlflow.log_dict(meta, "provenance.json")
        results = settings.results_dir / "jaccard" / f"run-{rid}.json"
        results.parent.mkdir(parents=True, exist_ok=True)
        results.write_text(
            json.dumps({"meta": meta, "summary": summary}, indent=2) + "\n", encoding="utf-8"
        )
        print("MLflow", rid)
        print("task      raw      format   normalized")
        for r in summary:
            print(f"{r['task']:8} {r['raw']:.6f} {r['format']:.6f} {r['normalized']:.6f}")
        print("Summary:", results)
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/webgen-qwen.json"))
    parser.add_argument("--dictionary", type=Path, default=Path("configs/jaccard-v1.json"))
    parser.add_argument("--series-tokens", type=int, default=8192)
    parser.add_argument("--pr", type=int, required=True)
    args = parser.parse_args()
    if min(args.series_tokens, args.pr) < 1:
        parser.error("Use positive values for --pr and --series-tokens")
    print("Details:", run(Settings(), args.config, args.dictionary, args.series_tokens, args.pr))


if __name__ == "__main__":
    main()
