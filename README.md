# A priori assessment of task complexity for automatic software generation

[Русская версия](README.ru.md)

Which implementation choices can a model overlook when reading a software specification?
Two interpretations may list the same functions yet disagree about what happens after a user action.
This project investigates whether comparing individual decisions reveals such differences
before any application code is generated.

**Status.** The package, automated checks and local MLflow smoke test are available.
The research experiment described below is planned. The smoke test uses synthetic regression
data. Its mean squared error (MSE) only verifies the example pipeline.

## Run the checks

Use Python 3.12, Git, uv and GNU Make. Run these commands from a new checkout.

```bash
git clone --recurse-submodules https://github.com/Urtilius/nir-Apriori-assessment-of-the-complexity-of-task-formulation.git
cd nir-Apriori-assessment-of-the-complexity-of-task-formulation
uv sync --locked
uv run pre-commit install
uv lock --check
make check
```

For an existing checkout, run `git submodule update --init --recursive` before syncing.
The checks cover formatting, linting, static types and tests. They require no API key or benchmark.

## Verify the local pipeline

Run `make run` from a committed checkout. It executes the following command and prints the MLflow
run ID and MSE.

```bash
uv run python -m spec_uncertainty --config configs/smoke.yaml
```

Run `make mlflow` to inspect the default local store (`mlflow.db`). The smoke run records
the seed, commit, configuration and metric. For custom settings, see [.env.example](.env.example).
Keep local overrides in an ignored file named `.env`. Existing settings take precedence over defaults.

## Planned pilot

1. Select the shortest, median and longest English instructions from the
   [WebGen-Bench test split](https://github.com/mnluzimu/WebGen-Bench/blob/c89e0743438e458d617cebaf7a682e0e66e41049/data/test.jsonl).
   Sort by whitespace-delimited word count, then by the original string ID.
2. Before model calls, record each human-identified decision, its source phrase, alternatives,
   ambiguity or omission, and time per task. Record any use of translations and prior exposure.
3. Collect five independent interpretations per task and model with a fixed prompt and schema
   covering entities, functions, screens and assumptions. Keep the original English input.
4. Compare pairwise Jaccard distances before and after normalizing function names.
   For each decision, measure entropy among expressed choices and report coverage separately.
   If no answer states a choice, entropy is undefined.
5. Check whether grouping decisions by their observable effects reduces false merges.
   Track false splits and missed choices too. Agreement alone cannot establish correctness.

The pilot measures interpretation variability. Assessing actual generation failures will require
independent evidence about the behavior of generated software.

## Data and reproducibility

Download the linked test split as `data/test.jsonl` for the pilot. Keep source data, annotations,
raw responses and credentials outside Git. Proposed result rows in `results/` will link each metric
to a commit, configuration path, seed and MLflow run ID. Track each experiment in a GitHub issue.
See the [Git workflow](docs/git-workflow.ru.md) and [reading log](docs/reading-log.md).

## Tools and license

ChatGPT and Codex assist with translation, code, tests and documentation. The researcher reviews
the outputs and records how each tool was used. See [assistant instructions](AGENTS.md).
The project uses the [lab template](https://github.com/AnatolyPershinov/nir-mas-template).
See [LICENSE](LICENSE) for license terms.
