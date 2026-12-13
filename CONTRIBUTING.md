# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
make setup          # editable install with ml, app, viz and dev extras
cp .env.example .env
pip install pre-commit && pre-commit install   # optional: ruff + hygiene checks on every commit
```

## Workflow

1. Branch from `main`: `git checkout -b feat/<short-name>`.
2. Keep changes small and focused; one logical change per commit, imperative subject line.
3. Before pushing: `make format lint test` must pass (CI runs `ruff` and `pytest`).
4. Open a pull request describing *what* changed, *why*, and how it was verified
   (commands run, metrics before/after for modeling changes).

## Conventions

* Code lives in `src/deltacoach/`; every CLI is a module with a `main()` and is listed in
  `pyproject.toml` / the `Makefile`.
* All file locations come from `deltacoach.paths`; never hard-code paths.
* Log with `deltacoach.log.get_logger(__name__)`, not `print`, in library code.
* Unit tests must not need a GPU or network: fake the Reddit client, use tiny synthetic data.
* Never commit `.env`, `data/`, `checkpoints/` or prediction files.
* Modeling changes: report validation metrics and keep the 2026 test set untouched for
  model selection (choose checkpoints on `val` only).
