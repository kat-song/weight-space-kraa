# Background
This project was partly inspired by this [paper](https://rikiyat.github.io/blog/weight-space-programming) with [code](https://github.com/RikiyaT/lm_understand-logs/tree/main).

# Weight-space experiments

## Structure 
```text
weight-space-experiments/
├── scratch.ipynb
├── weight_space/
│   ├── __init__.py
│   ├── weights.py
│   ├── patches.py
│   ├── prompts.py
│   ├── llm_client.py
│   └── evaluation.py
├── data/
└── outputs/
    └── <run-id>/
        ├── prompt.txt
        ├── response.txt
        ├── patch.json
        ├── candidate_weights.npz
        ├── evaluation.json
        └── run.json
```

## Set up

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if it is
not already available. From this directory, create the environment and install
the locked dependencies:

```sh
uv sync
```

This creates `.venv` with Python 3.14. The `uv.lock` file records exact
dependency versions so another setup can use the same versions.

## Use

Run Python commands from this directory through `uv`:

```sh
uv run python your_script.py
```

You can also activate the environment in a shell:

```sh
source .venv/bin/activate
python your_script.py
deactivate
```

For a notebook in VS Code, choose the `.venv` Python 3.14 environment as its
kernel. The project includes `ipykernel` for this.

## Update dependencies

Add or remove a dependency with `uv add PACKAGE` or `uv remove PACKAGE`. These
commands update `pyproject.toml`, `uv.lock`, and the environment.

To update dependencies within the version ranges in `pyproject.toml`:

```sh
uv lock --upgrade
uv sync
```

Commit `pyproject.toml` and `uv.lock` together. Do not commit `.venv`; recreate
it with `uv sync` when needed.
