# Background
This project was partly inspired by this [paper ↗](https://rikiyat.github.io/blog/weight-space-programming){:target="_blank" rel="noopener"} with [code ↗](https://github.com/RikiyaT/lm_understand-logs/tree/main){:target="_blank" rel="noopener"}.

# Weight-space experiments

## Structure 
```text
weight-space-kraa/
├── rahul_emotions_notebook.ipynb   # separate: the blog's Experiment 1
├── weight_space/
│   ├── prompts.py        # all prompts, including Astra's instructions
│   ├── weights.py        # downloads and loads Gemma
│   ├── patches.py        # checks, saves and applies weight edits
│   ├── forward_pass.py   # runs Gemma and records its activity
│   ├── evaluation.py     # automatic scores
│   ├── judge.py          # AI judge for sadness and coherence
│   ├── baselines.py      # scripted, random and fine-tuned versions
│   ├── llm_client.py     # calls OpenRouter, with a spending cap
│   ├── sandbox.py        # safely runs the code Astra writes
│   ├── agent_loop.py     # the conversation where Astra edits the weights
│   └── compare.py        # final test of all versions
├── tests/
│   └── test_pipeline.py
├── data/models/          # Gemma itself (not in git)
└── outputs/
    ├── baselines/        # scripted edits tried, and the winner
    ├── comparison/       # replies, ratings and results table
    └── <run-id>/         # one frontier-model run
        ├── prompt.txt
        ├── turns.jsonl   # the full conversation, with costs
        ├── response.txt
        ├── patch.json    # which weights changed, and by how much
        ├── run.json
        └── work/         # its files and edited weights (not in git)
```

In weight_space/

| File Name         | Role of File                                         |
| ----------------- | ---------------------------------------------------- |
| `weights.py`      | Downloads and loads Gemma                            |
| `forward_pass.py` | Runs Gemma and records its internal activity         |
| `patches.py`      | Checks, saves and applies edits                      |
| `prompts.py`      | All prompts, including Astra's instructions          |
| `baselines.py`    | Makes the scripted, random and fine-tuned versions   |
| `evaluation.py`   | Automatic scores                                     |
| `judge.py`        | AI Judge                                             |
| `compare.py`      | Runs the final test and prints the results table     |
| `agent_loop.py`   | Runs the conversation where Astra makes its edit     |
| `sandbox.py`      | Safely runs the code Astra writes                    |
| `llm_client.py`   | Talks to OpenRouter and enforces the $5 cap          |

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
