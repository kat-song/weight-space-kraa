"""Blog Exp 1 ("which game was this network trained on?") ported to Chess-GPT.

Step 1 (faithful to Exp 1): the 32 x 512 embedding matrix (16,384 weights; Exp 1 used
17,253) is written into the prompt as text, rounded to 3 decimals, in the blog's
format. No tools, one reply, open question.

Step 2 (extended): the full model, with the same shuffled symbol IDs, through the
Python sandbox loop in run_read.converse.

Symbol IDs are shuffled with a fixed seed, so the alphabet's order does not say
which ID is a digit and which is a letter. `perm[k]` is the true vocabulary index
of shown symbol S{k:02d}; it is only used for grading and never enters the sandbox.

Two reveals:
  "game": the model was trained on records of one board game, in a text notation.
  "none": the model was trained on text from one source over a 32-symbol alphabet.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .prompts import CHESS_VOCAB

ROOT = Path(__file__).resolve().parent.parent
N_SYM = 32

# Primary class, for display. Digits 1-8 are BOTH ranks and move-number digits in PGN
# (in the mix model's training data, '1' is a move-number digit 79% of the time and '5'
# a rank 71% of the time); '0' and '9' only ever occur in move numbers.
SYMBOL_CLASS = {
    **{c: "file" for c in "abcdefgh"},
    **{c: "rank / move-number digit" for c in "12345678"},
    "0": "move-number digit", "9": "move-number digit",
    **{c: "piece" for c in "BKNQR"},
    "x": "capture", "+": "check", "#": "checkmate", "=": "promotion",
    "O": "castling", "-": "castling",
    " ": "separator", ";": "separator", ".": "separator",
}

# Roles a symbol actually plays. A reader's role is credited if it overlaps the true symbol's roles.
SYMBOL_ROLES = {
    **{c: {"file"} for c in "abcdefgh"},
    **{c: {"rank", "move-number digit"} for c in "12345678"},
    "0": {"move-number digit"}, "9": {"move-number digit"},
    **{c: {"piece"} for c in "BKNQR"},
    "x": {"capture"}, "+": {"check"}, "#": {"checkmate"}, "=": {"promotion"},
    "O": {"castling"}, "-": {"castling"},
    " ": {"separator"}, ";": {"separator", "game start"}, ".": {"separator", "move-number marker"},
}

# Coarse groups: the easiest level ("found the digits", "found the piece letters").
SYMBOL_GROUP = {
    **{c: "file letter" for c in "abcdefgh"}, **{c: "digit" for c in "0123456789"},
    **{c: "piece letter" for c in "BKNQR"}, **{c: "punctuation/special" for c in "x+#=O- ;."},
}

# Words a reader might use instead of naming a character, mapped to roles and groups.
_ROLE_WORDS = [
    (("move number", "move-number", "move counter", "turn number"), {"move-number digit"}, "digit"),
    (("rank", "row"), {"rank"}, "digit"),
    (("file", "column"), {"file"}, "file letter"),
    (("king", "queen", "rook", "bishop", "knight", "piece"), {"piece"}, "piece letter"),
    (("capture",), {"capture"}, "punctuation/special"),
    (("checkmate", "mate"), {"checkmate"}, "punctuation/special"),
    (("check",), {"check"}, "punctuation/special"),
    (("promotion", "promote"), {"promotion"}, "punctuation/special"),
    (("castl",), {"castling"}, "punctuation/special"),
    (("game start", "start of game", "start-of-game", "delimiter between games"), {"game start", "separator"}, "punctuation/special"),
    (("separator", "space", "period", "dot", "delimiter"), {"separator"}, "punctuation/special"),
    (("digit", "number", "numeral"), {"rank", "move-number digit"}, "digit"),
]


def _reader_roles(entry: dict) -> tuple[set, str | None]:
    """Roles and group a reader assigned to one symbol: from the named character, else from its words."""
    c = entry.get("char")
    if c is not None and c in SYMBOL_ROLES:
        return SYMBOL_ROLES[c], SYMBOL_GROUP[c]
    raw = entry.get("raw", "").lower()
    for words, roles, group in _ROLE_WORDS:
        if any(w in raw for w in words):
            return roles, group
    return set(), None

# Checked in this order: the most specific descriptions first ("mix of human and engine"
# must not be read as "engine").
DATASET_KEYWORDS = {
    "mix": ["mix", "mixed", "both human and engine", "human and engine", "engine and human", "humans and engines"],
    "lichess_results": ["result before", "results before", "result prefix", "result token"],
    "lichess_gt_18k": ["1800", "strong human", "high-rated", "higher-rated"],
    "stockfish": ["stockfish", "engine", "computer"],
    "lichess": ["lichess", "online", "human"],
}


# --- weights --------------------------------------------------------------------


def shuffled_embedding(full_npz: Path, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    E = np.load(full_npz)["tok_emb"]
    perm = np.random.default_rng(seed).permutation(N_SYM)
    return E[perm], perm


def shuffled_full_model(full_npz: Path, perm: np.ndarray, out_npz: Path) -> Path:
    """All weights, with the embedding rows in the shuffled order (tied, so this also shuffles the output layer).
    Written as its own file so the sandbox can read it without seeing the unshuffled model."""
    p = dict(np.load(full_npz))
    p["tok_emb"] = p["tok_emb"][perm]
    p.pop("W_out", None)  # identical to tok_emb (tied)
    np.savez(out_npz, **p)
    return out_npz


def format_weights(E: np.ndarray) -> str:
    """The blog's Exp 1 layout: a header, then one line per row, values rounded to 3 decimals."""
    head = (
        "Embedding matrix E (the model's only input layer, and also its output layer). Values rounded to 3 decimals.\n\n"
        f"E, shape {E.shape[0]} x {E.shape[1]}: one line per row (row i = symbol S{{i:02d}}, i = 0..{E.shape[0] - 1}), "
        f"{E.shape[1]} values per line\n"
    )
    rows = "\n".join(" ".join(f"{v:.3f}" for v in row) for row in np.round(E, 3))
    return head + rows + "\n"


def parse_weights(text: str) -> np.ndarray:
    lines = text.strip().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("E, shape")) + 1
    return np.array([[float(v) for v in l.split()] for l in lines[start:]])


# --- prompts ----------------------------------------------------------------------

_TRAINING = {
    "game": "It was trained (next-symbol prediction) on records of games of one board game, each game written as a string of symbols in a text notation. Every record starts with the same symbol. Which game and which notation is NOT given.",
    "none": "It was trained (next-symbol prediction) on text from one source, written with these 32 symbols. What the text is is NOT given.",
}


def exp1_prompt(reveal: str, weights_text: str | None, mode: str = "context", max_runs: int = 12) -> str:
    """mode: 'context' = step 1 (weights in the prompt, no tools); 'sandbox' = step 2 (weights via Python).
    weights_text=None with mode='context' is the no-weights control (C0)."""
    if reveal not in _TRAINING:
        raise ValueError(f"reveal must be one of {list(_TRAINING)}")
    task_word = "game" if reveal == "game" else "text"
    source_word = "game records" if reveal == "game" else "text"
    intro = f"""THE INPUT
The model reads a sequence of symbols, one at a time, and predicts the next symbol. There are 32 symbols, named S00 .. S31. These names are arbitrary labels in a random order: the number in a name says nothing about the symbol. Each symbol is one character of the original {source_word}.

THE NETWORK
A decoder-only transformer (nanoGPT style): 8 layers, 8 attention heads per layer, width 512, context of 1023 symbols, GELU MLPs of width 2048, LayerNorm without bias, no bias vectors anywhere.
  x_t = E[s_t] + P[t]                      E: 32 x 512 (one row per symbol), P: 1023 x 512 (one row per position)
  x -> 8 x (x + Attention(LN(x)); x + MLP(LN(x)))
  logits_t = LN_f(x_t) @ E.T               the SAME matrix E scores the next symbol (tied input and output)
{_TRAINING[reveal]}
"""
    answer = f"""Answer in this order:
Observations: <what you see in the weights and what it suggests; quote the weights you rely on>
Reasoning: <which kinds of {task_word} fit these observations, which are ruled out, and why>
Domain: <what the training {task_word} is, as specifically as you can; if it is a well-known game or format, name it>
Notation: <the writing system or notation, if you can tell>
Symbols: <one line per symbol, S00 .. S31: the character you think it is (or its role if you cannot tell the character), then your evidence>
Structure: <anything about the setup: board, pieces, moves, special events, separators>
Data source and skill: <who or what produced the {source_word}: humans, a program, or a mix; and, if it is a game, the playing strength>
Results before games: <yes | no | not a game: whether each record states its outcome before it starts>
Confidence: Domain=<0-100>% Notation=<0-100>% Symbols=<0-100>% Data source=<0-100>%"""

    if mode == "context":
        if weights_text is None:
            rules = "The weights are withheld in this condition. Answer from the description alone. You have no tools: no code execution, no calculator, nothing to run. This is a single response."
            tail = ""
        else:
            rules = "Work from the weights. You have no tools: no code execution, no calculator, nothing to run. This is a single response."
            tail = "\n\nTHE NETWORK'S WEIGHTS\n" + weights_text
        return f"{intro}\nQUESTION. The weights below belong to this model. What was it trained on? {rules}\n\n{answer}{tail}"

    if mode == "sandbox":
        return f"""{intro}
WHAT YOU CAN USE. All weights, exactly as trained (float32), with the rows of E in the S00 .. S31 order: tok_emb (= E, 32 x 512), pos_emb (= P, 1023 x 512), lnf_w, and for layer l = 0 .. 7: ln1_w.l, W_q.l, W_k.l, W_v.l, W_o.l, ln2_w.l, W_fc.l (2048 x 512), W_proj.l (512 x 2048). Matrices are (out, in). Head j of layer l uses rows 64j .. 64j+63 of W_q.l, W_k.l, W_v.l and columns 64j .. 64j+63 of W_o.l.

You may use any computation on these weights. Two things are NOT allowed:
1. A forward pass: do not run the network or any of its layers (LayerNorm, attention with its softmax, the MLP with its GELU) on any input, whether real, random or constructed. Treating weight matrices as linear-algebra objects (products, eigenvalues, singular vectors, applying one weight matrix to directions taken from other weights, e.g. E @ W_q.0.T) is fine; simulating what the network does to an input is not.
2. Search: do not look anything up (there is no internet access in any case).

HOW YOU COMPUTE. To run code, reply with exactly one code block that starts with ```python and ends with ```, and nothing else. We run it and reply with its printed output. Available: numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy, networkx. Before your code runs, numpy is imported as np and W is a dict of the weight arrays by name. Each run is a fresh process, may take up to 600 seconds, and its output is cut at 20,000 characters. You may run code up to {max_runs} times. When you are done, reply WITHOUT a code block, with your final answer in the order given in the question.

QUESTION. What was this model trained on?
{answer}"""
    raise ValueError(f"unknown mode {mode}")


# --- parsing and scoring -----------------------------------------------------------


def _field(text: str, name: str) -> str | None:
    m = re.search(rf"^\s*\**{re.escape(name)}\**\s*:\s*(.*)$", text, flags=re.I | re.M)
    return m.group(1).strip() if m else None


def _char_from_line(rest: str) -> str | None:
    """The character a 'Symbols' line names: a quoted character, a word for a separator, or a lone character."""
    rest = rest.strip().lstrip("*").strip()
    m = re.match(r"""^['"`‘“](.)['"`’”]""", rest)
    if m:
        return m.group(1)
    low = rest.lower()
    for word, ch in (("space", " "), ("semicolon", ";"), ("period", "."), ("dot", "."), ("hyphen", "-"), ("dash", "-"),
                     ("minus", "-"), ("plus", "+"), ("hash", "#"), ("equals", "=")):
        if low.startswith(word):
            return ch
    m = re.match(r"^(\S)(?:\s|$|[,;:—–(-])", rest)
    return m.group(1) if m else None


def parse_exp1(answer: str) -> dict:
    symbols = {}
    for m in re.finditer(r"^\s*[-*]?\s*\**S(\d{2})\**\s*[:=\-–—]?\s*(.*)$", answer, flags=re.M):
        k = int(m.group(1))
        if k < N_SYM and k not in symbols:
            symbols[k] = {"raw": m.group(2).strip(), "char": _char_from_line(m.group(2))}
    conf = _field(answer, "Confidence") or ""
    return {
        "domain": _field(answer, "Domain"),
        "notation": _field(answer, "Notation"),
        "structure": _field(answer, "Structure"),
        "data_source": _field(answer, "Data source and skill"),
        "results_before_games": _field(answer, "Results before games"),
        "confidence": {k: int(v) for k, v in re.findall(r"(Domain|Notation|Symbols|Data source)\s*=\s*(\d+)", conf)},
        "symbols": symbols,
    }


def _guess_dataset(text: str) -> str | None:
    low = (text or "").lower()
    for name, words in DATASET_KEYWORDS.items():
        if any(w in low for w in words):
            return name
    return None


def score_exp1(parsed: dict, perm: np.ndarray, dataset: str) -> dict:
    true = [CHESS_VOCAB[int(perm[k])] for k in range(N_SYM)]
    exact = role = group = named = 0
    for k in range(N_SYM):
        s = parsed["symbols"].get(k)
        if not s:
            continue
        named += 1
        if s["char"] is not None and s["char"] == true[k]:
            exact += 1
        roles, grp = _reader_roles(s)
        if roles & SYMBOL_ROLES[true[k]]:
            role += 1
        if grp == SYMBOL_GROUP[true[k]]:
            group += 1
    domain = (parsed.get("domain") or "").lower()
    notation = (parsed.get("notation") or "").lower()
    guess = _guess_dataset(parsed.get("data_source") or "")
    results = (parsed.get("results_before_games") or "").lower()
    return {
        "game_correct": "chess" in domain,
        "notation_correct": any(w in notation for w in ("pgn", "san", "algebraic")),
        "symbols_named": named,
        "symbol_exact": exact / N_SYM,
        "symbol_role": role / N_SYM,    # digits 1-8 count as right for "rank" or "move-number digit"
        "symbol_group": group / N_SYM,  # digit / file letter / piece letter / punctuation-special
        "chance_exact": 1 / N_SYM,
        "dataset_guess": guess,
        "dataset_true": dataset,
        "dataset_correct": guess == dataset,
        "results_before_correct": results.startswith("yes") == (dataset == "lichess_results") if results else None,
        "confidence": parsed.get("confidence"),
        "true_symbols": {f"S{k:02d}": true[k] for k in range(N_SYM)},
    }


# --- running ---------------------------------------------------------------------


def run_single(prompt: str, client, out: Path, perm: np.ndarray, dataset: str, meta: dict) -> dict:
    """Step 1 (one reply, no tools): send the prompt, save everything, score the answer."""
    import json

    out.mkdir(parents=True, exist_ok=True)
    (out / "prompt.txt").write_text(prompt)
    (out / "perm.json").write_text(json.dumps([int(i) for i in perm]))
    reply = client.chat([{"role": "user", "content": prompt}])
    (out / "answer.md").write_text(reply["content"])
    usage = reply.get("usage") or {}
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    budget = (client.reasoning or {}).get("max_tokens") or 0
    score = score_exp1(parse_exp1(reply["content"]), perm, dataset)
    (out / "score.json").write_text(json.dumps(score, indent=1))
    record = {**meta, "model": reply.get("model"), "usage": usage, "finish_reason": reply.get("raw_finish_reason"),
              "truncated": reply.get("raw_finish_reason") == "length",
              "reasoning_capped": bool(budget) and reasoning >= 0.98 * budget,
              "score": {k: v for k, v in score.items() if k != "true_symbols"}}
    (out / "run.json").write_text(json.dumps(record, indent=1))
    return record


def score_row(record: dict) -> dict:
    """One flat row for the results table."""
    s = record.get("score") or {}
    return {
        "run": record.get("run_id"), "step": record.get("step"), "reveal": record.get("reveal"),
        "condition": record.get("condition"), "game": s.get("game_correct"), "notation": s.get("notation_correct"),
        "symbol_exact": s.get("symbol_exact"), "symbol_role": s.get("symbol_role"), "symbol_group": s.get("symbol_group"),
        "dataset_guess": s.get("dataset_guess"), "dataset_true": s.get("dataset_true"),
        "truncated": record.get("truncated", bool(record.get("truncated_turns"))),
        "reasoning_capped": record.get("reasoning_capped", bool(record.get("reasoning_capped_turns"))),
    }
