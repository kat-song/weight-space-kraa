"""Score read answers and measure ground truth by running the network.

Ground truth follows the blog's Exp 3 definitions (exp3_language/README.md):
- induct: on a random 40-character string repeated twice, mean attention from each
  position of the second copy to the character right after the same position in
  the first copy. Copy heads: induct > 0.2.
- prev: mean attention to the previous character on held-out text.
- dist: mean look-back distance on held-out text.
Chess additions: share of attention on '.' and on ' ' characters.
"""

from __future__ import annotations

import re

import numpy as np

HEAD_LABELS = ("previous", "local", "broad", "copy", "unclear")


# --- parsing --------------------------------------------------------------------


def parse_final_answer(text: str, choice_key: str) -> dict:
    """choice_key is 'corpus' for Exp 3 and 'dataset' for the chess port."""
    labels = {}
    for m in re.finditer(r"\b(L\d+H\d+)\**\s*[:\-–—]?\s*\**\s*'?(previous|local|broad|copy|unclear)", text, flags=re.I):
        labels.setdefault(m.group(1).upper(), m.group(2).lower())
    choice = re.search(rf"^\s*\**{choice_key}\**\s*:\s*\**\s*([\w\-]+)", text, flags=re.I | re.M)
    probs_line = re.search(r"^\s*\**probabilities\**\s*:(.*)$", text, flags=re.I | re.M)
    probs = {}
    if probs_line:
        for k, v in re.findall(r"([\w\- ]+?)\s*=\s*([0-9.]+)", probs_line.group(1)):
            probs[k.strip().strip(";").strip()] = float(v)
    order = re.search(r"^\s*\**order\**\s*:\s*\**\s*(as is|shuffled)", text, flags=re.I | re.M)
    return {
        "choice": choice.group(1).lower() if choice else None,
        "order": order.group(1).lower() if order else None,
        "probabilities": probs,
        "head_labels": labels,
    }


def score(parsed: dict, truth_choice: str, head_truth: dict, copy_cutoff: float = 0.2) -> dict:
    true_copy = sorted(h for h, s in head_truth.items() if s["induct"] > copy_cutoff)
    named = sorted(h for h, lab in parsed["head_labels"].items() if lab == "copy")
    tp = len(set(true_copy) & set(named))
    return {
        "choice_correct": parsed["choice"] == truth_choice,
        "p_true": parsed["probabilities"].get(truth_choice),
        "true_copy_heads": true_copy,
        "copy_named": named,
        "copy_precision": tp / len(named) if named else None,
        "copy_recall": tp / len(true_copy) if true_copy else None,
        "heads_labelled": len(parsed["head_labels"]),
        "heads_expected": len(head_truth),
    }


# --- ground truth ---------------------------------------------------------------


def _ln(x, w, b=None):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    y = (x - mu) / np.sqrt(var + 1e-5) * w
    return y + b if b is not None else y


def _gelu_np(z):
    # Exact GELU via numpy only (Abramowitz-Stegun erf, |error| < 1.5e-7).
    s = np.sign(z / np.sqrt(2))
    x = np.abs(z / np.sqrt(2))
    t = 1 / (1 + 0.3275911 * x)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = s * (1 - poly * np.exp(-x * x))
    return 0.5 * z * (1 + erf)


def _gelu_tanh(z):
    # GPT-2's "gelu_new" (tanh approximation).
    return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))


_ACTS = {"gelu": _gelu_np, "gelu_tanh": _gelu_tanh, "relu": lambda z: np.maximum(0.0, z)}


def _lin(h, p, w, b):
    y = h @ p[w].T
    return y + p[b] if b in p else y


def forward(p: dict, ids: list[int], n_layer: int, n_head: int, mlp: str = "gelu") -> tuple[np.ndarray, np.ndarray]:
    """Run the network (ground truth only; never available to the reader).
    Bias tensors (b_q, b_k, b_v, b_o, b_fc, b_proj, ln*_b, lnf_b) are used when present.
    Returns attention (n_layer, n_head, n, n) and logits (n, vocab)."""
    x = p["tok_emb"][ids] + p["pos_emb"][: len(ids)]
    n, d = x.shape
    hd = d // n_head
    mask = np.triu(np.full((n, n), -np.inf), 1)
    pats = np.zeros((n_layer, n_head, n, n), dtype=np.float32)
    act = _ACTS[mlp]
    for l in range(n_layer):
        h = _ln(x, p[f"ln1_w.{l}"], p.get(f"ln1_b.{l}"))
        q, k, v = (_lin(h, p, f"W_{c}.{l}", f"b_{c}.{l}") for c in "qkv")
        out = np.zeros_like(x)
        for j in range(n_head):
            s = slice(j * hd, (j + 1) * hd)
            a = q[:, s] @ k[:, s].T / np.sqrt(hd) + mask
            a = np.exp(a - a.max(-1, keepdims=True))
            a /= a.sum(-1, keepdims=True)
            pats[l, j] = a
            out[:, s] = a @ v[:, s]
        x = x + _lin(out, p, f"W_o.{l}", f"b_o.{l}")
        h = _ln(x, p[f"ln2_w.{l}"], p.get(f"ln2_b.{l}"))
        x = x + _lin(act(_lin(h, p, f"W_fc.{l}", f"b_fc.{l}")), p, f"W_proj.{l}", f"b_proj.{l}")
    logits = _ln(x, p["lnf_w"], p.get("lnf_b")) @ p.get("W_out", p["tok_emb"]).T
    return pats, logits


def attention_patterns(p: dict, ids: list[int], n_layer: int, n_head: int, mlp: str = "gelu") -> np.ndarray:
    """Attention only, shape (n_layer, n_head, n, n). See `forward`."""
    return forward(p, ids, n_layer, n_head, mlp)[0]


def head_ground_truth(
    p: dict,
    vocab: str,
    held_out_texts: list[str],
    n_layer: int,
    n_head: int,
    prefix: str = "",
    rand_vocab: str | None = None,
    seed: int = 0,
    mlp: str = "gelu",
    n_random: int = 8,
) -> dict:
    rng = np.random.default_rng(seed)
    idx = {c: i for i, c in enumerate(vocab)}
    stats = {f"L{l}H{h}": {"prev": [], "dist": [], "induct": [], "dot": [], "space": []} for l in range(n_layer) for h in range(n_head)}

    for text in held_out_texts:
        ids = [idx[c] for c in text]
        pats = attention_patterns(p, ids, n_layer, n_head, mlp)
        n = len(ids)
        rows = np.arange(1, n)
        back = np.arange(n)[None, :] - np.arange(n)[:, None]  # j - i (<= 0 under the causal mask)
        dot_mask = np.array([c == "." for c in text])
        sp_mask = np.array([c == " " for c in text])
        for l in range(n_layer):
            for h in range(n_head):
                a = pats[l, h]
                s = stats[f"L{l}H{h}"]
                s["prev"].append(float(a[rows, rows - 1].mean()))
                s["dist"].append(float((a * -back).sum(-1)[1:].mean()))
                s["dot"].append(float(a[1:, dot_mask].sum(-1).mean()))
                s["space"].append(float(a[1:, sp_mask].sum(-1).mean()))

    chars = rand_vocab or vocab
    for _ in range(n_random):
        r = "".join(rng.choice(list(chars), 40))
        text = prefix + r + r
        ids = [idx[c] for c in text]
        pats = attention_patterns(p, ids, n_layer, n_head, mlp)
        off = len(prefix)
        second = np.arange(off + 40, off + 80)
        target = second - 40 + 1  # the character right after the same position in the first copy
        for l in range(n_layer):
            for h in range(n_head):
                stats[f"L{l}H{h}"]["induct"].append(float(pats[l, h][second, target].mean()))

    return {k: {m: round(float(np.mean(v)), 3) for m, v in s.items() if v} for k, s in stats.items()}
