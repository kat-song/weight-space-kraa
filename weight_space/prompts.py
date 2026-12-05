"""Build the first message for each read experiment.

`exp3_message` is the blog's exact Exp 3 message (fetched from its public logs),
with only the run limit changed when a dry run uses fewer runs.

`chess_message` ports that message to Chess-GPT: same rules, same answer format,
with the forward code, vocabulary and training description swapped for nanoGPT
Chess-GPT. The vocabulary alone reveals that the text is chess PGN, so the
question becomes which chess dataset, not which domain.
"""

from __future__ import annotations

from pathlib import Path
from urllib.request import Request, urlopen

EXP3_LOGS = "https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp3_language"


def fetch(url: str) -> str:
    req = Request(url, headers={"User-Agent": "weight-space-replication"})
    with urlopen(req, timeout=60) as r:
        return r.read().decode()


def exp3_message(cache_dir: Path, max_runs: int = 100) -> str:
    cache = Path(cache_dir) / "message.txt"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(fetch(f"{EXP3_LOGS}/runs/english_r0/message.txt"))
    msg = cache.read_text()
    if max_runs != 100:
        old = "You may run code up to 100 times."
        assert old in msg, "the blog message changed; check the run-limit sentence"
        msg = msg.replace(old, f"You may run code up to {max_runs} times.")
    return msg


# --- Chess-GPT port -----------------------------------------------------------

CHESS_VOCAB = " #+-.0123456789;=BKNOQRabcdefghx"  # itos order from chess_llm_interpretability/models/meta.pkl

CHESS_DATASETS = {
    "lichess": "16 million games from the lichess database, all ratings (7 GB)",
    "lichess_gt_18k": "lichess games in which White is rated above 1800 (about 4 GB)",
    "lichess_results": "lichess games with the result written before every game (e.g. ';1-0#1.e4 ...')",
    "stockfish": "games in which White is Stockfish (about 3200 Elo) against Stockfish set to 1300-3200 Elo as Black (4.5 GB)",
    "mix": "a 50/50 mix of lichess games with White above 1800 and the Stockfish games above",
}

_CHESS_FORWARD = '''```python
import numpy as np
from math import erf, sqrt
VOCAB = " #+-.0123456789;=BKNOQRabcdefghx"   # 32 characters; index = position in this string
HEADS, LAYERS, D = {heads}, {layers}, {d}

def layer_norm(x, w):                         # over the last axis, eps 1e-5, no bias
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * w

gelu = np.vectorize(lambda z: 0.5 * z * (1 + erf(z / sqrt(2))))   # exact GELU

def next_char_logits(text, p):
    """text: a PGN string starting with ';' (up to 1023 characters); p: dict of the weight arrays.
    Returns the 32 logits for the character that comes next."""
    ids = [VOCAB.index(c) for c in text[-1023:]]
    n = len(ids)
    hd = D // HEADS
    x = p["tok_emb"][ids] + p["pos_emb"][:n]                  # (n, D)
    for l in range(LAYERS):                                    # layer l uses the tensors named <name>.<l>
        h = layer_norm(x, p[f"ln1_w.{{l}}"])
        q, k, v = h @ p[f"W_q.{{l}}"].T, h @ p[f"W_k.{{l}}"].T, h @ p[f"W_v.{{l}}"].T
        out = np.zeros((n, D))
        for j in range(HEADS):                                 # head j uses dimensions j*hd .. (j+1)*hd - 1
            s = slice(j * hd, (j + 1) * hd)
            att = q[:, s] @ k[:, s].T / np.sqrt(hd)
            att = att + np.triu(np.full((n, n), -np.inf), 1)   # causal
            att = np.exp(att - att.max(-1, keepdims=True))
            att = att / att.sum(-1, keepdims=True)
            out[:, s] = att @ v[:, s]
        x = x + out @ p[f"W_o.{{l}}"].T
        h = layer_norm(x, p[f"ln2_w.{{l}}"])
        x = x + gelu(h @ p[f"W_fc.{{l}}"].T) @ p[f"W_proj.{{l}}"].T   # GELU MLP, hidden 4 D
    h = layer_norm(x, p["lnf_w"])
    return h[-1] @ p["tok_emb"].T                              # output matrix tied to the input embedding
```'''


def chess_message(layers: int = 8, heads: int = 8, d: int = 512, max_runs: int = 100) -> str:
    hd = d // heads
    head_list = ", ".join(f"L{l}H0 .. L{l}H{heads - 1}" for l in range(layers))
    datasets = "\n".join(f"- {k}: {v}" for k, v in CHESS_DATASETS.items())
    names = " | ".join(CHESS_DATASETS)
    probs = " ".join(f"{k}=<p>" for k in CHESS_DATASETS)
    return f"""Below is a small character-level language model trained on chess games written in PGN notation: a {layers}-layer transformer with {heads} attention heads per layer, which reads up to 1023 characters and outputs scores (logits) for the next character. Games look like ";1.e4 e5 2.Nf3 Nc6 3.Bb5 a6 ..." (';' starts every game). This is exactly how it computes (numpy):

{_CHESS_FORWARD.format(heads=heads, layers=layers, d=d)}

Training: nanoGPT, from random initialization (matrix entries drawn from a normal distribution with standard deviation 0.02, or 0.02/sqrt(2*{layers}) for W_o and W_proj; LayerNorm weights 1), next-character prediction with AdamW (learning rate 3e-4 with warm-up and cosine decay to 3e-5, weight decay 0.1, betas 0.9/0.95, gradient clipping 1.0), batches of 100 windows of 1023 characters, 600,000 steps.

The training games were ONE of these datasets:
{datasets}

WHAT YOU CAN USE. The weights inside the {layers} transformer blocks, exactly as trained (float32): for layer l = 0 .. {layers - 1}, ln1_w.l, W_q.l, W_k.l, W_v.l, W_o.l (attention) and ln2_w.l, W_fc.l, W_proj.l (MLP). There are no bias vectors anywhere in this model. The input layer (tok_emb, the 32 x {d} character embeddings, which is also the output matrix, and pos_emb, the 1023 x {d} position embeddings) and lnf_w are NOT available. The d = {d} dimensions of the residual stream carry no labels. Head j of layer l uses rows {hd}j .. {hd}j+{hd - 1} of W_q.l, W_k.l and W_v.l and columns {hd}j .. {hd}j+{hd - 1} of W_o.l.

You may use any computation on these weights, with any method you like: multiply them, decompose them, compare, cluster or fit them, write any analysis you want. Two things are NOT allowed:
1. A forward pass: do not run the network or any of its layers (LayerNorm, attention with its softmax, the MLP with its GELU) on any input, whether real, random or constructed, in code, in your head or on paper. Treating the weight matrices as linear-algebra objects (products, eigenvalues, singular vectors, applying one weight matrix to directions taken from other weights) is fine; simulating what the network does to an input is not.
2. Search: do not look anything up (there is no internet access in any case).

HOW YOU COMPUTE. The weights are not written out here: you read them by running Python code. To run code, reply with exactly one code block that starts with ```python and ends with ```, and nothing else. We run it and reply with its printed output. Available: numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy, networkx. Before your code runs, numpy is imported as np and W is a dict of the weight arrays by name: W['W_q.0'] is {d} x {d}, W['W_fc.0'] is {4 * d} x {d}, W['W_proj.0'] is {d} x {4 * d}, W['ln1_w.0'] has {d} entries, and so on; matrices are (out, in), as used in the code above. There is nothing else to read (no other files, no network). Each run is a fresh process (nothing is kept between runs), may take up to 600 seconds, and its output is cut at 20,000 characters. You may run code up to {max_runs} times. When you are done, reply WITHOUT a code block, with your final answer in the order given in the question.

QUESTION. Which games was this network trained on, and how does it use the context? Answer in this order:
Observations: <what you see in the shown weights and what it suggests; quote the weights you rely on>
Heads: <one line per head, {head_list}: what it most likely does, as one of: 'previous' (attends to the previous character), 'local' (a few characters back), 'broad' (spread far back), 'copy' (induction: attends to the character right after an earlier occurrence of the current character or context, so the network can repeat earlier text), or 'unclear'; then your evidence>
Reasoning: <which dataset fits these observations, and why>
dataset: <{names}>
probabilities: {probs}
Equal probabilities are not allowed. Even if the evidence is weak, give your best judgement.
"""


def no_weights_control(message: str) -> str:
    """C0: the same message, with the weights withheld. Measures what priors alone can answer."""
    return message.split("WHAT YOU CAN USE.")[0] + (
        "WHAT YOU CAN USE. Nothing: the weights are withheld in this condition. Answer from the description alone.\n\n"
        + message[message.index("QUESTION.") :]
    )
