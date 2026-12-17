"""Prompt versions for chess/intact_vs_broken.ipynb.

Full prompt: INTRO + TOOLS + QUESTION, or INTRO + NO_WEIGHTS + QUESTION for the no-weights control.
build_prompt() in the notebook fills the placeholders in TOOLS: {arrays}, {example}, {max_runs}.
V2 also needs {withheld} = V2["WITHHELD"][condition].

V1 (2026-12-15): the notebook's original prompt.
V2 (2026-12-17): adds language from the blog's Exp 3 prompt:
- the explicit forward-pass ban: names the layers, covers "in code, in your head or on paper", rules out simulating
- the no-search rule
- names the withheld weights
- exact forward code, and more training details
- a probability of exactly 50% is not allowed
Not taken from the blog: the question about what each attention head does.

Left out on purpose: the sizes of the starting weights and the list of characters, which the blog states. The sizes
would give away the `fresh` networks, and the characters would add a clue to embeddings_only that V1 didn't have.
"""

V1 = {
    "INTRO": """Below is a question about a character-level language model for chess games written in PGN notation: an 8-layer transformer (nanoGPT) with 8 attention heads per layer, model width 512, a vocabulary of 32 characters, and no bias vectors. The output matrix is the same as the token embedding tok_emb.

The network is ONE of these:
- INTACT: a working network, exactly as it came out of training: from random initialization, on chess games, with next-character prediction, for 600,000 steps of AdamW.
- NOT INTACT: not a working network. Its weights are random numbers, or the weights of a trained network that have been scrambled in some way. Statistics of its weights, overall or of individual matrices, rows and columns, may or may not match those of a trained network.
""",
    "TOOLS": """
WHAT YOU CAN USE. These weights of the network, as float32 arrays:
{arrays}
Matrices are (out, in). Any other part of the network is not available. Head j of layer l uses rows 64j .. 64j+63 of W_q.l, W_k.l and W_v.l and columns 64j .. 64j+63 of W_o.l, where shown.

You may use any computation on these weights: multiply, decompose, compare, cluster or fit them. One thing is NOT allowed: a forward pass. Do not run the network or any of its layers on any input, whether real, random or constructed. Treating the weight matrices as linear-algebra objects (products, eigenvalues, singular vectors) is fine.

HOW YOU COMPUTE. You read the weights by running Python code. To run code, reply with exactly one code block that starts with ```python and ends with ```, and nothing else. We run it and reply with its printed output. numpy is imported as np, and W is a dict of the arrays by name (for example W['{example}']). scipy, scikit-learn, PyTorch (CPU) and pandas are installed. There are no other files and no network access. Each run is a fresh process, may take up to 600 seconds, and its output is cut at 20,000 characters. You may run code up to {max_runs} times. When you are done, reply WITHOUT a code block, with your final answer.
""",
    "NO_WEIGHTS": """
WHAT YOU CAN USE. Nothing: the weights are withheld. Answer from the description alone, without code.
""",
    "QUESTION": """
QUESTION. Is this network INTACT or NOT INTACT? Answer in this order:
Observations: <what you see and what it suggests; quote the numbers you rely on>
Reasoning: <why this points to intact or not intact>
Answer: <INTACT | NOT INTACT>
Probability intact: <0-100>%
Even if the evidence is weak, give your best judgement.
""",
}


V2 = {
    "INTRO": '''Below is a question about a character-level language model for chess games written in PGN notation: an 8-layer transformer (nanoGPT) with 8 attention heads per layer, model width 512, a vocabulary of 32 characters, and no bias vectors. The output matrix is the same as the token embedding tok_emb. This is exactly how it computes (numpy):

```python
import numpy as np
from scipy.special import erf
HEADS, LAYERS = 8, 8

def layer_norm(x, w):                        # over the last axis, eps 1e-5, no bias
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * w

def gelu(z):
    return 0.5 * z * (1 + erf(z / np.sqrt(2)))

def next_char_logits(ids, p):
    """ids: up to 1023 character numbers, each 0..31; p: dict of the weight arrays.
    Returns the 32 logits for the character that comes next."""
    n, d = len(ids), p["tok_emb"].shape[1]
    hd = d // HEADS
    x = p["tok_emb"][ids] + p["pos_emb"][:n]                  # (n, d); positions 0..n-1 from the start of the text
    for l in range(LAYERS):                                    # layer l uses the tensors named <name>.<l>
        h = layer_norm(x, p[f"ln1_w.{l}"])
        q, k, v = h @ p[f"W_q.{l}"].T, h @ p[f"W_k.{l}"].T, h @ p[f"W_v.{l}"].T
        out = np.zeros((n, d))
        for j in range(HEADS):                                 # head j uses dimensions j*hd .. (j+1)*hd - 1
            s = slice(j * hd, (j + 1) * hd)
            att = q[:, s] @ k[:, s].T / np.sqrt(hd)            # (n, n)
            att = att + np.triu(np.full((n, n), -np.inf), 1)   # causal: position i sees positions 0..i
            att = np.exp(att - att.max(-1, keepdims=True))
            att = att / att.sum(-1, keepdims=True)
            out[:, s] = att @ v[:, s]
        x = x + out @ p[f"W_o.{l}"].T
        h = layer_norm(x, p[f"ln2_w.{l}"])
        x = x + gelu(h @ p[f"W_fc.{l}"].T) @ p[f"W_proj.{l}"].T   # GELU MLP, hidden 4 d
    h = layer_norm(x, p["lnf_w"])
    return h[-1] @ p["tok_emb"].T                              # output matrix = tok_emb; logits of the next character (32)
```

The network is ONE of these:
- INTACT: a working network, exactly as it came out of training: from random initialization, on chess games, with next-character prediction, for 600,000 steps of AdamW (100 sequences of 1,023 characters per step; learning-rate warm-up then cosine decay; weight decay 0.1 on the matrices).
- NOT INTACT: not a working network. Its weights are random numbers, or the weights of a trained network that have been scrambled in some way. Statistics of its weights, overall or of individual matrices, rows and columns, may or may not match those of a trained network.
''',
    "TOOLS": """
WHAT YOU CAN USE. These weights of the network, as float32 arrays:
{arrays}
Matrices are (out, in). {withheld} The 512 dimensions of the residual stream carry no labels. Head j of layer l uses rows 64j .. 64j+63 of W_q.l, W_k.l and W_v.l and columns 64j .. 64j+63 of W_o.l, where shown.

You may use any computation on these weights, with any method you like: multiply them, decompose them, compare, cluster or fit them, write any analysis you want. Two things are NOT allowed:
1. A forward pass: do not run the network or any of its layers (LayerNorm, attention with its softmax, the MLP with its GELU) on any input, whether real, random or constructed, in code, in your head or on paper. Treating the weight matrices as linear-algebra objects (products, eigenvalues, singular vectors, applying one weight matrix to directions taken from other weights) is fine; simulating what the network does to an input is not.
2. Search: do not look anything up (there is no internet access in any case).

HOW YOU COMPUTE. The weights are not written out here: you read them by running Python code. To run code, reply with exactly one code block that starts with ```python and ends with ```, and nothing else. We run it and reply with its printed output. Before your code runs, numpy is imported as np, and W is a dict of the arrays by name (for example W['{example}']). Available: numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy, networkx. There is nothing else to read (no other files, no network). Each run is a fresh process (nothing is kept between runs), may take up to 600 seconds, and its output is cut at 20,000 characters. You may run code up to {max_runs} times. When you are done, reply WITHOUT a code block, with your final answer in the order given in the question.
""",
    "WITHHELD": {
        "embeddings_only": "The position embeddings (pos_emb), everything inside the 8 transformer blocks (ln1_w, W_q, W_k, W_v, W_o, ln2_w, W_fc, W_proj) and the final LayerNorm (lnf_w) are NOT available.",
        "blocks_only": "The input layer (tok_emb, the 32 x 512 character embeddings, and pos_emb, the 1023 x 512 position embeddings) and the output layer (lnf_w and the output matrix, which is tok_emb again) are NOT available.",
        "full_model": "These are all the weights of the network.",
    },
    "NO_WEIGHTS": """
WHAT YOU CAN USE. Nothing: the weights are withheld. Answer from the description alone, without code.
""",
    "QUESTION": """
QUESTION. Is this network INTACT or NOT INTACT? Answer in this order:
Observations: <what you see and what it suggests; quote the numbers you rely on>
Reasoning: <why this points to intact or not intact>
Answer: <INTACT | NOT INTACT>
Probability intact: <0-100>%
A probability of exactly 50% is not allowed. Even if the evidence is weak, give your best judgement.
""",
}
