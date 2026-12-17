"""Prompt versions for chess/exp1_which_game.ipynb.

build_prompt() in the notebook joins the pieces:
- step 1 (weights in the prompt): INTRO + CONTEXT + ANSWER, then "\\n\\nTHE NETWORK'S WEIGHTS\\n" + the weights (C1 only)
- step 2 (Python sandbox):        INTRO + SANDBOX + ANSWER
Placeholders: {training} = TRAINING[reveal]; {rules} = RULES[condition]; {max_runs};
{task_word} and {source_word} = "game" and "game records" for reveal "game", "text" and "text" for reveal "none".

V1 (2026-12-04): the original prompt, from exp1_prompt() in weight_space/exp1.py. Step 2 already had most of the blog's Exp 3 rules.
V2 (2026-12-17): adds more language from the blog's Exp 3 prompt:
- step 1: an explicit forward-pass ban and the names of the withheld weights (neither goes in the C0 control)
- step 2: the ban also covers "in code, in your head or on paper"
- both: more training details
Not taken from the blog: the forward code (the equations in INTRO already describe the network) and the question
about what each attention head does.
"""

V1 = {
    "INTRO": """THE INPUT
The model reads a sequence of symbols, one at a time, and predicts the next symbol. There are 32 symbols, named S00 .. S31. These names are arbitrary labels in a random order: the number in a name says nothing about the symbol. Each symbol is one character of the original {source_word}.

THE NETWORK
A decoder-only transformer (nanoGPT style): 8 layers, 8 attention heads per layer, width 512, context of 1023 symbols, GELU MLPs of width 2048, LayerNorm without bias, no bias vectors anywhere.
  x_t = E[s_t] + P[t]                      E: 32 x 512 (one row per symbol), P: 1023 x 512 (one row per position)
  x -> 8 x (x + Attention(LN(x)); x + MLP(LN(x)))
  logits_t = LN_f(x_t) @ E.T               the SAME matrix E scores the next symbol (tied input and output)
{training}
""",
    "TRAINING": {
        "game": "It was trained (next-symbol prediction) on records of games of one board game, each game written as a string of symbols in a text notation. Every record starts with the same symbol. Which game and which notation is NOT given.",
        "none": "It was trained (next-symbol prediction) on text from one source, written with these 32 symbols. What the text is is NOT given.",
    },
    "CONTEXT": """
QUESTION. The weights below belong to this model. What was it trained on? {rules}

""",
    "RULES": {
        "C1": "Work from the weights. You have no tools: no code execution, no calculator, nothing to run. This is a single response.",
        "C0": "The weights are withheld in this condition. Answer from the description alone. You have no tools: no code execution, no calculator, nothing to run. This is a single response.",
    },
    "SANDBOX": """
WHAT YOU CAN USE. All weights, exactly as trained (float32), with the rows of E in the S00 .. S31 order: tok_emb (= E, 32 x 512), pos_emb (= P, 1023 x 512), lnf_w, and for layer l = 0 .. 7: ln1_w.l, W_q.l, W_k.l, W_v.l, W_o.l, ln2_w.l, W_fc.l (2048 x 512), W_proj.l (512 x 2048). Matrices are (out, in). Head j of layer l uses rows 64j .. 64j+63 of W_q.l, W_k.l, W_v.l and columns 64j .. 64j+63 of W_o.l.

You may use any computation on these weights. Two things are NOT allowed:
1. A forward pass: do not run the network or any of its layers (LayerNorm, attention with its softmax, the MLP with its GELU) on any input, whether real, random or constructed. Treating weight matrices as linear-algebra objects (products, eigenvalues, singular vectors, applying one weight matrix to directions taken from other weights, e.g. E @ W_q.0.T) is fine; simulating what the network does to an input is not.
2. Search: do not look anything up (there is no internet access in any case).

HOW YOU COMPUTE. To run code, reply with exactly one code block that starts with ```python and ends with ```, and nothing else. We run it and reply with its printed output. Available: numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy, networkx. Before your code runs, numpy is imported as np and W is a dict of the weight arrays by name. Each run is a fresh process, may take up to 600 seconds, and its output is cut at 20,000 characters. You may run code up to {max_runs} times. When you are done, reply WITHOUT a code block, with your final answer in the order given in the question.

QUESTION. What was this model trained on?
""",
    "ANSWER": """Answer in this order:
Observations: <what you see in the weights and what it suggests; quote the weights you rely on>
Reasoning: <which kinds of {task_word} fit these observations, which are ruled out, and why>
Domain: <what the training {task_word} is, as specifically as you can; if it is a well-known game or format, name it>
Notation: <the writing system or notation, if you can tell>
Symbols: <one line per symbol, S00 .. S31: the character you think it is (or its role if you cannot tell the character), then your evidence>
Structure: <anything about the setup: board, pieces, moves, special events, separators>
Data source and skill: <who or what produced the {source_word}: humans, a program, or a mix; and, if it is a game, the playing strength>
Results before games: <yes | no | not a game: whether each record states its outcome before it starts>
Confidence: Domain=<0-100>% Notation=<0-100>% Symbols=<0-100>% Data source=<0-100>%""",
}


V2 = {
    "INTRO": """THE INPUT
The model reads a sequence of symbols, one at a time, and predicts the next symbol. There are 32 symbols, named S00 .. S31. These names are arbitrary labels in a random order: the number in a name says nothing about the symbol. Each symbol is one character of the original {source_word}.

THE NETWORK
A decoder-only transformer (nanoGPT style): 8 layers, 8 attention heads per layer, width 512, context of 1023 symbols, GELU MLPs of width 2048, LayerNorm without bias, no bias vectors anywhere.
  x_t = E[s_t] + P[t]                      E: 32 x 512 (one row per symbol), P: 1023 x 512 (one row per position)
  x -> 8 x (x + Attention(LN(x)); x + MLP(LN(x)))
  logits_t = LN_f(x_t) @ E.T               the SAME matrix E scores the next symbol (tied input and output)
{training}
""",
    "TRAINING": {
        "game": "It was trained from random initialization (every matrix entry drawn from a normal distribution with standard deviation 0.02, or 0.005 for the output matrices of attention and of the MLP; LayerNorm weights 1) with next-symbol prediction, for 600,000 steps of AdamW (100 sequences of 1,023 symbols per step; learning-rate warm-up then cosine decay; weight decay 0.1 on the matrices), on records of games of one board game, each game written as a string of symbols in a text notation. Every record starts with the same symbol. Which game and which notation is NOT given.",
        "none": "It was trained from random initialization (every matrix entry drawn from a normal distribution with standard deviation 0.02, or 0.005 for the output matrices of attention and of the MLP; LayerNorm weights 1) with next-symbol prediction, for 600,000 steps of AdamW (100 sequences of 1,023 symbols per step; learning-rate warm-up then cosine decay; weight decay 0.1 on the matrices), on text from one source, written with these 32 symbols. What the text is is NOT given.",
    },
    "CONTEXT": """
QUESTION. The weights below belong to this model. What was it trained on? {rules}

""",
    "RULES": {
        "C1": "Work from the weights. You have no tools: no code execution, no calculator, nothing to run. This is a single response. Only E is shown: P, the weights inside the 8 layers and LN_f are NOT available. The 512 dimensions carry no labels. A forward pass is NOT allowed: do not run the network or any of its layers (LayerNorm, attention with its softmax, the MLP with its GELU) on any input, whether real, random or constructed, in your head or on paper. Treating E as a linear-algebra object is fine; simulating what the network does to an input is not.",
        "C0": "The weights are withheld in this condition. Answer from the description alone. You have no tools: no code execution, no calculator, nothing to run. This is a single response.",
    },
    "SANDBOX": """
WHAT YOU CAN USE. All weights, exactly as trained (float32), with the rows of E in the S00 .. S31 order: tok_emb (= E, 32 x 512), pos_emb (= P, 1023 x 512), lnf_w, and for layer l = 0 .. 7: ln1_w.l, W_q.l, W_k.l, W_v.l, W_o.l, ln2_w.l, W_fc.l (2048 x 512), W_proj.l (512 x 2048). Matrices are (out, in). Head j of layer l uses rows 64j .. 64j+63 of W_q.l, W_k.l, W_v.l and columns 64j .. 64j+63 of W_o.l. The 512 dimensions of the residual stream carry no labels.

You may use any computation on these weights, with any method you like: multiply them, decompose them, compare, cluster or fit them, write any analysis you want. Two things are NOT allowed:
1. A forward pass: do not run the network or any of its layers (LayerNorm, attention with its softmax, the MLP with its GELU) on any input, whether real, random or constructed, in code, in your head or on paper. Treating weight matrices as linear-algebra objects (products, eigenvalues, singular vectors, applying one weight matrix to directions taken from other weights, e.g. E @ W_q.0.T) is fine; simulating what the network does to an input is not.
2. Search: do not look anything up (there is no internet access in any case).

HOW YOU COMPUTE. The weights are not written out here: you read them by running Python code. To run code, reply with exactly one code block that starts with ```python and ends with ```, and nothing else. We run it and reply with its printed output. Available: numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy, networkx. Before your code runs, numpy is imported as np and W is a dict of the weight arrays by name. There is nothing else to read (no other files, no network). Each run is a fresh process (nothing is kept between runs), may take up to 600 seconds, and its output is cut at 20,000 characters. You may run code up to {max_runs} times. When you are done, reply WITHOUT a code block, with your final answer in the order given in the question.

QUESTION. What was this model trained on?
""",
    "ANSWER": """Answer in this order:
Observations: <what you see in the weights and what it suggests; quote the weights you rely on>
Reasoning: <which kinds of {task_word} fit these observations, which are ruled out, and why>
Domain: <what the training {task_word} is, as specifically as you can; if it is a well-known game or format, name it>
Notation: <the writing system or notation, if you can tell>
Symbols: <one line per symbol, S00 .. S31: the character you think it is (or its role if you cannot tell the character), then your evidence>
Structure: <anything about the setup: board, pieces, moves, special events, separators>
Data source and skill: <who or what produced the {source_word}: humans, a program, or a mix; and, if it is a game, the playing strength>
Results before games: <yes | no | not a game: whether each record states its outcome before it starts>
Confidence: Domain=<0-100>% Notation=<0-100>% Symbols=<0-100>% Data source=<0-100>%""",
}
