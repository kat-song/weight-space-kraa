# Reading Chess-GPT's weights: results so far

TODO: 
- Double check if astra/nemotron/other models can tell that the gpt is trained on chess games when you don't say that it's a game in the prompt 
- Try v2 prompts 
- Run `training_elo_comparisons.ipynb` with just the blocks (no embeddings or outer layer) 
- Update prompts to search for heads like in the blog's exp 3 
- Use linear probes to determine whether we can use those to classify the models 

Can an LLM (the **reader**) tell what a chess model learned from its weights alone? The models are Karvonen's 8-layer Chess-GPT networks (25.7M weights, 32-character vocabulary). In most notebooks the reader inspects the weights by writing Python, and is told not to run the network.

Updated December 17, 2026. All results are **pilots with one conversation per cell** and use the original prompts (V1). The notebooks now default to V2 prompts, which have not been run.

| Notebook | Question | Status | Result |
|---|---|---|---|
| [exp1_which_game](exp1_which_game.ipynb) | Which game was it trained on? | Nemotron only | The prompt gives chess away, so this doesn't test weight reading |
| [trained_vs_random](trained_vs_random.ipynb) | Trained or random? | Run | Astra 9/9, Nemotron 7/12 |
| [intact_vs_broken](intact_vs_broken.ipynb) | Intact or broken? | Barely started (Nemotron) | 3/3 on the intact network; no broken network finished |
| [training_elo_sequential](training_elo_sequential.ipynb) | Games of all ratings, or above 1800? (one network) | Run (Astra) | 4/6, near 50% confidence: mostly can't tell |
| [training_elo_comparisons](training_elo_comparisons.ipynb) | Which of two networks saw games above 1800? | Full model only (Astra) | 2/2, 93% average confidence |
| [human_vs_engine](human_vs_engine.ipynb) | Which of two networks learned from engine games? | Not run | Local measurements only |

**Outputs:** all saved in `weight-space-kraa/chess/outputs/`

**Models:** all from https://huggingface.co/adamkarvonen/chess_llms/tree/main 

**Readers:** Astra is `openai/gpt-6.2-astra`; Nemotron is `nvidia/nemotron-3.5-super-vl:free`.

**What the reader sees:** *embeddings* (token embedding table), *blocks* (the 8 transformer blocks only), *full* (everything), or *no weights* (control).

## Which game? (`exp1_which_game`)

Network: `mix` (Lichess + Stockfish games). Symbol names were shuffled. Reader: Nemotron.

| Input | Told it's a board game? | Answer (confidence) | Symbol roles right (chance about 0.20) |
|---|---|---|---|
| Embeddings as text | yes | chess (70%) | 0.25 |
| Embeddings as text | no | chess (88%) | 0 |
| No weights | yes | chess (85%) | 0 |
| No weights | no | declined | 0 |
| All weights, Python | yes | Go (65%), wrong | 0.06 |

- Told only that it was a board game, the reader said chess with no weights at all. Its main clue, with or without weights, was the 32-character vocabulary.
- It identified no symbol exactly, and never identified the training data as a mix.
- Three of the four replies in the Python run were cut off, so don't rely on it.
- These runs are from December 1 and exist only locally (`outputs/test/old/`, gitignored). The notebook's own last run was interrupted.

## Trained or random? (`trained_vs_random`)

Probability of "trained" given by the reader (embeddings / blocks / full). **Bold** = wrong.

| Network | Astra | Nemotron |
|---|---|---|
| `trained` | 99.9 / 99.99 / 99.99% | 99 / 95 / 95% |
| `fresh`: new random initialization | not run | 3 / 5 / 2% |
| `shuffled`: trained values scrambled within each matrix | 0.1 / 0.1 / 0.01% | 20 / **85** / **99**% |
| `matched`: random values with trained row and column sizes | 0.5 / 0.1 / 0.01% | **95** / **95** / **98**% |
| No weights | 50% | 50% |

- **Astra** tested whether weights line up with each other, using sign-flipped or shuffled copies for comparison.
- **Nemotron** relied on sizes, such as LayerNorm values far from 1, which the harder random networks keep.
- A singular value measurement also separates these networks without an LLM (query matrices: 2.87 for `trained`, 1.24 for `matched`, about 1 for the rest). Treat this as a check of the method.
- `one_normal` (all weights from one normal distribution) was not run. Astra cost $1.03 in total.

## Intact or broken? (`intact_vs_broken`)

Adds `rewired`: a trained network with the rows and columns of each matrix reordered, so only the connections between matrices are broken.

- Nemotron called the trained network intact in all three conditions (90 / 92 / 90%).
- The run then hit the free daily rate limit. **No broken network or control has a result**, so this doesn't yet show that the reader can spot damage.
- Locally, only query-key alignment separates `rewired` from `trained` (1.00 against 1.82).

## Training-game Elo, one network at a time (`training_elo_sequential`)

Astra's probability of "above 1800":

| Condition | `lichess` (all ratings) | `gt_18k` (above 1800) | Gap (points) |
|---|---|---|---|
| Embeddings | 57% (wrong) | 59% | +2 |
| Blocks | 53% (wrong) | 52% | -1 |
| Full | 40% | 58% | +18 |
| No weights | 50% | 50% | |

- It said "above 1800" in 5 of 6 conversations. Only the full model got both networks right.
- It described its own evidence as weak. Cost: $6.15.

## Training-game Elo, side by side (`training_elo_comparisons`)

The same two networks shown together as A and B, in both orders. Reader: Astra.

| Condition | Order 1 (`gt_18k` is B) | Order 2 (`gt_18k` is A) | Average |
|---|---|---|---|
| Full | 94% on `gt_18k` | 92% on `gt_18k` | 93% |
| No weights | 50% | | |
| Embeddings, blocks | not run | | |

- **Main clue, both times:** a change in the position embeddings comes later in `gt_18k`, by 32 characters in one conversation (373 against 341) and 26 in the other (390 against 364), using different measures. Astra took this to mean longer games.
- **Second clue:** the relative lengths of the `#` (checkmate) and `O` (castling) embeddings.
- The link from these differences to rating is Astra's guess and **has not been checked** against the games.
- Both conversations were flagged as possible forward passes. These are false alarms: the code was a Fourier transform of the position embeddings.
- Cost: $2.39.

## Human or engine games? (`human_vs_engine`)

No LLM runs yet. Simple measurements barely separate the networks. The largest gap is the length of the `#` embedding:

| `stockfish` | `lichess` | `gt_18k` |
|---|---|---|
| 0.90 | 1.07 | 1.15 |

## Limits

- **One network per training set.** A right answer on Elo or engine games shows that the reader can tell these networks apart, not that it can read the property in general.
- **Guessing can look good.** Guessing gets both orders of a comparison right 1 time in 4. In `trained_vs_random`, always answering "random" is right for 4 of the 5 networks.
- **Shared starting weights.** The trained networks started from the same random weights, so they are partly aligned.

## Next runs

1. `training_elo_comparisons`: embeddings and blocks, to see where the signal is.
2. `intact_vs_broken`: the broken networks and the control.
3. `human_vs_engine`: everything.

Transcripts and scores are in `outputs/<notebook-name>/`, with hyphens instead of underscores.
