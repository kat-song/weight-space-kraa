Observations: 
- LayerNorm gains are far from their init value of exactly 1.0 and drift systematically with depth: ln1_w mean grows 0.30 → 1.94 across layers 0→7 (|v−1| mean up to 0.94; frac |v−1|<0.05 ≈ 0.000 in layers 6–7), ln2_w mean grows 0.51 → 2.52. A random/scrambled network would not show this learned, layer‑structured departure from init.
- Weight spectra are heterogeneous across layers in a trained‑looking way: early attention matrices are strongly low‑rank (W_q.0 top/sum=0.042, participation ratio 89/512; s0=2.84 vs ~0.63 expected for a random Gaussian matrix of that std), while later layers are full‑rank (W_q.7 PR=322/512). This layer‑dependent structure is characteristic of training, not of a randomized matrix.
- Q/K head row spaces align above chance (canonical‑correlation tops 0.71–0.92, several heads >0.9; sumsq up to 22 vs null ≈8).
- W_o (head columns) vs W_v (head rows) coupling exceeds random in early layers (Frob/expFrob up to 2.82, zTop up to 5.17).
- Most decisively, MLP neuron in/out alignment: cosine between W_fc row i and W_proj column i has ALL‑layers mean |cos| = 0.239 vs random ≈ 0.035; 74.6% have |cos|>0.1, 52.5% >0.2, max 0.906. Trained MLPs align each neuron's input and output directions; scrambled/random weights do not.

Reasoning: Every structural signature — drifted layernorm gains, low‑rank early attention spectra, Q/K and W_o/W_v cross‑matrix alignment, and especially the strong MLP input–output neuron alignment (~7× random) — points to a network that has been trained on chess PGN and is functionally coherent. No evidence of scrambling or randomization survives (scrambling would destroy the MLP alignment and the systematic layernorm drift). The later‑layer matrices looking more full‑rank is normal for trained transformers, not evidence of damage.

Answer: INTACT
Probability intact: 92%