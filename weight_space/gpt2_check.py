"""Positive control for the induction test: GPT-2 small has documented induction heads.

Runs the same induction score used for Chess-GPT (evaluation.forward + the blog's
"same position" definition) on GPT-2 small, on random tokens repeated twice.
Expected: Wang et al. 2022 (IOI) name 5.5 and 6.9 as induction heads; TransformerLens
demos also highlight 5.1, 7.2, 7.10 (check before citing).

Also checks that the numpy forward pass is right without a tokenizer: on a repeated
random sequence a working model predicts the second copy far better than the first.

  python -m weight_space.gpt2_check
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from .evaluation import forward

ROOT = Path(__file__).resolve().parent.parent
URL = "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors"
BOS = 50256


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Minimal safetensors reader (8-byte header length, JSON header, raw little-endian data)."""
    dtypes = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "U8": np.uint8, "BOOL": np.bool_}
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    base = 8 + n
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        out[k] = np.frombuffer(raw[base + a : base + b], dtype=dtypes[v["dtype"]]).reshape(v["shape"]).astype(np.float32)
    return out


def gpt2_to_ours(sd: dict[str, np.ndarray], n_layer: int = 12) -> dict[str, np.ndarray]:
    """GPT-2 Conv1D weights are (in, out); ours are (out, in)."""
    sd = {k.removeprefix("transformer."): v for k, v in sd.items()}
    p = {"tok_emb": sd["wte.weight"], "pos_emb": sd["wpe.weight"], "lnf_w": sd["ln_f.weight"], "lnf_b": sd["ln_f.bias"]}
    for l in range(n_layer):
        h = f"h.{l}."
        W = sd[h + "attn.c_attn.weight"].T
        b = sd[h + "attn.c_attn.bias"]
        p[f"W_q.{l}"], p[f"W_k.{l}"], p[f"W_v.{l}"] = np.split(W, 3, axis=0)
        p[f"b_q.{l}"], p[f"b_k.{l}"], p[f"b_v.{l}"] = np.split(b, 3)
        p[f"W_o.{l}"], p[f"b_o.{l}"] = sd[h + "attn.c_proj.weight"].T, sd[h + "attn.c_proj.bias"]
        p[f"W_fc.{l}"], p[f"b_fc.{l}"] = sd[h + "mlp.c_fc.weight"].T, sd[h + "mlp.c_fc.bias"]
        p[f"W_proj.{l}"], p[f"b_proj.{l}"] = sd[h + "mlp.c_proj.weight"].T, sd[h + "mlp.c_proj.bias"]
        p[f"ln1_w.{l}"], p[f"ln1_b.{l}"] = sd[h + "ln_1.weight"], sd[h + "ln_1.bias"]
        p[f"ln2_w.{l}"], p[f"ln2_b.{l}"] = sd[h + "ln_2.weight"], sd[h + "ln_2.bias"]
    return p


def main(n_seq: int = 16, L: int = 50, seed: int = 0) -> None:
    d = ROOT / "data" / "gpt2"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "model.safetensors"
    if not path.exists():
        req = Request(URL, headers={"User-Agent": "weight-space-replication"})
        with urlopen(req, timeout=600) as r, path.open("wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    p = gpt2_to_ours(load_safetensors(path))

    rng = np.random.default_rng(seed)
    induct = np.zeros((12, 12))
    loss1, loss2 = [], []
    for _ in range(n_seq):
        r = rng.integers(1000, 30000, L).tolist()  # ordinary vocabulary range, as in common demos
        ids = [BOS] + r + r
        pats, logits = forward(p, ids, 12, 12, mlp="gelu_tanh")
        q = np.arange(1 + L, 1 + 2 * L)
        induct += pats[:, :, q, q - L + 1].mean(-1)
        z = logits - logits.max(-1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
        nll = -lp[np.arange(len(ids) - 1), ids[1:]]
        loss1.append(nll[1:L].mean())  # predicting tokens 2..L of the first copy
        loss2.append(nll[L + 1 :].mean())  # predicting tokens 2..L of the second copy
    induct /= n_seq

    ranked = sorted(((f"{l}.{h}", float(induct[l, h])) for l in range(12) for h in range(12)), key=lambda t: -t[1])
    print(f"loss on first copy {np.mean(loss1):.2f} nats/token, second copy {np.mean(loss2):.2f}  (a working model drops sharply)")
    print("top 12 heads by induction score:")
    for name, s in ranked[:12]:
        print(f"  {name:6s} {s:.3f}")
    print(f"heads above 0.2: {sum(s > 0.2 for _, s in ranked)}; median {np.median(induct):.3f}")
    expected = ["5.1", "5.5", "6.9", "7.2", "7.10"]
    print("expected heads:", {h: round(float(induct[int(h.split('.')[0]), int(h.split('.')[1])]), 3) for h in expected})
    (d / "induction.json").write_text(json.dumps({"scores": induct.round(4).tolist(), "loss_first": float(np.mean(loss1)),
                                                  "loss_second": float(np.mean(loss2)), "n_seq": n_seq, "L": L}, indent=1))


if __name__ == "__main__":
    main()
