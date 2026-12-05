"""Convert Chess-GPT checkpoints to reader-safe block files and measure head ground truth.

  python -m weight_space.prepare_chess --ckpt chess/docs/models/lichess_stockfish_mix_8layers_ckpt_with_optimizer.pt \
      --name mix8 --dataset mix

Writes to data/chess/:
  <name>_blocks.npz   what the reader sees: the 8 blocks only (no embeddings, no lnf, no optimizer state)
  <name>_full.npz     everything, for evaluation only (never mounted in the sandbox)
  <name>_heads.json   ground truth per head (prev, dist, induct, dot, space)
  nets.json           name -> dataset label and checkpoint metadata
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .evaluation import head_ground_truth
from .prompts import CHESS_VOCAB
from .weights import checkpoint_info, load_torch_zip, nanogpt_full, nanogpt_state_dict, nanogpt_to_blocks

ROOT = Path(__file__).resolve().parent.parent
HELD_OUT = ROOT.parent / "chess_llm_interpretability" / "data" / "lichess_test.csv"


def held_out_games(n: int, length: int, seed: int = 0) -> list[str]:
    with HELD_OUT.open() as f:
        games = [r["transcript"] for r in csv.DictReader(f) if len(r["transcript"]) >= length]
    rng = np.random.default_rng(seed)
    return [games[i][:length] for i in rng.choice(len(games), n, replace=False)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--length", type=int, default=365)
    args = ap.parse_args()

    out = ROOT / "data" / "chess"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = load_torch_zip(args.ckpt)
    info = checkpoint_info(ckpt)
    ma = info["model_args"]
    sd = nanogpt_state_dict(ckpt)
    del ckpt
    blocks = nanogpt_to_blocks(sd, ma["n_layer"], ma["n_embd"])
    full = nanogpt_full(sd, ma["n_layer"], ma["n_embd"])
    np.savez(out / f"{args.name}_blocks.npz", **blocks)
    np.savez(out / f"{args.name}_full.npz", **full)

    rand_chars = CHESS_VOCAB.replace(";", "")
    heads = head_ground_truth(full, CHESS_VOCAB, held_out_games(args.games, args.length), ma["n_layer"], ma["n_head"],
                              prefix=";", rand_vocab=rand_chars)
    (out / f"{args.name}_heads.json").write_text(json.dumps(heads, indent=1))

    nets_file = out / "nets.json"
    nets = json.loads(nets_file.read_text()) if nets_file.exists() else {}
    nets[args.name] = {"dataset": args.dataset, "checkpoint": Path(args.ckpt).name, **info}
    nets_file.write_text(json.dumps(nets, indent=1, default=str))

    copy = {h: s["induct"] for h, s in heads.items() if s["induct"] > 0.2}
    print(f"{args.name}: {sum(v.size for v in blocks.values()):,} block weights; copy heads (induct > 0.2): {copy}")


if __name__ == "__main__":
    main()
