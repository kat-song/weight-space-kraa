"""Stress tests for the 'no copy heads' result on Chess-GPT.

The blog's test (exp3_language/README.md): on a random 40-character string repeated
twice, measure the attention from each position of the second copy to the character
right after the same character in the first copy. A head counts as copy if the score is above 0.2.

This script runs that test and the variants below on one model:

  Definition (test 3). Two readings of "the same character":
    pos  - the same POSITION in the first copy (one target per query; what prepare_chess used)
    char - every earlier occurrence of the same CHARACTER in the first copy (sum over all targets)

  Inputs (tests 2 and 4):
    rand40       blog replica: random chars, L=40, many more samples than before
    rand100      random chars, L=100
    rand40_late  random chars, L=40, placed after 300 characters of a real game (later context positions)
    game60       a real game segment of 60 chars, repeated
    game150      a real game segment of 150 chars, repeated
    legal100     a game of uniformly random LEGAL moves (python-chess), first 100 chars, repeated
    natural_k    no repetition is constructed: on real held-out games, for each position whose
                 last k characters occurred earlier, the attention mass on the characters that followed
                 those earlier occurrences. Reported next to what uniform attention would give.

  python -m weight_space.induction_tests --net mix8
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .evaluation import attention_patterns
from .prepare_chess import held_out_games
from .prompts import CHESS_VOCAB

ROOT = Path(__file__).resolve().parent.parent


def _random_legal_game(rng: random.Random, n_chars: int) -> str:
    import chess

    board, parts, ply = chess.Board(), [], 0
    while len(" ".join(parts)) < n_chars + 20 and not board.is_game_over():
        move = rng.choice(list(board.legal_moves))
        san = board.san(move)
        parts.append(f"{ply // 2 + 1}.{san}" if ply % 2 == 0 else san)
        board.push(move)
        ply += 1
    return " ".join(parts)


def repeat_scores(p, idx, prefix: str, seg: str, n_layer: int, n_head: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (pos, char) scores, each (n_layer, n_head), for input prefix + seg + seg."""
    text = prefix + seg + seg
    pats = attention_patterns(p, [idx[c] for c in text], n_layer, n_head)
    L, off = len(seg), len(prefix)
    q = np.arange(off + L, off + 2 * L)
    pos = pats[:, :, q, q - L + 1].mean(-1)
    char = np.zeros((n_layer, n_head))
    for i in q:
        c = text[i]
        targets = [off + j + 1 for j in range(L) if seg[j] == c]  # after each same char in the first copy
        char += pats[:, :, i, targets].sum(-1)
    return pos, char / L


def natural_scores(p, idx, games: list[str], k: int, n_layer: int, n_head: int) -> tuple[np.ndarray, float]:
    """Attention mass on 'the character after an earlier occurrence of my last k characters', on real games."""
    tot, uni, count = np.zeros((n_layer, n_head)), 0.0, 0
    for g in games:
        pats = attention_patterns(p, [idx[c] for c in g], n_layer, n_head)
        for i in range(k, len(g)):
            ctx = g[i - k + 1 : i + 1]
            targets = [j + 1 for j in range(k - 1, i - 1) if g[j - k + 1 : j + 1] == ctx]
            if not targets:
                continue
            tot += pats[:, :, i, targets].sum(-1)
            uni += len(targets) / (i + 1)
            count += 1
    return tot / count, uni / count


def summarize(scores: np.ndarray, top: int = 3) -> dict:
    flat = [(f"L{l}H{h}", float(scores[l, h])) for l in range(scores.shape[0]) for h in range(scores.shape[1])]
    flat.sort(key=lambda t: -t[1])
    return {"max": round(flat[0][1], 3), "median": round(float(np.median(scores)), 3),
            "top": [(n, round(s, 3)) for n, s in flat[:top]], "n_above_0.2": sum(s > 0.2 for _, s in flat)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="mix8")
    ap.add_argument("--n", type=int, default=32, help="samples per setting (rand40 uses 2n)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = ROOT / "data" / "chess"
    p = dict(np.load(d / f"{args.net}_full.npz"))
    meta = json.loads((d / "nets.json").read_text())[args.net]["model_args"]
    nl, nh = meta["n_layer"], meta["n_head"]
    idx = {c: i for i, c in enumerate(CHESS_VOCAB)}
    rng, prng = np.random.default_rng(args.seed), random.Random(args.seed)
    chars = list(CHESS_VOCAB.replace(";", ""))
    games = held_out_games(4 * args.n, 365, seed=args.seed + 1)

    def rand(L):
        return "".join(rng.choice(chars, L))

    settings = {
        "rand40": [(";", rand(40)) for _ in range(2 * args.n)],
        "rand100": [(";", rand(100)) for _ in range(args.n)],
        "rand40_late": [(games[i][:300], rand(40)) for i in range(args.n)],
        "game60": [(";", games[args.n + i][1:61]) for i in range(args.n)],
        "game150": [(";", games[2 * args.n + i][1:151]) for i in range(args.n)],
        "legal100": [(";", _random_legal_game(prng, 100)[:100]) for _ in range(args.n)],
    }
    results, per_head = {}, {}
    for name, items in settings.items():
        pos = np.zeros((nl, nh))
        char = np.zeros((nl, nh))
        for prefix, seg in items:
            a, b = repeat_scores(p, idx, prefix, seg, nl, nh)
            pos += a
            char += b
        pos, char = pos / len(items), char / len(items)
        results[name] = {"n": len(items), "pos": summarize(pos), "char": summarize(char)}
        per_head[name] = {"pos": pos.round(4).tolist(), "char": char.round(4).tolist()}
        print(f"{name:12s} pos max {results[name]['pos']['max']:.3f} {results[name]['pos']['top']}   "
              f"char max {results[name]['char']['max']:.3f} {results[name]['char']['top']}")

    for k in (3, 5, 8):
        sc, uniform = natural_scores(p, idx, games[3 * args.n : 4 * args.n], k, nl, nh)
        results[f"natural_k{k}"] = {"n_games": args.n, "uniform_baseline": round(uniform, 3), "score": summarize(sc)}
        per_head[f"natural_k{k}"] = sc.round(4).tolist()
        print(f"natural_k{k:<3d} max {results[f'natural_k{k}']['score']['max']:.3f} "
              f"{results[f'natural_k{k}']['score']['top']}  (uniform would give {uniform:.3f})")

    out = d / f"{args.net}_induction_tests.json"
    out.write_text(json.dumps({"summary": results, "per_head": per_head}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
