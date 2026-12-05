"""Run one read conversation (blog Exp 3 protocol) and log everything.

Examples:
  # Exp 3 reproduction on the blog's released English network, free model, 12 runs
  python -m weight_space.run_read --task exp3 --net english --max-runs 12

  # Chess-GPT port
  python -m weight_space.run_read --task chess --net mix8 --max-runs 12

  # Exp 1 step 2 (full model through the sandbox, shuffled symbols)
  python -m weight_space.run_read --task exp1 --net mix8 --reveal game --max-runs 12

  # No-weights control (C0)
  python -m weight_space.run_read --task chess --net mix8 --no-weights

Outputs go to outputs/<run-id>/: message.txt, turns/tNNN/{prompt.txt,answer.md},
tool_calls.jsonl, final_answer.md, parsed.json, score.json, run.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from dotenv import load_dotenv

from . import evaluation, prompts
from .llm_client import DEFAULT_FREE_MODEL, ChatClient
from .sandbox import extract_code, run_code

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def _exp3_paths(net: str) -> tuple[Path, str, dict]:
    d = DATA / "exp3"
    npz = d / f"{net}_blocks.npz"
    if not npz.exists():
        d.mkdir(parents=True, exist_ok=True)
        from urllib.request import urlretrieve

        urlretrieve(f"{prompts.EXP3_LOGS}/networks/{net}/blocks.npz", npz)
    heads_file = d / "heads.json"
    if not heads_file.exists():
        heads_file.write_text(prompts.fetch(f"{prompts.EXP3_LOGS}/eval/heads.json"))
    heads = json.loads(heads_file.read_text())[f"{net}_L4_H6_d384_s0"]
    return npz, net, heads


def _chess_paths(net: str) -> tuple[Path, str, dict | None]:
    d = DATA / "chess"
    meta = json.loads((d / "nets.json").read_text())[net]
    npz = d / f"{net}_blocks.npz"
    heads_file = d / f"{net}_heads.json"
    heads = json.loads(heads_file.read_text()) if heads_file.exists() else None
    return npz, meta["dataset"], heads


def converse(message: str, npz: Path | None, max_runs: int, client: ChatClient, out: Path,
             allow_code: bool = True, system: str | None = None) -> dict:
    """The blog's loop: one ```python block per reply -> run it in the sandbox -> send back
    "OUTPUT of run k of at most N"; a reply without a code block is the final answer.
    Logs every turn under out/turns and every run in out/tool_calls.jsonl."""
    (out / "turns").mkdir(parents=True, exist_ok=True)
    (out / "message.txt").write_text(message)
    reasoning_budget = (client.reasoning or {}).get("max_tokens") or 0
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": message}]
    runs, usage_total, final, truncated_turns, reasoning_capped_turns = 0, {}, None, [], []
    turn = 0
    with (out / "tool_calls.jsonl").open("w") as tool_log:
        for turn in range(1, max_runs + 3):
            tdir = out / "turns" / f"t{turn:03d}"
            tdir.mkdir(exist_ok=True)
            (tdir / "prompt.txt").write_text(messages[-1]["content"])
            reply = client.chat(messages)
            (tdir / "answer.md").write_text(reply["content"])
            (tdir / "finish.json").write_text(json.dumps({"finish_reason": reply.get("raw_finish_reason"), "usage": reply.get("usage")}))
            if reply.get("raw_finish_reason") == "length":
                truncated_turns.append(turn)
                print(f"turn {turn}: reply hit the token limit")
            r_used = ((reply.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            if reasoning_budget and r_used >= 0.98 * reasoning_budget:
                reasoning_capped_turns.append(turn)
                print(f"turn {turn}: reasoning hit its budget ({r_used} of {reasoning_budget})")
            for k, v in (reply.get("usage") or {}).items():
                if isinstance(v, (int, float)):
                    usage_total[k] = usage_total.get(k, 0) + v
            messages.append({"role": "assistant", "content": reply["content"]})
            code = extract_code(reply["content"]) if allow_code else None
            if code is None:
                final = reply["content"]
                break
            if runs >= max_runs:
                messages.append({"role": "user", "content": f"You have used all {max_runs} runs. Reply now WITHOUT a code block, with your final answer in the order given in the question."})
                continue
            runs += 1
            res = run_code(code, npz)
            tool_log.write(json.dumps({"run": runs, "s": res.seconds, "code": code, "out": res.output, "timed_out": res.timed_out, "forward_pass_flags": res.forward_pass_flags}) + "\n")
            tool_log.flush()
            print(f"run {runs}: {res.seconds}s, {len(res.output)} chars, flags={res.forward_pass_flags}")
            messages.append({"role": "user", "content": f"OUTPUT of run {runs} of at most {max_runs}:\n```\n{res.output}\n```"})
    if final is not None:
        (out / "final_answer.md").write_text(final)
    return {"max_runs": max_runs, "runs": runs, "turns": turn, "usage": usage_total, "done": final is not None,
            "truncated_turns": truncated_turns, "reasoning_capped_turns": reasoning_capped_turns,
            "max_tokens": client.max_tokens, "reasoning_tokens": reasoning_budget, "final": final}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["exp3", "chess", "exp1"], required=True)
    ap.add_argument("--net", required=True, help="exp3: english|python|romaji; chess: a key in data/chess/nets.json")
    ap.add_argument("--max-runs", type=int, default=100)
    ap.add_argument("--reveal", choices=["game", "none"], default="game", help="exp1 only: how much the prompt reveals")
    ap.add_argument("--seed", type=int, default=0, help="exp1 only: symbol shuffle seed")
    ap.add_argument("--no-weights", action="store_true", help="C0 control: no weights, no code runs")
    ap.add_argument("--provider", default="openrouter")
    ap.add_argument("--model", default=DEFAULT_FREE_MODEL)
    ap.add_argument("--tag", default="r0")
    ap.add_argument("--max-tokens", type=int, default=131072, help="reply limit, reasoning included")
    ap.add_argument("--reasoning-tokens", type=int, default=96000, help="reasoning budget per reply (OpenRouter)")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    if args.task == "exp3":
        npz, truth, heads = _exp3_paths(args.net)
        message, key = prompts.exp3_message(DATA / "exp3", args.max_runs), "corpus"
    elif args.task == "chess":
        npz, truth, heads = _chess_paths(args.net)
        message, key = prompts.chess_message(max_runs=args.max_runs), "dataset"
    else:
        from . import exp1
        d = DATA / "chess"
        truth = json.loads((d / "nets.json").read_text())[args.net]["dataset"]
        perm = exp1.shuffled_embedding(d / f"{args.net}_full.npz", args.seed)[1]
        npz = exp1.shuffled_full_model(d / f"{args.net}_full.npz", perm, d / f"{args.net}_exp1_seed{args.seed}.npz")
        message, key, heads = exp1.exp1_prompt(args.reveal, None, mode="sandbox", max_runs=args.max_runs), None, None
        if args.no_weights:
            message = exp1.exp1_prompt(args.reveal, None, mode="context")
    if args.no_weights and args.task != "exp1":
        message = prompts.no_weights_control(message)

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    cond = "C0" if args.no_weights else "C1"
    task_name = f"exp1-sandbox-{args.reveal}" if args.task == "exp1" else args.task
    out = ROOT / "outputs" / f"{stamp}_{task_name}_{args.net}_{cond}_{args.tag}"

    client = ChatClient(provider=args.provider, model=args.model, max_tokens=args.max_tokens,
                        reasoning={"max_tokens": args.reasoning_tokens})
    conv = converse(message, npz, args.max_runs, client, out, allow_code=not args.no_weights)
    final = conv.pop("final")
    record = {"task": args.task, "net": args.net, "condition": cond, "provider": args.provider, "model": args.model,
              **conv}
    if final is not None and args.task in ("exp3", "chess"):
        parsed = evaluation.parse_final_answer(final, key)
        (out / "parsed.json").write_text(json.dumps(parsed, indent=1))
        if heads is not None:
            sc = evaluation.score(parsed, truth, heads)
            (out / "score.json").write_text(json.dumps(sc, indent=1))
            record["score"] = sc
            print(json.dumps(sc, indent=1))
    if final is not None and args.task == "exp1":
        sc = exp1.score_exp1(exp1.parse_exp1(final), perm, truth)
        (out / "perm.json").write_text(json.dumps([int(i) for i in perm]))
        (out / "score.json").write_text(json.dumps(sc, indent=1))
        record["score"] = {k: v for k, v in sc.items() if k != "true_symbols"}
        print(json.dumps(record["score"], indent=1))
    (out / "run.json").write_text(json.dumps(record, indent=1))
    print(f"logged to {out}")


if __name__ == "__main__":
    main()
