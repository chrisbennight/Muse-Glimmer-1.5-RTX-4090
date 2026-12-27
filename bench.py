#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible chat server (written for Muse Glimmer 1.5 on llama.cpp).

Measures, per concurrency level: time to first token, decode tokens/s per stream and in total.
With --prompt-tokens it sends a long synthetic document first, to measure prefill speed and
check that a large context really fits.

  ./bench.py                       # 1, 2 and 4 parallel sessions, 800 new tokens each
  ./bench.py --sessions 1 --prompt-tokens 100000 --followup
Standard library only. Set API_KEY in the environment if the server requires one.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import threading
import time
import urllib.request

TASKS = [
    "Write a Python module implementing an LRU cache with TTL expiry, including type hints, docstrings and unit tests.",
    "Write a Rust program that parses a CSV file without external crates and prints per-column statistics. Explain the design.",
    "Write a TypeScript implementation of a debounced, cancellable fetch wrapper with retries and exponential backoff, with tests.",
    "Write a Go HTTP server with graceful shutdown, structured logging middleware and a rate limiter. Explain each part.",
]

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa "
         "quebec romeo sierra tango uniform victor whiskey xray yankee zulu ledger invoice shipment warehouse "
         "customer account balance transfer region quarter revenue margin forecast contract renewal").split()


def filler(n_tokens: int, rng: random.Random) -> tuple[str, str]:
    """A synthetic log of roughly n_tokens tokens holding one fact to retrieve; returns (text, secret)."""
    secret = f"{rng.randrange(10**6):06d}"
    lines, approx = [], 0
    needle_at = None
    target_lines = max(1, n_tokens // 26)   # ~26 tokens a line, measured on the Glimmer tokenizer
    needle_line = rng.randrange(target_lines // 4, max(target_lines // 4 + 1, 3 * target_lines // 4))
    for i in range(target_lines):
        if i == needle_line:
            lines.append(f"record {i}: NOTE the vault access code is {secret}; do not lose it.")
        else:
            w = " ".join(rng.choice(WORDS) for _ in range(8))
            lines.append(f"record {i}: {w} amount={rng.randrange(10**5)} ref={rng.randrange(10**8):08d}")
    return "\n".join(lines), secret


def auth_headers():
    key = os.environ.get("API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def run_stream(url, model, messages, args, out, idx, barrier):
    body = {
        "model": model, "messages": messages, "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": args.max_tokens, "reasoning_effort": args.effort,
        "temperature": args.temperature, "top_p": 0.95, "top_k": 64, "seed": args.seed + idx,
    }
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **auth_headers()})
    barrier.wait()
    t0 = time.perf_counter()
    t_first = t_last = t_visible = None
    longest_gap = 0.0
    usage, text, answer, finish = None, [], [], None
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                    if piece or d.get("tool_calls"):
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        if t_last is not None:
                            longest_gap = max(longest_gap, now - t_last)
                        if t_visible is None and (d.get("content") or "").strip():
                            t_visible = now
                        t_last = now
                        text.append(piece)
                        answer.append(d.get("content") or "")
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
    except Exception as e:  # report, don't hide
        out[idx] = {"error": repr(e)}
        return
    t_end = time.perf_counter()
    out[idx] = {"t0": t0, "t_first": t_first, "t_last": t_last or t_end, "t_end": t_end,
                "t_visible": t_visible, "longest_gap": longest_gap,
                "usage": usage or {}, "finish": finish, "text": "".join(text), "answer": "".join(answer)}


def branch_trial(args, model):
    """Replay the parent and two workers from issue #2, including the return to the parent."""
    system = "Return only the requested code or tool call."
    records = "Read the following records.\n" + "".join(f"row {i} holds sample data.\n" for i in range(args.rows))
    records += "Main code ORCHID. First worker code MAPLE. Second worker code LARCH."
    history = [{"role": "system", "content": args.prefix + system},
               {"role": "user", "content": records},
               {"role": "user", "content": "Give the main code."}]
    start = time.perf_counter()
    rows = {}

    def request(name, messages, expected, barrier, delay=0):
        if delay:
            time.sleep(delay)
        out = [None]
        run_stream(args.url, model, messages, args, out, 0, barrier)
        result = out[0]
        if "error" in result:
            raise RuntimeError(f"{name}: {result['error']}")
        usage = result["usage"]
        visible = result["t_visible"]
        rows[name] = {
            "start_s": result["t0"] - start,
            "stream_start_s": None if result["t_first"] is None else result["t_first"] - start,
            "stream_end_s": None if result["t_first"] is None else result["t_last"] - start,
            "visible_s": None if visible is None else visible - result["t0"],
            "elapsed_s": result["t_end"] - result["t0"],
            "max_stream_gap_s": result["longest_gap"],
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "finish": result["finish"],
            "correct": result["answer"].strip() == expected,
        }
        return {"role": "assistant", "content": result["answer"]}

    first = request("initial", history, "ORCHID", threading.Barrier(1))
    request("repeat", history, "ORCHID", threading.Barrier(1))
    history.append(first)
    branches = []
    for i, role in enumerate(("main", "first worker", "second worker")):
        prefix = history
        if i and args.unrelated:
            prefix = [{"role": "system", "content": f"Worker {i}. " + args.prefix + system}, *history[1:]]
        branches.append(prefix + [{"role": "user", "content": f"Give the {role} code."}])

    barrier = threading.Barrier(1 if args.stagger else 3)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(request, name, branches[i], expected, barrier, i * args.stagger)
                   for i, (name, expected) in enumerate(zip(("parent", "worker1", "worker2"),
                                                            ("ORCHID", "MAPLE", "LARCH")))]
        parent, _, _ = [future.result() for future in futures]
    request("resume", branches[0] + [parent, {"role": "user", "content": "Repeat that code."}],
            "ORCHID", threading.Barrier(1))
    print(json.dumps({"model": model, "rows": args.rows, "stagger_s": args.stagger,
                      "unrelated": args.unrelated, "wall_s": time.perf_counter() - start, "requests": rows}))
    if not all(row["correct"] for row in rows.values()):
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--sessions", default="1,2,4", help="comma-separated concurrency levels")
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--prompt-tokens", type=int, default=0, help="prepend a synthetic document of about this many tokens")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--followup", action="store_true",
                    help="after each answer send a second turn on the same history, to measure prompt-cache reuse")
    ap.add_argument("--json", action="store_true", help="print one JSON line per level")
    ap.add_argument("--branch", action="store_true", help="run the six-request branching trial and print JSON")
    ap.add_argument("--rows", type=int, default=3500, help="synthetic records for --branch")
    ap.add_argument("--prefix", default="", help="system prompt prefix for a fresh --branch history")
    ap.add_argument("--stagger", type=float, default=0, help="seconds between --branch launches")
    ap.add_argument("--unrelated", action="store_true", help="break the shared system prefix for both workers")
    args = ap.parse_args()

    with urllib.request.urlopen(urllib.request.Request(args.url + "/v1/models", headers=auth_headers()), timeout=10) as r:
        model = json.load(r)["data"][0]["id"]

    if args.branch:
        return branch_trial(args, model)

    for n in [int(x) for x in args.sessions.split(",")]:
        for rep in range(args.repeat):
            rng = random.Random(args.seed + 1000 * n + rep)
            convs, secrets = [], []
            for i in range(n):
                if args.prompt_tokens:
                    doc, secret = filler(args.prompt_tokens, rng)
                    q = (f"{doc}\n\nIn the records above there is one NOTE line. What is the vault access code? "
                         f"Answer with the code, then write a short poem about data.")
                    secrets.append(secret)
                else:
                    q = TASKS[(i + rep) % len(TASKS)]
                convs.append([{"role": "user", "content": q}])
            out = [None] * n
            barrier = threading.Barrier(n)
            threads = [threading.Thread(target=run_stream, args=(args.url, model, convs[i], args, out, i, barrier))
                       for i in range(n)]
            wall0 = time.perf_counter()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            wall = time.perf_counter() - wall0
            errs = [o["error"] for o in out if "error" in o]
            if errs:
                print(f"sessions={n}: ERROR {errs}")
                continue
            ok = [o for o in out if o["t_first"] is not None]
            per, ttft, ptoks, ctoks = [], [], [], []
            for o in ok:
                c = o["usage"].get("completion_tokens", 0)
                dt = max(o["t_last"] - o["t_first"], 1e-9)
                per.append(c / dt)
                ttft.append(o["t_first"] - o["t0"])
                ptoks.append(o["usage"].get("prompt_tokens", 0))
                ctoks.append(c)
            dec_window = max(o["t_last"] for o in ok) - min(o["t_first"] for o in ok)
            total = sum(ctoks) / max(dec_window, 1e-9)
            row = {"sessions": n, "prompt_tokens": ptoks, "completion_tokens": ctoks,
                   "ttft_s": [round(x, 2) for x in ttft],
                   "decode_tps_per_stream": [round(x, 1) for x in per],
                   "decode_tps_total": round(total, 1), "wall_s": round(wall, 1),
                   "finish": [o["finish"] for o in ok]}
            if args.prompt_tokens:
                row["prefill_tps"] = [round(p / t, 0) for p, t in zip(ptoks, ttft)]
                row["recall_ok"] = [s in o["answer"] for s, o in zip(secrets, ok)]
            if args.json:
                print(json.dumps(row), flush=True)
            else:
                avg = sum(per) / len(per)
                extra = ""
                if args.prompt_tokens:
                    extra = f" | prompt {ptoks[0]} tok, prefill {row['prefill_tps'][0]:.0f} tok/s, recall {row['recall_ok']}"
                print(f"sessions={n}: {avg:6.1f} tok/s per stream, {total:6.1f} tok/s total, "
                      f"TTFT {sum(ttft)/len(ttft):.2f}s, {sum(ctoks)} tokens in {wall:.1f}s{extra}", flush=True)
            if args.followup:
                # second turn: the whole first exchange is a prefix of this prompt, so a working
                # prompt cache makes the time to first token small and reports cached tokens
                convs2 = [c + [{"role": "assistant", "content": o["answer"]},
                               {"role": "user", "content": "Thanks. Now summarise your previous answer in two sentences."}]
                          for c, o in zip(convs, ok)]
                out2 = [None] * n
                barrier = threading.Barrier(n)
                threads = [threading.Thread(target=run_stream, args=(args.url, model, convs2[i], args, out2, i, barrier))
                           for i in range(n)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                errs = [o["error"] for o in out2 if "error" in o]
                if errs:
                    print(f"  follow-up: ERROR {errs}")
                    continue
                t2 = [o["t_first"] - o["t0"] for o in out2 if o["t_first"] is not None]
                cached = [(o["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") for o in out2]
                p2 = [o["usage"].get("prompt_tokens") for o in out2]
                print(f"  follow-up turn: TTFT {[round(x, 2) for x in t2]}s, prompt {p2} tok, cached {cached} tok", flush=True)


if __name__ == "__main__":
    main()
