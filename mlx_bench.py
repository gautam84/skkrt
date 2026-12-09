#!/usr/bin/env python3
"""
mlx_bench.py — benchmark oMLX vs mlx_lm.server / mlx_vlm.server over their OpenAI-compatible APIs.

Run ONE server at a time (same model weights, same quant), bench it, save JSON,
then compare.

  pip install httpx

  # 1) mlx_lm
  mlx_lm.server --model ~/models/<MODEL> --port 8080
  python mlx_bench.py run --name mlx_lm --base-url http://127.0.0.1:8080/v1 \
      --model ~/models/<MODEL> --out mlx_lm.json

  # 2) oMLX  (stop mlx_lm first to free unified memory)
  omlx serve --model-dir ~/models --port 8000
  python mlx_bench.py run --name omlx --base-url http://127.0.0.1:8000/v1 \
      --model <MODEL_DIR_NAME> --out omlx.json

  # 3) compare
  python mlx_bench.py compare mlx_lm.json omlx.json

Scenarios
  prefill  : concurrency 1, prompt sizes sweep, unique prefix (no cache hits)
  concur   : fixed prompt, concurrency sweep -> aggregate tok/s, TTFT p50/p95
  cache    : same long prefix sent repeatedly -> cold vs warm TTFT
"""
import argparse, asyncio, json, os, random, statistics as st, string, sys, time

try:
    import httpx
except ImportError:
    sys.exit("pip install httpx")

FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer reviews "
    "latency graphs, cache hit ratios, memory pressure and token throughput. "
)


def nonce(n=12):
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=n))


def make_prompt(approx_tokens: int, prefix: str | None = None) -> str:
    # ~1 token per 0.75 words for English filler; real count comes from usage.
    words_needed = int(approx_tokens * 0.75)
    words = FILLER.split()
    body = " ".join(words[i % len(words)] for i in range(words_needed))
    head = prefix if prefix is not None else f"[run-id {nonce()}]"
    return (
        f"{head}\n{body}\n\n"
        "Ignore the text above. Write a long, detailed technical essay about "
        "distributed systems. Do not stop early."
    )


IMAGE_URI = None  # set by --image: data URI sent with every request (VLM benchmark)


def build_content(prompt):
    if not IMAGE_URI:
        return prompt
    return [{"type": "image_url", "image_url": {"url": IMAGE_URI}},
            {"type": "text", "text": prompt}]


async def one_request(client, base_url, model, prompt, max_tokens, api_key):
    try:
        return await _one_request(client, base_url, model, prompt, max_tokens, api_key)
    except httpx.HTTPError as e:
        return {"error": f"{type(e).__name__}: {e}"}


async def _one_request(client, base_url, model, prompt, max_tokens, api_key):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": build_content(prompt)}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    t0 = time.perf_counter()
    t_first = t_last = None
    chunks = 0
    usage = None
    async with client.stream("POST", f"{base_url}/chat/completions",
                             json=payload, headers=headers) as r:
        if r.status_code != 200:
            body = (await r.aread()).decode(errors="replace")[:300]
            return {"error": f"HTTP {r.status_code}: {body}"}
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                txt = d.get("content") or d.get("reasoning_content") or d.get("reasoning")
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1
    t_end = time.perf_counter()
    if t_first is None:
        return {"error": "no tokens received"}

    if usage and usage.get("completion_tokens"):
        gen = usage["completion_tokens"]
        ptok = usage.get("prompt_tokens")
        usage_src = "usage"
    else:  # fallback: 1 streamed chunk ~= 1 token
        gen, ptok, usage_src = chunks, None, "chunks"

    ttft = t_first - t0
    decode_window = t_last - t_first
    return {
        "ttft_s": ttft,
        "e2e_s": t_end - t0,
        "prompt_tokens": ptok,
        "gen_tokens": gen,
        "prefill_tps": (ptok / ttft) if ptok else None,
        "decode_tps": ((gen - 1) / decode_window) if gen > 1 and decode_window > 0 else None,
        "usage_src": usage_src,
    }


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    f, c = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summarize(rows):
    ok = [r for r in rows if "error" not in r]
    agg = lambda key: [r[key] for r in ok if r.get(key) is not None]
    out = {"n": len(rows), "errors": len(rows) - len(ok)}
    for key in ("ttft_s", "e2e_s", "prefill_tps", "decode_tps", "prompt_tokens", "gen_tokens"):
        v = agg(key)
        out[key] = {"mean": st.mean(v) if v else None, "p50": pct(v, 50), "p95": pct(v, 95)}
    if any("error" in r for r in rows):
        out["first_error"] = next(r["error"] for r in rows if "error" in r)
    return out


async def run_batch(client, a, prompts, max_tokens):
    t0 = time.perf_counter()
    rows = await asyncio.gather(*[
        one_request(client, a.base_url, a.model, p, max_tokens, a.api_key) for p in prompts
    ])
    wall = time.perf_counter() - t0
    total_gen = sum(r.get("gen_tokens", 0) for r in rows if "error" not in r)
    return rows, wall, total_gen


async def bench(a):
    results = {"name": a.name, "base_url": a.base_url, "model": a.model,
               "max_tokens": a.max_tokens, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
               "prefill": [], "concur": [], "cache": []}
    timeout = httpx.Timeout(a.timeout, connect=10)
    limits = httpx.Limits(max_connections=max(a.concurrency) + 4)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        await wait_for_server(client, a)
        # warmup (loads model, compiles kernels)
        print(f"[{a.name}] warmup x{a.warmup} ...", flush=True)
        for _ in range(a.warmup):
            r = await one_request(client, a.base_url, a.model, make_prompt(256), 32, a.api_key)
            if "error" in r:
                sys.exit(f"warmup failed: {r['error']}")

        if "prefill" in a.scenarios:
            for size in a.prompt_sizes:
                rows = []
                for i in range(a.runs):
                    rows.append(await one_request(client, a.base_url, a.model,
                                                  make_prompt(size), a.max_tokens, a.api_key))
                s = summarize(rows)
                results["prefill"].append({"approx_prompt": size, "summary": s, "rows": rows})
                print(f"[{a.name}] prefill ~{size:>6} tok | TTFT p50 {fmt(s['ttft_s']['p50'],'s')} "
                      f"| PP {fmt(s['prefill_tps']['mean'])} t/s | TG {fmt(s['decode_tps']['mean'])} t/s",
                      flush=True)

        if "concur" in a.scenarios:
            for c in a.concurrency:
                prompts = [make_prompt(a.concur_prompt) for _ in range(c * a.concur_rounds)]
                rows_all, wall_all, gen_all = [], 0.0, 0
                for rnd in range(a.concur_rounds):
                    rows, wall, gen = await run_batch(client, a, prompts[rnd*c:(rnd+1)*c], a.max_tokens)
                    rows_all += rows; wall_all += wall; gen_all += gen
                s = summarize(rows_all)
                s["agg_gen_tps"] = gen_all / wall_all if wall_all else None
                results["concur"].append({"concurrency": c, "summary": s, "rows": rows_all})
                print(f"[{a.name}] concur {c:>3} | agg TG {fmt(s['agg_gen_tps'])} t/s | "
                      f"per-req TG {fmt(s['decode_tps']['mean'])} | TTFT p50 {fmt(s['ttft_s']['p50'],'s')} "
                      f"p95 {fmt(s['ttft_s']['p95'],'s')} | err {s['errors']}", flush=True)

        if "cache" in a.scenarios:
            prefix = f"[shared-prefix {a.cache_id or nonce()}]"
            base = make_prompt(a.cache_prompt, prefix=prefix)
            rows = []
            for i in range(a.cache_repeats):
                # same long prefix, different tail -> partial prefix hit (agent-style)
                p = base + f"\n(turn {i}: {nonce(6)})"
                r = await one_request(client, a.base_url, a.model, p, 64, a.api_key)
                r["turn"] = i
                rows.append(r)
                print(f"[{a.name}] cache turn {i} | TTFT {fmt(r.get('ttft_s'),'s')} "
                      f"| prompt {r.get('prompt_tokens')}", flush=True)
            cold = rows[0].get("ttft_s")
            warm = [r.get("ttft_s") for r in rows[1:] if r.get("ttft_s")]
            results["cache"] = {"approx_prompt": a.cache_prompt, "cold_ttft_s": cold,
                                "warm_ttft_p50_s": pct(warm, 50),
                                "speedup": (cold / pct(warm, 50)) if cold and warm else None,
                                "rows": rows}
    return results


async def wait_for_server(client, a):
    url = f"{a.base_url}/models"
    headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    deadline = time.time() + a.wait
    last = None
    while time.time() < deadline:
        try:
            r = await client.get(url, headers=headers, timeout=5)
            ids = []
            if r.status_code == 200:
                try:
                    ids = [m.get("id") for m in (r.json().get("data") or [])]
                except ValueError:
                    pass
            print(f"[{a.name}] server up at {a.base_url} (GET /models -> HTTP {r.status_code}); "
                  f"models: {ids[:10]}", flush=True)
            if ids and a.model not in ids:
                print(f"[{a.name}] WARNING: --model {a.model!r} not in /models list", flush=True)
            return
        except (httpx.HTTPError, ValueError) as e:
            last = f"{type(e).__name__}: {e}"
        await asyncio.sleep(2)
    sys.exit(f"[{a.name}] no server at {url} after {a.wait}s ({last}).\n"
             f"  - is the server running?  lsof -nP -iTCP -sTCP:LISTEN | grep -E '8000|8080'\n"
             f"  - does --base-url match its host/port and end in /v1?")


def fmt(x, unit=""):
    if x is None:
        return "  -  "
    return f"{x:7.2f}{unit}" if unit else f"{x:7.1f}"


def compare(paths):
    data = [json.load(open(p)) for p in paths]
    names = [d["name"] for d in data]
    cell = lambda v: "-" if v is None else (f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}")
    col = lambda vals: " | ".join(f"{cell(v):>10}" for v in vals)

    print(f"\n## Prefill / single-stream (max_tokens={data[0]['max_tokens']})\n")
    print("| prompt | metric | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    sizes = [e["approx_prompt"] for e in data[0]["prefill"]]
    for sz in sizes:
        ents = [next((e for e in d["prefill"] if e["approx_prompt"] == sz), None) for d in data]
        for label, key, sub in (("TTFT s p50", "ttft_s", "p50"),
                                ("PP tok/s", "prefill_tps", "mean"),
                                ("TG tok/s", "decode_tps", "mean")):
            vals = [e["summary"][key][sub] if e else None for e in ents]
            print(f"| ~{sz} | {label} | {col(vals)} |")

    print("\n## Concurrency\n")
    print("| conc | metric | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for c in [e["concurrency"] for e in data[0]["concur"]]:
        ents = [next((e for e in d["concur"] if e["concurrency"] == c), None) for d in data]
        rows = (("agg TG tok/s", lambda s: s.get("agg_gen_tps")),
                ("per-req TG", lambda s: s["decode_tps"]["mean"]),
                ("TTFT p50 s", lambda s: s["ttft_s"]["p50"]),
                ("TTFT p95 s", lambda s: s["ttft_s"]["p95"]),
                ("errors", lambda s: s["errors"]))
        for label, fn in rows:
            print(f"| {c} | {label} | {col([fn(e['summary']) if e else None for e in ents])} |")

    print("\n## Prefix cache (same long prefix, new tail each turn)\n")
    print("| metric | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for label, key in (("cold TTFT s", "cold_ttft_s"), ("warm TTFT p50 s", "warm_ttft_p50_s"),
                       ("speedup x", "speedup")):
        print(f"| {label} | {col([(d.get('cache') or {}).get(key) for d in data])} |")

    srcs = {d["name"]: {r.get("usage_src") for e in d["prefill"] for r in e["rows"]} for d in data}
    if any("chunks" in v for v in srcs.values()):
        print(f"\nNote: token counts fell back to chunk counting for: "
              f"{[k for k, v in srcs.items() if 'chunks' in v]} (no streaming usage).")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY"))
    r.add_argument("--out", required=True)
    r.add_argument("--scenarios", default="prefill,concur,cache")
    r.add_argument("--prompt-sizes", default="512,2048,8192")
    r.add_argument("--max-tokens", type=int, default=256)
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--warmup", type=int, default=2)
    r.add_argument("--concurrency", default="1,2,4,8")
    r.add_argument("--concur-prompt", type=int, default=1024)
    r.add_argument("--concur-rounds", type=int, default=2)
    r.add_argument("--cache-prompt", type=int, default=8192)
    r.add_argument("--cache-repeats", type=int, default=4)
    r.add_argument("--cache-id", help="fixed prefix id; reuse the same id after a server restart to test SSD cache persistence")
    r.add_argument("--timeout", type=float, default=900)
    r.add_argument("--wait", type=float, default=120, help="seconds to wait for server to come up")
    r.add_argument("--image", help="image file to attach to every request (VLM benchmark)")
    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+")
    a = ap.parse_args()

    if a.cmd == "compare":
        return compare(a.files)
    a.scenarios = set(a.scenarios.split(","))
    a.prompt_sizes = [int(x) for x in a.prompt_sizes.split(",")]
    a.concurrency = [int(x) for x in a.concurrency.split(",")]
    a.model = os.path.expanduser(a.model)
    if a.image:
        import base64, mimetypes
        global IMAGE_URI
        mime = mimetypes.guess_type(a.image)[0] or "image/png"
        IMAGE_URI = f"data:{mime};base64," + base64.b64encode(open(os.path.expanduser(a.image), "rb").read()).decode()
    res = asyncio.run(bench(a))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nsaved -> {a.out}")


if __name__ == "__main__":
    main()
