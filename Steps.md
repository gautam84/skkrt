Here's the updated plan from where you are now. 📸 marks when to take a screenshot.

## 0. Restore stashed work (Tab 2)
```bash
cd ~/Documents/skkrt
git stash list
git stash pop
ls results
```
📸 **SS A:** the output (only if `pop` shows a conflict or error)

## 1. Replace the `parity` helper (Tab 2)
```bash
parity() {
python - "$@" <<'EOF'
import sys, os, httpx
port, model, out = sys.argv[1:4]
h = {"Authorization": f"Bearer {os.environ['BENCH_API_KEY']}"} if os.environ.get("BENCH_API_KEY") else {}
r = httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions", headers=h, timeout=600,
  json={"model": model, "temperature": 0, "max_tokens": 400,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Explain how a hash map works in exactly five sentences."}]})
m = r.json()["choices"][0]["message"]
txt = m.get("content") or m.get("reasoning_content") or m.get("reasoning") or str(m)
open(out, "w").write(txt)
print(txt[:300])
EOF
}
```

## 2. oMLX answers (oMLX still running in Tab 1)
If it isn't running, start it in Tab 1:
```bash
omlx serve --model-dir $M --port 8000 --memory-guard-gb 11 --paged-ssd-cache-dir ~/.omlx/cache
```
Tab 2:
```bash
parity 8000 qwen3.5-4b results/t4_parity_omlx.txt
parity 8000 qwen3.5-9b results/t9_parity_omlx.txt
parity 8000 gemma4b    results/g4_parity_omlx.txt
```
(No screenshot; just check that each one prints text, not an error.)

## 3. G4 cache test
**3a.** Tab 1: Ctrl+C, then:
```bash
mlx_vlm.server --model $M/gemma4b --port 8080
```
Tab 2:
```bash
python mlx_bench.py run --name baseline --base-url http://127.0.0.1:8080/v1 --model $M/gemma4b \
  --scenarios cache --cache-prompt 16384 --cache-repeats 8 --cache-id g4qq71 --out results/g4_cache_base.json
parity 8080 $M/gemma4b results/g4_parity_base.txt
```

**3b.** Tab 1: Ctrl+C, then:
```bash
omlx serve --model-dir $M --port 8000 --memory-guard-gb 11 --paged-ssd-cache-dir ~/.omlx/cache
```
Tab 2:
```bash
python mlx_bench.py run --name omlx_run1 --base-url http://127.0.0.1:8000/v1 --model gemma4b \
  --scenarios cache --cache-prompt 16384 --cache-repeats 8 --cache-id g4qq71 --out results/g4_cache_omlx1.json
```
📸 **SS B:** the `cache turn 0`–`7` lines (turn 0 should be slow, i.e. cold)

**3c.** Tab 1: Ctrl+C, then the **same** `omlx serve` command again. Tab 2:
```bash
python mlx_bench.py run --name omlx_restart --base-url http://127.0.0.1:8000/v1 --model gemma4b \
  --scenarios cache --cache-prompt 16384 --cache-repeats 8 --cache-id g4qq71 --out results/g4_cache_omlx2.json
```
📸 **SS C:** the `cache turn 0`–`7` lines (turn 0 should be fast)

**3d.** Tab 2:
```bash
python mlx_bench.py compare results/g4_cache_base.json results/g4_cache_omlx1.json results/g4_cache_omlx2.json
```
📸 **SS D:** the "Prefix cache" table

## 4. mlx_lm answers (T4, T9)
Tab 1: Ctrl+C, then `mlx_lm.server --model $M/qwen3.5-4b --port 8080`. Tab 2:
```bash
parity 8080 $M/qwen3.5-4b results/t4_parity_base.txt
```
Tab 1: Ctrl+C, then `mlx_lm.server --model $M/qwen3.5-9b --port 8080`. Tab 2:
```bash
parity 8080 $M/qwen3.5-9b results/t9_parity_base.txt
```
Tab 1: Ctrl+C.

## 5. Compare the answers (Tab 2)
```bash
for t in g4 t4 t9; do echo "== $t"; diff results/${t}_parity_base.txt results/${t}_parity_omlx.txt && echo IDENTICAL; done
```
📸 **SS E:** the output

## 6. Optional: more samples for T9 (~40 min)
```bash
export F="--runs 5 --warmup 3 --concur-rounds 4 --concurrency 1,2,4,8 --prompt-sizes 512,2048,8192 --cache-repeats 6"
```
Tab 1: `mlx_lm.server --model $M/qwen3.5-9b --port 8080`. Tab 2:
```bash
python mlx_bench.py run --name mlx_lm --base-url http://127.0.0.1:8080/v1 --model $M/qwen3.5-9b $F --out results/t9_full_base.json
```
Tab 1: Ctrl+C, then `omlx serve ...` (as in 3b). Tab 2:
```bash
python mlx_bench.py run --name omlx --base-url http://127.0.0.1:8000/v1 --model qwen3.5-9b $F --out results/t9_full_omlx.json
python mlx_bench.py compare results/t9_full_base.json results/t9_full_omlx.json
```
📸 **SS F:** all the tables

## 7. Send
- SS B–E, plus SS A and SS F if applicable.
- Then I'll build the final report.
