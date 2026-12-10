A **30–40 minute plan**: it covers everything left except "more samples" (optional at the end). 📸 marks when to take a screenshot.

## 0. Setup (once)
- Quit **Teams, Edge and Chrome** (Cmd+Q).
- Open 2 terminal tabs and run this in **both**:
```bash
cd ~/Documents/skkrt && source .venv/bin/activate
export M=~/hydra/models
# export BENCH_API_KEY=<key>   # only if oMLX asks for one
```
- In **Tab 2 only**, paste this helper for the output check:
```bash
parity() {
python - "$@" <<'EOF'
import sys, os, httpx
port, model, out = sys.argv[1:4]
h = {"Authorization": f"Bearer {os.environ['BENCH_API_KEY']}"} if os.environ.get("BENCH_API_KEY") else {}
r = httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions", headers=h, timeout=600,
  json={"model": model, "temperature": 0, "max_tokens": 200,
        "messages": [{"role": "user", "content": "Explain how a hash map works in exactly five sentences."}]})
open(out, "w").write(r.json()["choices"][0]["message"]["content"])
print(open(out).read())
EOF
}
```

## 1. MLX version check (Tab 2)
```bash
which omlx
find ~/Applications /Applications ~/.omlx -maxdepth 9 -type d -name "mlx*.dist-info" 2>/dev/null
```
📸 **SS 1:** the output

## 2. oMLX session: T4 redo, plus oMLX answers for all 3 models
**Tab 1**
```bash
omlx serve --model-dir $M --port 8000 --memory-guard-gb 11 --paged-ssd-cache-dir ~/.omlx/cache
```
**Tab 2: T4 run 1 redo**
```bash
python mlx_bench.py run --name omlx_run1 --base-url http://127.0.0.1:8000/v1 --model qwen3.5-4b \
  --scenarios cache --cache-prompt 16384 --cache-repeats 8 --cache-id t4zz91 --out results/t4_cache_omlx1.json
```
📸 **SS 2:** the `cache turn 0`–`7` lines (turn 0 should be about 11 s)

**Tab 2: oMLX answers for the output check**
```bash
parity 8000 qwen3.5-4b results/t4_parity_omlx.txt
parity 8000 qwen3.5-9b results/t9_parity_omlx.txt
parity 8000 gemma4b    results/g4_parity_omlx.txt
```
(No screenshot yet.)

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

**3c.** Tab 1: Ctrl+C, then the **same** `omlx serve` command again. Tab 2:
```bash
python mlx_bench.py run --name omlx_restart --base-url http://127.0.0.1:8000/v1 --model gemma4b \
  --scenarios cache --cache-prompt 16384 --cache-repeats 8 --cache-id g4qq71 --out results/g4_cache_omlx2.json
```
📸 **SS 3:** the 3c `cache turn 0`–`7` lines

**3d.** Tab 2:
```bash
python mlx_bench.py compare results/g4_cache_base.json results/g4_cache_omlx1.json results/g4_cache_omlx2.json
```
📸 **SS 4:** the "Prefix cache" table

## 4. mlx_lm answers for the output check (T4, T9)
Tab 1: Ctrl+C, then:
```bash
mlx_lm.server --model $M/qwen3.5-4b --port 8080
```
Tab 2:
```bash
parity 8080 $M/qwen3.5-4b results/t4_parity_base.txt
```
Tab 1: Ctrl+C, then:
```bash
mlx_lm.server --model $M/qwen3.5-9b --port 8080
```
Tab 2:
```bash
parity 8080 $M/qwen3.5-9b results/t9_parity_base.txt
```
Tab 1: Ctrl+C (stop the server).

## 5. Compare the outputs (Tab 2)
```bash
for t in g4 t4 t9; do echo "== $t"; diff results/${t}_parity_base.txt results/${t}_parity_omlx.txt && echo IDENTICAL; done
```
📸 **SS 5:** the output

## 6. Optional: more samples for T9 only (~40 min)
```bash
export F="--runs 5 --warmup 3 --concur-rounds 4 --concurrency 1,2,4,8 --prompt-sizes 512,2048,8192 --cache-repeats 6"
```
Tab 1: `mlx_lm.server --model $M/qwen3.5-9b --port 8080`. Tab 2:
```bash
python mlx_bench.py run --name mlx_lm --base-url http://127.0.0.1:8080/v1 --model $M/qwen3.5-9b $F --out results/t9_full_base.json
```
Tab 1: Ctrl+C, then `omlx serve ...` (as in step 2). Tab 2:
```bash
python mlx_bench.py run --name omlx --base-url http://127.0.0.1:8000/v1 --model qwen3.5-9b $F --out results/t9_full_omlx.json
python mlx_bench.py compare results/t9_full_base.json results/t9_full_omlx.json
```
📸 **SS 6:** all the tables (2–3 screenshots)

## 7. Send me
- SS 1–5, plus SS 6 if you ran it.
- Label each one, e.g. "SS 3".
- I'll then build the final combined report.
