Here are the same tests as plain commands. Use 3 terminal tabs. Run one server at a time: stop it with Ctrl+C before starting the next.

## 0. Setup (every tab, once)
```bash
cd <folder with mlx_bench.py> && source .venv/bin/activate
export M=~/models
export G4=<gemma-4b-folder> T4=<4b-text-folder> T9=<9b-text-folder>
mkdir -p results
# export BENCH_API_KEY=<key>   # if oMLX needs it
```
- **Tab 1** runs the server. **Tab 2** runs the benchmark. **Tab 3** logs memory.
- Quit the oMLX menu bar app first, so nothing else is using port 8000.

**Memory logger (Tab 3).** Start it before each benchmark and stop it with Ctrl+C afterwards. Change `<name>` each time:
```bash
while true; do echo "$(date +%T) $(sysctl -n vm.swapusage)"; sleep 2; done | tee results/mem_<name>.log
```

## 1. Record the setup
```bash
{ sw_vers; sysctl -n hw.memsize; python --version; pip show mlx mlx-lm mlx-vlm | grep -E '^(Name|Version)'; omlx --version; du -sh $M/$G4 $M/$T4 $M/$T9; } | tee results/env.txt
```

## 2. Find why oMLX is slower on long prompts (T9)
**2a. mlx_lm**
```bash
# Tab 1
mlx_lm.server --model $M/$T9 --port 8080
# Tab 2
python mlx_bench.py run --name mlx_lm --base-url http://127.0.0.1:8080/v1 --model $M/$T9 \
  --scenarios prefill --prompt-sizes 2048,8192 --runs 5 --out results/t9_diag_mlxlm.json
```
**2b. oMLX A: no SSD cache, small RAM cache**
```bash
# Tab 1
omlx serve --model-dir $M --port 8000 --memory-guard-gb 11 --hot-cache-max-size 5%
# Tab 2
python mlx_bench.py run --name omlx_A --base-url http://127.0.0.1:8000/v1 --model $T9 \
  --scenarios prefill --prompt-sizes 2048,8192 --runs 5 --out results/t9_diag_omlxA.json
```
**2c. oMLX B: SSD cache on**
```bash
# Tab 1
omlx serve --model-dir $M --port 8000 --memory-guard-gb 11 --paged-ssd-cache-dir ~/.omlx/cache
# Tab 2
python mlx_bench.py run --name omlx_B --base-url http://127.0.0.1:8000/v1 --model $T9 \
  --scenarios prefill --prompt-sizes 2048,8192 --runs 5 --out results/t9_diag_omlxB.json
```
**2d. Compare**
```bash
python mlx_bench.py compare results/t9_diag_mlxlm.json results/t9_diag_omlxA.json results/t9_diag_omlxB.json
```

## 3. Cache test with more repeats, plus SSD restart test
Repeat this for each model:
| Model | `$X` | Baseline server | `$P` (prompt size) |
|---|---|---|---|
| T9 | `$T9` | `mlx_lm.server` | 8192 |
| T4 | `$T4` | `mlx_lm.server` | 16384 |
| G4 | `$G4` | `mlx_vlm.server` | 16384 |

```bash
export X=$T9 P=8192 TAG=t9      # change for each model
```
**3a. Baseline**
```bash
# Tab 1
mlx_lm.server --model $M/$X --port 8080        # use mlx_vlm.server for G4
# Tab 2
python mlx_bench.py run --name baseline --base-url http://127.0.0.1:8080/v1 --model $M/$X \
  --scenarios cache --cache-prompt $P --cache-repeats 8 --cache-id bench_$TAG \
  --out results/${TAG}_cache_base.json
```
**3b. oMLX run 1**
```bash
# Tab 1
omlx serve --model-dir $M --port 8000 --memory-guard-gb 11 --paged-ssd-cache-dir ~/.omlx/cache
# Tab 2
python mlx_bench.py run --name omlx_run1 --base-url http://127.0.0.1:8000/v1 --model $X \
  --scenarios cache --cache-prompt $P --cache-repeats 8 --cache-id bench_$TAG \
  --out results/${TAG}_cache_omlx1.json
```
**3c. Restart oMLX, then run 2 with the same `--cache-id`**
```bash
# Tab 1: Ctrl+C, then the same serve command again
omlx serve --model-dir $M --port 8000 --memory-guard-gb 11 --paged-ssd-cache-dir ~/.omlx/cache
# Tab 2
python mlx_bench.py run --name omlx_restart --base-url http://127.0.0.1:8000/v1 --model $X \
  --scenarios cache --cache-prompt $P --cache-repeats 8 --cache-id bench_$TAG \
  --out results/${TAG}_cache_omlx2.json
```
**3d. Compare**
```bash
python mlx_bench.py compare results/${TAG}_cache_base.json results/${TAG}_cache_omlx1.json results/${TAG}_cache_omlx2.json
```
Check `omlx_restart`'s **cold TTFT**. If it's close to the warm TTFT, the SSD cache survived the restart.

## 4. More samples (with the memory logger running in Tab 3)
```bash
export X=$G4 TAG=g4      # then T4, then T9
export F="--runs 5 --warmup 3 --concur-rounds 4 --concurrency 1,2,4,8 --prompt-sizes 512,2048,8192 --cache-repeats 6"
```
**4a. Baseline**
```bash
# Tab 1
mlx_vlm.server --model $M/$X --port 8080       # use mlx_lm.server for T4/T9
# Tab 2
python mlx_bench.py run --name baseline --base-url http://127.0.0.1:8080/v1 --model $M/$X $F \
  --out results/${TAG}_full_base.json
```
**4b. oMLX**
```bash
# Tab 1
omlx serve --model-dir $M --port 8000 --memory-guard-gb 11 --paged-ssd-cache-dir ~/.omlx/cache
# Tab 2
python mlx_bench.py run --name omlx --base-url http://127.0.0.1:8000/v1 --model $X $F \
  --out results/${TAG}_full_omlx.json
```
**4c. Compare**
```bash
python mlx_bench.py compare results/${TAG}_full_base.json results/${TAG}_full_omlx.json
```
If the swap line in `mem_*.log` keeps growing during the T9 run at 8 requests at once, drop that row.

## 5. Output check (once per model, with each server running in turn)
```bash
# Baseline server on 8080:
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d "{\"model\":\"$M/$X\",\"temperature\":0,\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"Explain how a hash map works in exactly five sentences.\"}]}" \
  | python -c "import sys,json;print(json.load(sys.stdin)['choices'][0]['message']['content'])" > results/${TAG}_parity_base.txt

# oMLX on 8000:
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -H "Authorization: Bearer $BENCH_API_KEY" \
  -d "{\"model\":\"$X\",\"temperature\":0,\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"Explain how a hash map works in exactly five sentences.\"}]}" \
  | python -c "import sys,json;print(json.load(sys.stdin)['choices'][0]['message']['content'])" > results/${TAG}_parity_omlx.txt

diff results/${TAG}_parity_base.txt results/${TAG}_parity_omlx.txt
```
Empty output means identical. Small wording differences are fine.

## Between runs
- Wait about 2 minutes between servers so the Mac can cool down. Keep it plugged in.

## When finished
```bash
zip -r results.zip results
```
Upload the zip here, and I'll build the combined report.
