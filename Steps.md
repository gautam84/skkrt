This is a zsh quirk. Unlike bash, zsh doesn't split `$F` into separate flags, so the script receives the whole string as a single argument. Use `${=F}`, or skip the variable and type the flags out.

**mlx_lm run (Tab 2)**
```bash
python mlx_bench.py run --name mlx_lm --base-url http://127.0.0.1:8080/v1 --model $M/qwen3.5-9b \
  --runs 5 --warmup 3 --concur-rounds 4 --concurrency 1,2,4,8 --prompt-sizes 512,2048,8192 --cache-repeats 6 \
  --out results/t9_full_base.json
```

**Then oMLX.** Tab 1: Ctrl+C, then:
```bash
omlx serve --model-dir $M --port 8000 --memory-guard-gb 11 --paged-ssd-cache-dir ~/.omlx/cache
```
Tab 2:
```bash
python mlx_bench.py run --name omlx --base-url http://127.0.0.1:8000/v1 --model qwen3.5-9b \
  --runs 5 --warmup 3 --concur-rounds 4 --concurrency 1,2,4,8 --prompt-sizes 512,2048,8192 --cache-repeats 6 \
  --out results/t9_full_omlx.json
```

**Compare**
```bash
python mlx_bench.py compare results/t9_full_base.json results/t9_full_omlx.json
```
📸 **SS F:** all the tables (2–3 screenshots)

Each run takes about 20 minutes. Keep other apps closed while they run.
