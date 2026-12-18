# Workload generator

Writes a reproducible request schedule (one JSON object per line) from a config. It uses only the standard library.

```bash
python workload/gen.py poisson -o results/wl/poisson.jsonl
python workload/gen.py bursty --seed 3 --duration 30 -o out.jsonl
python workload/test_gen.py
```

Each line looks like `{"id": 17, "cls": "urgent", "arrival_s": 1.23, "prompt_len": 34, "output_len": 16, "deadline_ms": 50, "priority": 0}`.

`deadline_ms` is the time-to-first-token target for urgent requests; background requests have none.

Supported arrival patterns are poisson, bursty, gamma, random, periodic, batch, and trace replay from an Azure-format CSV, which goes in `workload/traces/` and isn't included. Presets are in `configs/`.
