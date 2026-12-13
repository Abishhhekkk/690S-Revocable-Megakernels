import argparse
import glob
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*", "*.tokens.npy"))):
        out[os.path.basename(f)[:-len(".tokens.npy")]] = np.load(f)
    return out


def first_diff(a, b):
    idx = np.argwhere(a != b)
    if len(idx) == 0:
        return None
    idx = idx[np.lexsort((idx[:, 0], idx[:, 1]))]
    return int(idx[0][0]), int(idx[0][1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    a = p.parse_args()
    runs = load(a.dir)
    bases = {k: v for k, v in runs.items() if k.startswith("base")}
    rels = {k: v for k, v in runs.items() if not k.startswith("base")}
    ref_name = sorted(bases)[0]
    ref = bases[ref_name]

    groups = []
    for k, v in sorted(bases.items()):
        for g in groups:
            if np.array_equal(g[0], v):
                g[1].append(k)
                break
        else:
            groups.append([v, [k]])
    print(f"baselines: {len(bases)} runs, {len(groups)} distinct outputs: "
          + "; ".join(f"#{i} x{len(g[1])}" for i, g in enumerate(groups)))
    rows_same = all(np.array_equal(ref[0], ref[r]) for r in range(ref.shape[0]))
    print(f"all 8 rows identical within the reference run: {rows_same}")

    events = []
    for k, v in sorted(bases.items()):
        d = first_diff(ref, v)
        if d:
            events.append(("baseline", k, d, int(ref[d]), int(v[d])))
    for k, v in sorted(rels.items()):
        match = [i for i, g in enumerate(groups) if np.array_equal(g[0], v)]
        d = first_diff(ref, v)
        print(f"{k}: " + (f"matches baseline output #{match[0]}" if match else "matches no baseline")
              + (f", first diff vs {ref_name} at row {d[0]} pos {d[1]}" if d else ", identical"))
        if d:
            events.append(("release", k, d, int(ref[d]), int(v[d])))

    if not events:
        print("RESULT no divergences to analyse")
        return
    models = {dt: AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt).cuda().eval()
              for dt in (torch.bfloat16, torch.float32)}
    res = []
    seen = {}
    for kind, name, (r, pos), t_ref, t_run in events:
        key = (r, pos, t_ref, t_run)
        if key not in seen:
            ids = torch.tensor(ref[r, :pos], dtype=torch.long).cuda()[None]
            info = {}
            for dt, m in models.items():
                with torch.no_grad():
                    lg = m(ids).logits[0, -1].float()
                top = torch.topk(lg, 5)
                info[str(dt).split(".")[-1]] = dict(
                    top5=[(int(i), round(float(x), 4)) for x, i in zip(top.values, top.indices)],
                    ref_logit=float(lg[t_ref]), run_logit=float(lg[t_run]),
                    gap=float(lg[t_ref] - lg[t_run]),
                    run_rank=int((lg > lg[t_run]).sum()))
            seen[key] = info
        e = dict(kind=kind, run=name, row=r, pos=pos, ref_token=t_ref, run_token=t_run, **seen[key])
        res.append(e)
        print("RESULT " + json.dumps(e))
    json.dump(res, open(os.path.join(a.dir, "divergence.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
