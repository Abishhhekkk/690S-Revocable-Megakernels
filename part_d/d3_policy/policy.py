import json
import math
from dataclasses import dataclass


def v(x):
    return x["value"] if isinstance(x, dict) and "value" in x else x


class Costs:

    def __init__(self, path):
        with open(path) as f:
            self.raw = json.load(f)
        r = self.raw
        u, b, fy, py = r["urgent"], r["background"], r["full_yield"], r["partial_yield"]
        self.n = r["num_workers"]
        self.step_ms = v(u["step_ms"])
        self.chunk = v(u["prefill_tokens_per_step"])
        self.launch_ms = v(u["launch_ms"])
        self.slow = {int(k): x for k, x in v(u["slowdown_by_workers"]).items()}
        self.batch_ms = v(b["batch_ms"])
        self.bg_tok_s = v(b["tok_s"])
        self.yield_ms = v(fy["yield_ms"])
        self.resume_ms = v(fy["resume_ms"])
        self.partial_options = v(py["options"])
        self.release_ms = v(py["release_ms"])
        self.restore_ms = v(py["restore_ms"])
        self.bg_exp = v(py["bg_fraction_exponent"])

    def prefill_steps(self, p):
        return max(1, math.ceil(p / self.chunk))

    def urgent_ms(self, p, o, workers):
        return self.launch_ms + (self.prefill_steps(p) + o - 1) * self.step_ms * self.slow[workers]

    def ttft_ms(self, p, workers):
        return self.launch_ms + self.prefill_steps(p) * self.step_ms * self.slow[workers]

    def bg_fraction(self, release):
        table = {int(k): x for k, x in v(self.raw["partial_yield"].get("bg_fraction_by_release", {})).items()}
        if release in table:
            return table[release]
        return ((self.n - release) / self.n) ** self.bg_exp


@dataclass(frozen=True)
class Action:
    kind: str
    workers: int = 0
    release: int = 0

    def __str__(self):
        return f"partial{self.workers}" if self.kind == "partial" else self.kind


@dataclass
class Prediction:
    action: Action
    start_ms: float
    ttft_ms: float
    done_ms: float
    bg_cost_tokens: float
    meets: bool


def actions(c):
    return ([Action("none")] + [Action("partial", o["workers"], o["release"]) for o in c.partial_options]
            + [Action("full", c.n)])


def predict(c, a, req, now, bg_remaining_ms, deadline_type, margin_ms):
    p, o = req["prompt_len"], req["output_len"]
    if a.kind == "none":
        start = now + bg_remaining_ms
        w, cost = c.n, 0.0
    elif a.kind == "full":
        start = now + c.yield_ms
        w = c.n
        cost = (c.yield_ms + c.urgent_ms(p, o, w) + c.resume_ms) * c.bg_tok_s / 1000
    else:
        start = now + c.release_ms
        w = a.workers
        cost = ((1 - c.bg_fraction(a.release)) * c.urgent_ms(p, o, w) + c.restore_ms) * c.bg_tok_s / 1000
    ttft = start + c.ttft_ms(p, w)
    done = start + c.urgent_ms(p, o, w)
    deadline = req.get("deadline_ms")
    if deadline is None:
        meets = True
    else:
        t = ttft if deadline_type == "ttft" else done
        meets = t <= req["arrival_ms"] + deadline - margin_ms
    return Prediction(a, start, ttft, done, cost, meets)


def backlog_meets(c, a, first, backlog, deadline_type, margin_ms):
    t = first.done_ms
    w = c.n if a.kind != "partial" else a.workers
    for r in sorted(backlog, key=lambda r: r["arrival_ms"] + (r["deadline_ms"] or math.inf)):
        if r.get("deadline_ms") is None:
            continue
        ttft = t + c.ttft_ms(r["prompt_len"], w)
        t = t + c.urgent_ms(r["prompt_len"], r["output_len"], w)
        if (ttft if deadline_type == "ttft" else t) > r["arrival_ms"] + r["deadline_ms"] - margin_ms:
            return False
    return True


class SlackPolicy:
    name = "slack"

    def __init__(self, c, deadline_type="completion", margin_ms=2.0, allowed=None, risk=0.1):
        self.c, self.dt, self.m, self.risk = c, deadline_type, margin_ms, risk
        self.acts = [a for a in actions(c) if allowed is None or a.kind in allowed]
        self.rate_per_ms = 0.0
        self.last = None

    def observe_arrival(self, t_ms):
        if self.last is not None:
            inst = 1.0 / max(1e-3, t_ms - self.last)
            self.rate_per_ms = inst if self.rate_per_ms == 0 else 0.9 * self.rate_per_ms + 0.1 * inst
        self.last = t_ms

    def decide(self, req, now, bg_remaining_ms, backlog=()):
        preds = [predict(self.c, a, req, now, bg_remaining_ms, self.dt, self.m) for a in self.acts]
        fastest = min(p.done_ms for p in preds)
        ok = [p for p in preds if p.meets and backlog_meets(self.c, p.action, p, backlog, self.dt, self.m)
              and 1 - math.exp(-self.rate_per_ms * (p.done_ms - fastest)) <= self.risk]
        if ok:
            best = min(ok, key=lambda p: (p.bg_cost_tokens, p.done_ms))
        else:
            key = (lambda p: p.ttft_ms) if self.dt == "ttft" else (lambda p: p.done_ms)
            best = min(preds, key=key)
        return best.action, preds


class FixedPolicy:

    def __init__(self, c, action, deadline_type="completion", margin_ms=2.0):
        self.c, self.a, self.dt, self.m = c, action, deadline_type, margin_ms
        self.name = f"always-{action}"

    def decide(self, req, now, bg_remaining_ms, backlog=()):
        return self.a, [predict(self.c, self.a, req, now, bg_remaining_ms, self.dt, self.m)]
