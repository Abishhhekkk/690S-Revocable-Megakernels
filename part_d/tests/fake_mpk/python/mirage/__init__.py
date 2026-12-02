"""Fake MPK for CPU tests of the D1 control flow.

Models the behaviour D1 depends on:
  * launch is asynchronous (a thread decodes one step every STEP_S seconds)
  * request_revocation() + wait() stop at the next step and keep a checkpoint; wait()
    raises if the kernel finished before the revocation
  * resume() continues from the checkpoint
  * the next token depends on the weights and on this kernel's KV cache, so a KV mix-up
    between kernels changes the output
  * a completed generation consumes the requests; the next launch generates nothing until
    init_request_func() (also called at load)
  * launching, or calling init_request_func(), while another kernel runs is recorded in
    VIOLATIONS
"""
import json
import os
import threading
import time

import torch

bfloat16, int64 = "bf16", "i64"
STEP_S = float(os.environ.get("FAKE_MPK_STEP_S", "0.002"))
VIOLATIONS = []
_running = set()
_lock = threading.Lock()


def get_configurations_from_gpu(rank):
    return 96, 48


class _T:
    def __init__(self, t=None, dims=()):
        self.t, self.dims = t, tuple(t.shape) if t is not None else tuple(dims)

    def dim(self, i):
        return self.dims[i]


class PersistentKernel:
    def __init__(self, num_workers, num_local_schedulers, max_num_batched_requests,
                 max_num_batched_tokens, max_seq_length, meta_tensors, eos_token_id, **kw):
        self.num_workers, self.num_schedulers = num_workers, num_local_schedulers
        self.max_num_batched_requests = max_num_batched_requests
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_seq_length, self.meta, self.eos = max_seq_length, meta_tensors, eos_token_id
        self.attached = {}
        self._thread = None
        self._stop = threading.Event()
        self._running = self._ckpt = self._revoke = False
        self._served = False
        self.__finalized__ = False

    # graph building: remember attached tensors, accept any layer call
    def attach_input(self, torch_tensor, name):
        self.attached[name] = torch_tensor
        return _T(torch_tensor)

    def new_tensor(self, dims, **kw):
        return _T(dims=dims)

    def shuffle_tensors(self, inputs, **kw):
        return _T(dims=(sum(i.dim(0) for i in inputs),))

    def __getattr__(self, name):
        if name.endswith("_layer"):
            return lambda **kw: None
        raise AttributeError(name)

    def compile(self, output_dir):
        time.sleep(0.05)
        with open(os.path.join(output_dir, "fake_kernel.json"), "w") as f:
            json.dump(dict(workers=self.num_workers, B=self.max_num_batched_requests,
                           S=self.max_seq_length, tensors=sorted(self.attached)), f)

    def load_mpk_kernel(self, output_dir, **kw):
        with open(os.path.join(output_dir, "fake_kernel.json")) as f:
            d = json.load(f)
        assert d["B"] == self.max_num_batched_requests and d["S"] == self.max_seq_length, \
            "kernel compiled for a different config"
        self.init_request_func()            # real MPK does this once at load time

    def init_request_func(self):
        with _lock:
            if _running - {id(self)}:
                VIOLATIONS.append("init_request_func while another megakernel was running")
        self.meta["step"].zero_()
        self._served = False

    # fake decoding --------------------------------------------------------------------
    def _decode(self):
        if self._served:                     # requests already used up: nothing to do
            return
        m = self.meta
        tok, step, pl = m["tokens"], m["step"], m["prompt_lengths"]
        kv = self.attached["layer_0_k_cache"]            # this kernel's cache
        w = int(abs(self.attached["lm_head"].double().sum().item()) * 1000) % 1000
        flat = kv.view(-1)
        while not self._stop.is_set():
            done = True
            for r in range(step.shape[0]):
                if step[r] == 0:                           # prefill: KV for every prompt token
                    base0 = (r * self.max_seq_length) % flat.numel()
                    for i in range(int(pl[r]) - 1):
                        flat[(base0 + i) % flat.numel()] = int(tok[r, i]) % 97
                    step[r] = pl[r] - 1
                s = int(step[r])
                if s + 1 >= self.max_seq_length:
                    continue
                done = False
                # Write KV at position s, read positions 0..s of this request only.
                # Integer math: the default dtype is bfloat16, which would round the KV
                # term away.
                base = (r * self.max_seq_length) % flat.numel()
                t = int(tok[r, s])
                flat[(base + s) % flat.numel()] = t % 97                    # write own KV
                kv_sig = int(flat[base: base + s + 1].double().sum().item()) % 997  # read own KV
                tok[r, s + 1] = (t * 31 + kv_sig + w + s) % 50000
                step[r] = s + 1
            if done:
                self._served = True
                return
            time.sleep(STEP_S)                             # one decode step
        self._ckpt = True                                  # stopped at a step boundary

    def _start(self):
        with _lock:
            if _running - {id(self)}:
                VIOLATIONS.append(f"launched while another megakernel was running ({time.time()})")
            _running.add(id(self))
        self._stop.clear()
        self._running, self._ckpt = True, False
        self._thread = threading.Thread(target=self._decode, daemon=True)
        self._thread.start()

    def __call__(self, **kw):
        if self._running:
            raise RuntimeError("persistent kernel is already running")
        if self._ckpt:
            raise RuntimeError("checkpoint is available; call resume() to continue")
        self._start()

    def request_revocation(self):
        if not self._running:
            raise RuntimeError("persistent kernel is not running")
        self._revoke = True
        self._stop.set()

    def wait(self):
        req = self._revoke
        self._thread.join()
        self._running, self._revoke = False, False
        with _lock:
            _running.discard(id(self))
        if req and not self._ckpt:
            raise RuntimeError("kernel stopped without a resumable checkpoint")

    @property
    def checkpoint_available(self):
        return self._ckpt

    def resume(self, **kw):
        if not self._ckpt:
            raise RuntimeError("no revoked kernel checkpoint is available")
        self._start()

    def finalize(self):
        if self._running:
            self.request_revocation()
            try:
                self.wait()
            except RuntimeError:
                pass
        self.__finalized__ = True
