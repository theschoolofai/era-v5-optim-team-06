"""v5/dist/coll.py: the ONE place v5 calls tensor collectives (CRITIQUE3-infra P0.2 / H1, 30 Nov).
NCCL has no CPU backend (BackendConfig("nccl") maps only cuda), so a CPU tensor in a collective crashes at the first EP step (ep.global_grad_norm) or at the
first save at world > 1 (the Memory Stream all-gather). Every tensor collective in v5 goes through these wrappers; under NCCL they raise CollectiveDeviceError
on a CPU tensor at the call site, with the site name, instead of the opaque "No backend type associated with device type cpu".
comm_device(): the device a collective tensor must live on (cuda:current under NCCL, cpu otherwise). make_ar / make_ag: the trainer's all_reduce / all_gather
callables; they move any input to comm_device() and back, so callers may pass CPU tensors.
Object collectives (all_gather_object, broadcast_object_list, barrier) are not wrapped: torch moves their payload to the current CUDA device itself.
Gate: tests/gates/test_coll_nccl_guard.py (AST: no direct tensor collective outside this file; a faked NCCL backend makes every wrapper refuse a CPU tensor;
the two fixed sites put their tensors on comm_device()). A real 2-GPU NCCL smoke needs 2 GPUs (AWS): one process per GPU, NCCL refuses two ranks on one GPU."""
from __future__ import annotations
import torch
import torch.distributed as dist

_FORCE_BACKEND = None          # tests only: "nccl" fakes the backend for the device check
_FORCE_DEVICE = None           # tests only: the device that counts as the NCCL device (e.g. meta on a CPU-only box)


class CollectiveDeviceError(RuntimeError):
    pass


def backend():
    if _FORCE_BACKEND is not None:
        return _FORCE_BACKEND
    return dist.get_backend() if dist.is_available() and dist.is_initialized() else None


def comm_device() -> torch.device:
    if backend() == "nccl":
        return torch.device(_FORCE_DEVICE) if _FORCE_DEVICE is not None else torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def check(site: str, *ts) -> None:
    if backend() != "nccl":
        return
    want = comm_device().type
    for t in ts:
        for x in (t if isinstance(t, (list, tuple)) else [t]):
            if torch.is_tensor(x) and x.device.type != want:
                raise CollectiveDeviceError(f"{site}: a {x.device.type} tensor {tuple(x.shape)} {x.dtype} in a collective under NCCL; put it on coll.comm_device()")


def all_reduce(t, *a, **k):
    check("all_reduce", t); return dist.all_reduce(t, *a, **k)


def all_gather(lst, t, *a, **k):
    check("all_gather", lst, t); return dist.all_gather(lst, t, *a, **k)


def broadcast(t, *a, **k):
    check("broadcast", t); return dist.broadcast(t, *a, **k)


def all_to_all_single(out, inp, *a, **k):
    check("all_to_all_single", out, inp); return dist.all_to_all_single(out, inp, *a, **k)


def make_ar():
    """in-place sum over ranks of a tensor on any device (moved to comm_device() for the collective)"""
    def ar(t):
        c = t.to(comm_device()); all_reduce(c)
        if c is not t:
            t.copy_(c)
        return t
    return ar


def make_ag(world: int):
    """rank-ordered concatenation over ranks along dim 0, returned on the input's device"""
    def ag(t):
        c = t.to(comm_device()).contiguous(); parts = [torch.empty_like(c) for _ in range(world)]; all_gather(parts, c)
        return torch.cat(parts, 0).to(t.device)
    return ag
