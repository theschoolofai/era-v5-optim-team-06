"""Gate CRITIQUE2 H3 + item 12 (OverlapMuon AND ShardedMuon) (shard/overlap gates with clip, accumulation, a skipped step and AdamW parameters). 2 and 4 gloo ranks, CPU.
Per optimizer step: 2 micro-batches (DDP no_sync on the first), the trainer's rule (norm of all grads -> finite check; D13 clip at 1e-3 on the AdamW group only), then
OverlapMuon + AdamW step, or on a non-finite step discard_pending() + zero_grad. Steps: x1, NaN (skipped), x2, x3.
Reference: one process, plain optim.Muon + AdamW, the same micro-batches, the NaN step left out entirely.
Pass: every rank's params AND Muon momentum AND AdamW state bit-identical to the reference; the clip changed the AdamW grads and left every Muon grad untouched."""
import os, sys, tempfile, torch, torch.distributed as dist, torch.multiprocessing as mp
sys.path.insert(0, (os.environ.get("V5_REPO") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(globals().get("__file__") or os.path.join(os.getcwd(), "tests", "gates", "_"))), "..", ".."))))
SH = [(96, 32), (32, 96), (32, 32), (32, 32), (128, 32), (32, 128), (512, 8), (64, 64), (4, 32, 48)]
VEC = [(32,), (64,), (7,)]
class M(torch.nn.Module):
    def __init__(self):
        super().__init__(); torch.manual_seed(0)
        self.ps = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(*s) * 0.02) for s in SH])
        self.vs = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(*s) * 0.1) for s in VEC])
        g = torch.Generator().manual_seed(9); self.C = [torch.randn(*s, generator=g) for s in SH + VEC]
    def forward(self, x):
        return sum((torch.tanh(p * x) * c).sum() for p, c in zip(list(self.ps) + list(self.vs), self.C))
STEPS = [(1.0, 1.1), "nan", (1.3, 0.9), (0.7, 1.2)]
def opts(m, cls, impl):
    ps = list(m.ps)
    mu = cls([{"params": ps[:6] + [ps[8]], "lr": 0.02, "weight_decay": 0.1}, {"params": ps[6:8], "lr": 0.2}], lr=0.02, ns_impl=impl)
    ad = torch.optim.AdamW(list(m.vs), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0)
    return mu, ad
def finish(m, mu, ad, finite, log):
    allp = [p for p in m.parameters() if p.grad is not None]
    gn = float(torch.nn.utils.clip_grad_norm_(allp, float("inf"))); finite = finite and torch.isfinite(torch.tensor(gn)).item()
    if finite:
        mg = [p.grad.clone() for p in m.ps]; ag = [p.grad.clone() for p in m.vs]
        torch.nn.utils.clip_grad_norm_(list(m.vs), 1e-3)                 # D13: AdamW group only
        log.append((all(torch.equal(a, p.grad) for a, p in zip(mg, m.ps)), any(not torch.equal(a, p.grad) for a, p in zip(ag, m.vs))))
        mu.step(); ad.step()
    elif hasattr(mu, "discard_pending"):
        mu.discard_pending()
    mu.zero_grad(set_to_none=True); ad.zero_grad(set_to_none=True)
def state(m, mu, ad):
    return {"p": [p.detach().clone() for p in m.parameters()], "buf": [mu.state[p]["buf"].clone() for p in m.ps],
            "adam": [(ad.state[p]["exp_avg"].clone(), ad.state[p]["exp_avg_sq"].clone()) for p in m.vs]}
def ref(impl):
    from v5.optim.optim import Muon
    m = M(); mu, ad = opts(m, Muon, impl); log = []
    for st in STEPS:
        if st == "nan": continue
        for x in st: m(torch.tensor(x)).backward()
        finish(m, mu, ad, True, log)
    return state(m, mu, ad)
def worker(rank, world, port, out, impl, which):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world); torch.set_num_threads(1)
    from v5.optim.muon_overlap import OverlapMuon
    from v5.optim.muon_shard import ShardedMuon
    m = M(); ddp = torch.nn.parallel.DistributedDataParallel(m, bucket_cap_mb=0.01)
    mu, ad = opts(m, OverlapMuon if which == "overlap" else ShardedMuon, impl); log = []
    if which == "overlap": mu.attach(ddp)
    for st in STEPS:
        xs = (1.0, 1.0) if st == "nan" else st
        with ddp.no_sync():
            ddp(torch.tensor(xs[0])).backward()
        loss = ddp(torch.tensor(xs[1]))
        if st == "nan": loss = loss * float("nan")
        loss.backward()
        fl = torch.tensor([0.0 if (st != "nan") else 1.0]); dist.all_reduce(fl)
        finish(m, mu, ad, float(fl) == 0.0, log)
    torch.save({**state(m, mu, ad), "log": log}, f"{out}/r{rank}.pt"); dist.destroy_process_group()
if __name__ == "__main__":
    torch.set_num_threads(1); ok = True
    for impl in ("stock", "chunked"):
        R = ref(impl)
        for world, which in ((2, "overlap"), (4, "overlap"), (2, "shard"), (4, "shard")):
            d = tempfile.mkdtemp(); mp.spawn(worker, args=(world, 29700 + world + (20 if impl == "chunked" else 0) + (40 if which == "shard" else 0), d, impl, which), nprocs=world, join=True)
            same, clip_ok = True, True
            for r in range(world):
                S = torch.load(f"{d}/r{r}.pt")
                same &= all(torch.equal(a, b) for a, b in zip(S["p"], R["p"])) and all(torch.equal(a, b) for a, b in zip(S["buf"], R["buf"])) \
                    and all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(S["adam"], R["adam"]))
                clip_ok &= len(S["log"]) == 3 and all(mu_untouched and adam_clipped for mu_untouched, adam_clipped in S["log"])
            print(f"{which} {impl} world {world}: params + Muon momentum + AdamW state bit-identical to the reference (NaN step dropped): {same}; clip only on AdamW: {clip_ok}")
            ok &= same and clip_ok
    print("MUON_OVERLAP_H3_GATES_PASS" if ok else "MUON_OVERLAP_H3_GATES_FAIL")
