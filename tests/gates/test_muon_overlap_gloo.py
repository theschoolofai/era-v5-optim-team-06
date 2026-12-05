"""Gate: OverlapMuon (momentum + owned NS in the DDP comm-hook callbacks, exchange + apply in step) on 2 and 4 gloo ranks (CPU) gives parameters bit-identical to
plain single-process optim.Muon after 3 steps, on every rank; small buckets (several hooks per backward); stock and chunked NS; a 3-D expert stack sharded by expert,
an lr x10 group, and weight decay on one group. Every rank sees the same batch, so the averaged gradient equals the single-process one exactly (world a power of 2)."""
import os, sys, tempfile, torch, torch.distributed as dist, torch.multiprocessing as mp
sys.path.insert(0, (os.environ.get("V5_REPO") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(globals().get("__file__") or os.path.join(os.getcwd(), "tests", "gates", "_"))), "..", ".."))))
SH = [(96, 32), (32, 96), (32, 32), (32, 32), (128, 32), (32, 128), (512, 8), (64, 64), (4, 32, 48)]
class M(torch.nn.Module):
    def __init__(self):
        super().__init__(); torch.manual_seed(0)
        self.ps = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(*s) * 0.02) for s in SH])
        g = torch.Generator().manual_seed(9); self.C = [torch.randn(*s, generator=g) for s in SH]
    def forward(self, x):
        return sum((torch.tanh(p * x) * c).sum() for p, c in zip(self.ps, self.C))
def opt_for(m, cls, impl):
    ps = list(m.ps); return cls([{"params": ps[:6] + [ps[8]], "lr": 0.02, "weight_decay": 0.1}, {"params": ps[6:8], "lr": 0.2}], lr=0.02, ns_impl=impl)
XS = [1.0, 1.3, 0.7]
def ref(impl):
    from v5.optim.optim import Muon
    m = M(); o = opt_for(m, Muon, impl)
    for x in XS:
        m.zero_grad(set_to_none=True); m(torch.tensor(x)).backward(); o.step()
    return [p.detach().clone() for p in m.ps]
def worker(rank, world, port, out, impl):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world); torch.set_num_threads(1)
    from v5.optim.muon_overlap import OverlapMuon
    m = M(); ddp = torch.nn.parallel.DistributedDataParallel(m, bucket_cap_mb=0.01)
    o = opt_for(m, OverlapMuon, impl).attach(ddp)
    for x in XS:
        m.zero_grad(set_to_none=True); ddp(torch.tensor(x)).backward(); o.step()
    torch.save([p.detach().clone() for p in m.ps], f"{out}/r{rank}.pt"); dist.destroy_process_group()
if __name__ == "__main__":
    torch.set_num_threads(1); ok = True
    for impl in ("stock", "chunked"):
        R = ref(impl)
        for world in (2, 4):
            d = tempfile.mkdtemp(); mp.spawn(worker, args=(world, 29600 + world + (20 if impl == "chunked" else 0), d, impl), nprocs=world, join=True)
            same = all(all(torch.equal(a, b) for a, b in zip(torch.load(f"{d}/r{r}.pt"), R)) for r in range(world))
            print(f"{impl} world {world}: all ranks bit-identical to single-process Muon after 3 steps: {same}"); ok &= same
    print("MUON_OVERLAP_GLOO_GATE_PASS" if ok else "MUON_OVERLAP_GLOO_GATE_FAIL")
