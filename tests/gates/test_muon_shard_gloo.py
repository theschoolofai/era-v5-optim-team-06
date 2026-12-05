"""Gate X37 item 5: ShardedMuon on 2 and 3 gloo ranks (CPU) gives parameters bit-identical to the unsharded optim.Muon after 3 steps, on every rank.
Params: mixed 2-D shapes (tall, wide, square, repeats, a KAS-like [512, 8]), a second group with lr x10 (indexer-like), a 3-D expert stack (kept local), stock and chunked NS.
The same gradients on every rank (as after the DDP all-reduce). Also checks the owner plan is balanced (max load / mean load)."""
import os, sys, tempfile, torch, torch.distributed as dist, torch.multiprocessing as mp
sys.path.insert(0, (os.environ.get("V5_REPO") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(globals().get("__file__") or os.path.join(os.getcwd(), "tests", "gates", "_"))), "..", ".."))))
SH = [(96, 32), (32, 96), (32, 32), (32, 32), (32, 32), (128, 32), (32, 128), (32, 128), (512, 8), (64, 64)]   # plus a 3-D expert stack [4, 32, 48], sharded by whole experts
def make():
    torch.manual_seed(0); ps = [torch.nn.Parameter(torch.randn(*s) * 0.02) for s in SH]; ex = torch.nn.Parameter(torch.randn(4, 32, 48) * 0.02)
    return ps, ex
def run(cls, impl):
    ps, ex = make(); groups = [{"params": ps[:8] + [ex], "lr": 0.02}, {"params": ps[8:], "lr": 0.2}]
    o = cls(groups, lr=0.02, ns_impl=impl); g = torch.Generator().manual_seed(1)
    for _ in range(3):
        for p in ps + [ex]: p.grad = torch.randn(p.shape, generator=g) * 1e-3
        o.step()
    return [p.detach().clone() for p in ps + [ex]]
def worker(rank, world, port, out, impl):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world); torch.set_num_threads(1)
    from v5.optim.muon_shard import ShardedMuon
    torch.save(run(ShardedMuon, impl), f"{out}/r{rank}.pt"); dist.destroy_process_group()
if __name__ == "__main__":
    torch.set_num_threads(1)
    from v5.optim.optim import Muon
    from v5.optim.muon_shard import assign_owners, ns_cost
    ok = True
    for impl in ("stock", "chunked"):
        ref = run(Muon, impl)
        for world in (2, 3):
            d = tempfile.mkdtemp(); mp.spawn(worker, args=(world, 29500 + world + (10 if impl == "chunked" else 0), d, impl), nprocs=world, join=True)
            same = all(all(torch.equal(a, b) for a, b in zip(torch.load(f"{d}/r{r}.pt"), ref)) for r in range(world))
            own = assign_owners(SH, world); load = [sum(ns_cost(SH[i]) for i in range(len(SH)) if own[i] == r) for r in range(world)]
            print(f"{impl} world {world}: all ranks bit-identical to unsharded Muon after 3 steps: {same}; owner load max/mean {max(load) / (sum(load) / world):.3f}"); ok &= same
    print("MUON_SHARD_GLOO_GATE_PASS" if ok else "MUON_SHARD_GLOO_GATE_FAIL")
