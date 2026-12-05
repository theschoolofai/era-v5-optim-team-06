# ERA V5 production optimizer (for Team 6)

This repository holds the production optimizer of the V5 run: the Muon optimizer, its sharded and overlapped forms, and the parameter groups. Team 6 uses it to write the bf16 test against the production optimizer, not the lab one.

## Files

- `v5/optim/optim.py`: Muon (Newton-Schulz update, graph mode), AdamW helpers, guarded momentum and decay.
- `v5/optim/muon_shard.py`: `ShardedMuon`. Each rank owns a share of the matrices.
- `v5/optim/muon_overlap.py`: `OverlapMuon`. It overlaps the update with the collectives.
- `v5/optim/muon_zero.py`: the ZeRO form.
- `v5/optim/groups.py`: which parameter goes in which group. Every parameter is in exactly one group.
- `v5/optim/ns_fast.py`: the fast Newton-Schulz step.
- `v5/dist/coll.py`: the collectives the optimizer calls. It is here so that the tests run.

## Tests (CPU only, gloo, no GPU)

Run each from the root of this repository:

```
V5_REPO=$PWD python tests/gates/test_muon_shard_gloo.py
V5_REPO=$PWD python tests/gates/test_muon_overlap_gloo.py
V5_REPO=$PWD python tests/gates/test_muon_overlap_h3.py
```

Each prints a line that ends in `..._PASS`. They show that the sharded and overlapped forms give parameters bit-identical to the plain Muon after 3 steps, on 2, 3 and 4 ranks.

## What we ask Team 6

Write the bf16 test against `v5/optim`. Take the import path from one environment variable. Report where bf16 changes a result.

Dependencies: Python 3.12 and torch (CPU is enough for the tests above).
