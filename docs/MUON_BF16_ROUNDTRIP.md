# Production Muon BF16 checkpoint and precision checks

Production base: `5784b1f0a3b7693324daf8df0c3928de7fe494c4`. No optimizer implementation is changed.
Select the optimizer using the single variable `G6_MUON_FACTORY=module:callable`. The production selection is `v5.optim.optim:Muon`. There is no lab fallback. Unset selection explicitly skips these opt-in tests; an invalid configured selection fails.

## Reproduce

From this repository root, with PyTorch and pytest installed:

```powershell
$env:G6_MUON_FACTORY = 'v5.optim.optim:Muon'
```

```bash
export G6_MUON_FACTORY=v5.optim.optim:Muon
```

```bash
python -B -m pytest tests/gates/test_muon_bf16_roundtrip.py -k cpu -q -rs -p no:cacheprovider
python -B -m pytest tests/gates/test_muon_bf16_roundtrip.py -k cuda -q -rs -p no:cacheprovider
python -B -m pytest tests/gates/test_muon_bf16_roundtrip.py -q -rs -p no:cacheprovider
python -B -m pytest tests/gates/test_muon_bf16_roundtrip.py -k report -q -s -p no:cacheprovider
```

The selected factory accepts params, lr, momentum, weight_decay and the documented production options impl and ns_dtype. The tests import the selected optimizer through this variable; the NS diagnostic helper is resolved from the constructed optimizer's module. The private implementation is not copied.

## Coverage

There are 28 cases per device, 56 combined:

- 24 state/behavior cases per device: four scenarios × eager/graph × tall/wide/3D expert shapes.
- Three per-device precision reports and one intentional FP32-checkpoint-to-BF16 conversion report.

The four scenarios are exact state/parameter continuation, activation of a previously unused parameter, a negative control omitting optimizer restoration, and idle zero-gradient preservation with nonzero decay. For 3D stacks, the idle check covers one expert while the other expert gradients remain nonzero.

Parameters and gradients are BF16. Five warm steps precede torch.save/torch.load, with CPU-loaded checkpoint data restored onto the selected device, followed by five continuation steps. State values, dtypes, devices and independent storage must match exactly. Same-dtype BF16 checkpoint loading must not change parameter or momentum values.

Gradient addresses remain stable. CUDA graph cases assert capture before saving, capture after resuming, and reuse of the uninterrupted graph object. CPU graph-configured cases exercise the documented eager fallback. FP32 matmul TF32 is disabled during these tests and restored afterward.

## Recorded results

These runs used Python 3.12.12, PyTorch 2.6.0+cu118, four CPU Torch threads, and the production factory above. The fresh runs used the committed test at b8973c0047c57f670e172ec422efba9634b46c42; report.json records its SHA256. Subsequent changes update only evidence and documentation.

| Run | Result |
| --- | --- |
| cpu | 28 passed, 28 deselected in 5.01s |
| cuda | 28 passed, 28 deselected in 11.05s |
| combined | 56 passed in 11.69s |

All selected cases passed with no skips or xfails. These are focused single-process tests, not the existing multi-rank gloo gates.

## Where BF16 changes results

Relative error is max(abs(actual-reference)) / max(abs(reference)), computed in FP64. The following are ranges across the three tiny fixtures, not production-width quality or timing claims.

| Measurement | CPU | CUDA |
| --- | ---: | ---: |
| Initial parameter FP32-to-BF16 rounding | 1.891e-03 to 2.189e-03 | 1.891e-03 to 2.189e-03 |
| Gradient FP32-to-BF16 rounding | 2.299e-03 to 2.299e-03 | 2.299e-03 to 2.299e-03 |
| Momentum: BF16 vs FP32 accumulation | 2.700e-03 to 4.386e-03 | 2.700e-03 to 4.386e-03 |
| Nesterov input: BF16 vs FP32 path | 3.244e-03 to 4.241e-03 | 3.244e-03 to 4.241e-03 |
| Parameters after five steps: BF16 vs FP32 path | 4.557e-03 to 5.323e-03 | 4.557e-03 to 5.324e-03 |
| NS auto/BF16 vs independent FP64 recurrence | 3.854e-02 to 8.608e-02 | 3.854e-02 to 8.608e-02 |
| NS forced FP32 vs independent FP64 recurrence | 7.777e-07 to 9.655e-07 | 1.077e-06 to 1.247e-06 |
| Forced-FP32 NS output cast to BF16 | 1.968e-03 to 2.286e-03 | 1.969e-03 to 2.286e-03 |

The NS reference evaluates the same five-step polynomial in FP64 on the same BF16-rounded input, including transpose, normalization and epsilon; it is not an exact SVD reference. The forced-FP32 NS path is gated below 1e-4 relative error. BF16 NS errors are measured, not judged against that FP32 threshold.

Momentum/parameter comparisons start with equal BF16-representable parameter values and identical BF16-rounded gradient values. Both use eager execution and forced-FP32 NS; therefore NS precision selection is held fixed. The parameter difference still includes the coupled effects of momentum and update/storage rounding, not solely the final cast.

The pinned production Muon creates momentum with zeros_like(grad): BF16 parameters/gradients therefore produce BF16 momentum. This is observed implementation behavior, not a universal FP32-state promise. Auto NS returns BF16 on the tested paths; forced FP32 returns FP32 and its update is cast to parameter dtype.

### Intentional cross-dtype checkpoint conversion

| Device | Saved momentum | Restored momentum | Changed elements | Relative error |
| --- | --- | --- | ---: | ---: |
| cpu | torch.float32 | torch.bfloat16 | 35/35 | 3.255e-03 |
| cuda | torch.float32 | torch.bfloat16 | 35/35 | 3.255e-03 |

This deliberately loads a naturally FP32 checkpoint into BF16 parameters. It reports parameter-dtype casting separately from same-dtype restoration; it does not label the conversion as a production bug without an agreed FP32-state contract.

## Negative control and evidence

A temporary faulty loader clearing initialized tensor state after loading made all 12 positive CPU restore/continuation cases fail. No mutant optimizer code is included.

Machine-readable measurements are in results/muon_bf16/report.json. Raw logs are included directly in the pull request body under Captured output and are not committed as text files. Logs contain no personal checkout paths or hardware/machine identities. The report records the source revision, factory, environment, test hash and log hashes. Correctness-run durations are not optimizer speed measurements.

## Limits

Single-process Muon, stock NS only. ShardedMuon, OverlapMuon, ZeroMuon, distributed resume, chunked NS and AdamW are not certified by this test. No production defaults or arithmetic are changed. No CPU-versus-CUDA bitwise equality is claimed. Precision measurements use fixed small fixtures and seeds.

## Basis

Code contracts in v5/optim/optim.py: Muon, guarded_momentum_, zeropower_batched and _GraphCompute.load_state_dict. This extends the lab BF16 scaffold from f0276a64432f6e582fbe01863aaa190d7c1f9982. No additional paper/session citation is claimed.

## Source hash convention

`report.json.test_source_sha256` hashes the committed LF Git blob. `tested_worktree_sha256` preserves the original CRLF checkout hash used for validation. Normalizing CRLF to LF gives byte-for-byte equality with the committed file; test logic is unchanged.
