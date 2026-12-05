"""BF16 checkpoint/resume and precision diagnostics for the released Muon.

Select the optimizer using G6_MUON_FACTORY=module:callable. No lab fallback.
Same-dtype state preservation is a contract; cross-dtype casting and BF16
arithmetic differences are reported separately, without treating them as bugs.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import os
from collections.abc import Mapping

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FACTORY_ENV = "G6_MUON_FACTORY"
SHAPES = ((7, 5), (5, 7), (3, 7, 5))
WARMUP, CONTINUE = 5, 5



@pytest.fixture(scope="module", autouse=True)
def fp32_reference_precision():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous

@pytest.fixture(scope="module")
def selected_factory():
    spec = os.environ.get(FACTORY_ENV)
    if not spec:
        pytest.skip(f"set {FACTORY_ENV}=module:callable; no implicit lab fallback")
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        pytest.fail(f"{FACTORY_ENV} must be module:callable, got {spec!r}")
    factory = importlib.import_module(module_name)
    for component in attribute.split("."):
        factory = getattr(factory, component)
    if not callable(factory):
        pytest.fail(f"{FACTORY_ENV}={spec!r} does not resolve to a callable")

    return factory


@pytest.fixture(scope="module", params=("eager", "graph"), ids=("eager", "graph"))
def optimizer_factory(selected_factory, request):
    def build(params):
        opt = selected_factory(params, lr=0.03, momentum=0.9, weight_decay=0.0, impl=request.param)
        assert isinstance(opt, torch.optim.Optimizer)
        return opt
    return build


@pytest.fixture(params=("cpu", "cuda"), ids=("cpu", "cuda"))
def device(request):
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        if not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA BF16 unsupported")
    return torch.device("cuda", torch.cuda.current_device()) if request.param == "cuda" else torch.device("cpu")


def _params(shape, device):
    gen = torch.Generator().manual_seed(191)
    return [
        torch.nn.Parameter((0.1 * torch.randn(shape, generator=gen)).to(device, torch.bfloat16))
        for _ in range(3)
    ]


def _train(opt, params, start, steps, idle=()):
    for step in range(start, start + steps):
        gen = torch.Generator().manual_seed(401 + step)
        for index, p in enumerate(params):
            if index in idle:
                p.grad = None
            else:
                value = torch.randn(p.shape, generator=gen).to(p.device, p.dtype)
                if p.grad is None:
                    p.grad = value
                else:
                    p.grad.copy_(value)  # Stable addresses exercise graph replay.
        opt.step()


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)


def _assert_tree(actual, expected, independent=False):
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert actual.dtype == expected.dtype, "optimizer state dtype changed on restore"
        assert actual.device == expected.device, "optimizer state device changed on restore"
        assert torch.equal(actual, expected), "optimizer state values changed"
        if expected.is_floating_point():
            assert bool(torch.isfinite(actual).all())
        if independent and actual.numel():
            assert actual.data_ptr() != expected.data_ptr(), "restored state aliases live state"
    elif isinstance(expected, Mapping):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_tree(actual[key], expected[key], independent)
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for got, want in zip(actual, expected):
            _assert_tree(got, want, independent)
    else:
        assert actual == expected


def _checkpoint(opt, params, path):
    torch.save({"params": [p.detach().clone() for p in params],
                "optimizer": opt.state_dict()}, path)
    # Also exercises a portable CPU-loaded checkpoint of CUDA-origin state.
    return torch.load(path, map_location="cpu", weights_only=True)


def _resume(checkpoint, factory, device):
    params = [torch.nn.Parameter(value.to(device).clone()) for value in checkpoint["params"]]
    opt = factory(params)
    opt.load_state_dict(checkpoint["optimizer"])
    return params, opt


def _assert_same(params, opt, restored_params, restored):
    for live, resumed in zip(params, restored_params):
        assert live.dtype == resumed.dtype == torch.bfloat16
        assert live.device == resumed.device
        assert torch.equal(live, resumed), "resumed BF16 parameters differ from uninterrupted run"
    _assert_tree(restored.state_dict(), opt.state_dict(), independent=True)


@pytest.mark.parametrize("shape", SHAPES, ids=("tall", "wide", "experts"))
def test_bf16_roundtrip_preserves_state_and_exact_continuation(
        optimizer_factory, device, shape, tmp_path):
    params = _params(shape, device)
    opt = optimizer_factory(params)
    _train(opt, params, 0, WARMUP)
    for p in params:
        assert any(t.is_floating_point() and t.numel() and bool(torch.count_nonzero(t))
                   for t in _tensors(opt.state[p])), "fixture must populate nonzero optimizer state"
    if device.type == "cuda" and opt.muon_impl == "graph":
        assert opt._gc_graph is not None, "graph arm never captured"
    checkpoint = _checkpoint(opt, params, tmp_path / "bf16.pt")
    resumed_params, resumed = _resume(checkpoint, optimizer_factory, device)
    _assert_same(params, opt, resumed_params, resumed)
    captured = opt._gc_graph
    _train(opt, params, WARMUP, CONTINUE)
    _train(resumed, resumed_params, WARMUP, CONTINUE)
    _assert_same(params, opt, resumed_params, resumed)
    if device.type == "cuda" and resumed.muon_impl == "graph":
        assert opt._gc_graph is captured, "stable inputs caused an unexpected recapture"
        assert resumed._gc_graph is not None, "resumed graph arm never captured"


@pytest.mark.parametrize("shape", SHAPES, ids=("tall", "wide", "experts"))
def test_bf16_resume_activates_previously_idle_parameter(
        optimizer_factory, device, shape, tmp_path):
    params = _params(shape, device)
    opt = optimizer_factory(params)
    _train(opt, params, 0, WARMUP, idle=(2,))
    checkpoint = _checkpoint(opt, params, tmp_path / "idle.pt")
    resumed_params, resumed = _resume(checkpoint, optimizer_factory, device)
    _assert_same(params, opt, resumed_params, resumed)
    _train(opt, params, WARMUP, CONTINUE)
    _train(resumed, resumed_params, WARMUP, CONTINUE)
    _assert_same(params, opt, resumed_params, resumed)
    assert any(t.numel() and bool(torch.count_nonzero(t))
               for t in _tensors(resumed.state[resumed_params[2]]))


@pytest.mark.parametrize("shape", SHAPES, ids=("tall", "wide", "experts"))
def test_bf16_control_omitting_optimizer_restore_changes_continuation(
        optimizer_factory, device, shape, tmp_path):
    params = _params(shape, device)
    opt = optimizer_factory(params)
    _train(opt, params, 0, WARMUP)
    checkpoint = _checkpoint(opt, params, tmp_path / "negative.pt")
    fresh_params = [torch.nn.Parameter(value.to(device).clone()) for value in checkpoint["params"]]
    fresh = optimizer_factory(fresh_params)  # Deliberately do not restore state.
    _train(opt, params, WARMUP, CONTINUE)
    _train(fresh, fresh_params, WARMUP, CONTINUE)
    assert any(not torch.equal(a, b) for a, b in zip(params, fresh_params)), (
        "negative control is insensitive to missing optimizer state")


@pytest.mark.parametrize("shape", SHAPES, ids=("tall", "wide", "experts"))
def test_zero_gradient_keeps_parameter_and_momentum_unchanged(
        optimizer_factory, device, shape):
    params = _params(shape, device)
    opt = optimizer_factory(params)
    _train(opt, params, 0, WARMUP)
    for group in opt.param_groups:
        group["weight_decay"] = 0.1
    saved_p = params[0].detach().clone()
    saved_b = opt.state[params[0]]["buf"].clone()
    # For expert stacks, only expert 0 is idle; other experts remain active.
    if len(shape) == 3:
        params[0].grad[0].zero_()
    else:
        params[0].grad.zero_()
    opt.step()
    if len(shape) == 3:
        assert torch.equal(params[0][0], saved_p[0])
        assert torch.equal(opt.state[params[0]]["buf"][0], saved_b[0])
    else:
        assert torch.equal(params[0], saved_p)
        assert torch.equal(opt.state[params[0]]["buf"], saved_b)


def _relative(actual, reference):
    a, b = actual.detach().double(), reference.detach().double()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def _ns_reference64(value, steps=5):
    # Independent FP64 evaluation of the published quintic NS recurrence.
    x = value.double()
    transpose = x.shape[-2] > x.shape[-1]
    if transpose:
        x = x.transpose(-1, -2)
    x = x / (x.flatten(1).norm(dim=1)[:, None, None] + 1e-7)
    for _ in range(steps):
        gram = x @ x.transpose(-1, -2)
        polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
        x = 3.4445 * x + polynomial @ x
    return x.transpose(-1, -2) if transpose else x


@pytest.mark.parametrize("shape", SHAPES, ids=("tall", "wide", "experts"))
def test_report_bf16_rounding_locations(selected_factory, device, shape):
    # Equal initial values and equal input gradients isolate arithmetic rounding
    # from initial parameter/input quantization. Eager/forced-fp32 NS is explicit.
    bf16 = _params(shape, device)
    initial_raw = (0.1 * torch.randn(shape, generator=torch.Generator().manual_seed(191))).to(device)
    initial_rounding = _relative(bf16[0], initial_raw)
    fp32 = [torch.nn.Parameter(p.detach().float()) for p in bf16]
    opts = [selected_factory(ps, lr=0.03, momentum=0.9, weight_decay=0.0,
                             impl="eager", ns_dtype="fp32") for ps in (bf16, fp32)]
    for step in range(WARMUP):
        gen = torch.Generator().manual_seed(401 + step)
        for low, high in zip(bf16, fp32):
            grad = torch.randn(shape, generator=gen).to(device, torch.bfloat16)
            low.grad, high.grad = grad, grad.float()
        for opt in opts:
            opt.step()
    buffers = [opt.state[ps[0]]["buf"] for opt, ps in zip(opts, (bf16, fp32))]
    gen = torch.Generator().manual_seed(937)
    raw = torch.randn((3, shape[-2], shape[-1]), generator=gen).to(device)
    rounded = raw.bfloat16().float()
    module = importlib.import_module(type(opts[0]).__module__)
    # The diagnostic helper belongs to the pinned production tree. The
    # optimizer constructor itself is always selected by G6_MUON_FACTORY.
    auto = module.zeropower_batched(rounded, ns_dtype="auto")
    exact32 = module.zeropower_batched(rounded, ns_dtype="fp32")
    reference = _ns_reference64(rounded)
    assert auto.dtype == torch.bfloat16
    assert exact32.dtype == torch.float32
    assert all(bool(torch.isfinite(t).all()) for t in (*buffers, auto, exact32))
    assert _relative(exact32, reference) < 1e-4
    row = {
        "case": "rounding_locations", "device": device.type, "shape": list(shape),
        "factory": os.environ[FACTORY_ENV],
        "bf16_parameter_dtype": str(bf16[0].dtype),
        "bf16_momentum_dtype": str(buffers[0].dtype),
        "fp32_momentum_dtype": str(buffers[1].dtype),
        "ns_auto_dtype": str(auto.dtype), "ns_fp32_dtype": str(exact32.dtype),
        "input_rounding_rel": _relative(rounded, raw),
        "momentum_bf16_vs_fp32_rel": _relative(buffers[0], buffers[1]),
        "parameters_bf16_vs_fp32_rel": _relative(bf16[0], fp32[0]),
        "ns_auto_vs_fp64_rel": _relative(auto, reference),
        "ns_fp32_vs_fp64_rel": _relative(exact32, reference),
        "initial_parameter_rounding_rel": initial_rounding,
        "nesterov_bf16_vs_fp32_rel": _relative(
            bf16[0].grad.lerp(buffers[0], 0.9), fp32[0].grad.lerp(buffers[1], 0.9)),
        "fp32_update_to_bf16_rel": _relative(exact32.bfloat16(), exact32),
    }
    print("BF16_AUDIT " + json.dumps(row, sort_keys=True))


def test_report_fp32_checkpoint_loaded_into_bf16_parameters(
        selected_factory, device, tmp_path):
    # Intentional cross-dtype resume, not a same-dtype round-trip requirement.
    params = [torch.nn.Parameter(p.detach().float()) for p in _params((7, 5), device)]
    opt = selected_factory(params, lr=0.03, momentum=0.9, weight_decay=0.0, impl="eager")
    _train(opt, params, 0, WARMUP)
    checkpoint = _checkpoint(opt, params, tmp_path / "fp32.pt")
    restored = [torch.nn.Parameter(p.to(device, torch.bfloat16)) for p in checkpoint["params"]]
    resumed = selected_factory(restored, lr=0.03, momentum=0.9, weight_decay=0.0, impl="eager")
    resumed.load_state_dict(checkpoint["optimizer"])
    want, got = opt.state[params[0]]["buf"], resumed.state[restored[0]]["buf"]
    assert want.dtype == torch.float32 and got.device == want.device
    assert bool(torch.isfinite(got).all())
    # Accept either lossless preservation or the ordinary parameter-dtype cast;
    # report the observed behavior rather than naming an unagreed contract bug.
    assert torch.equal(got.float(), want.to(got.dtype).float())
    row = {
        "case": "fp32_checkpoint_into_bf16", "device": device.type,
        "factory": os.environ[FACTORY_ENV], "saved_dtype": str(want.dtype),
        "restored_dtype": str(got.dtype),
        "changed_elements": int((got.float() != want).sum()),
        "total_elements": want.numel(), "momentum_rel": _relative(got, want),
    }
    print("BF16_AUDIT " + json.dumps(row, sort_keys=True))
