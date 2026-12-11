"""Tests for the v0.5.0 training-loop upgrades (helpers only; the full loop is
covered by test_train_smoke)."""

import pytest
import torch

from fable_lm.model import FableLM, ModelConfig
from fable_lm.train import evaluate, get_lr, pick_device


def test_get_lr_min_ratio_floor():
    peak = 1.0
    # default floor is 10% of peak
    assert abs(get_lr(999, 100, 1000, peak) - 0.1 * peak) < 1e-4
    # the floor is configurable
    assert abs(get_lr(999, 100, 1000, peak, min_ratio=0.5) - 0.5 * peak) < 1e-4
    # mid-decay stays between floor and peak
    mid = get_lr(549, 100, 1000, peak, min_ratio=0.5)
    assert 0.5 * peak < mid < peak


def test_get_lr_warmup_unchanged():
    peak = 3e-4
    assert get_lr(0, 100, 1000, peak) == pytest.approx(peak / 100)
    assert get_lr(99, 100, 1000, peak) == pytest.approx(peak)


def test_pick_device_explicit_and_auto():
    assert pick_device("cpu") == torch.device("cpu")
    auto = pick_device("auto")
    assert isinstance(auto, torch.device)
    assert auto.type in ("cpu", "cuda", "mps")


@pytest.mark.parametrize(
    "schedule,end_check",
    [
        ("cosine", lambda lr: lr < 0.11),      # decays to ~10% at the end
        ("linear", lambda lr: lr < 0.11),
        ("constant", lambda lr: lr == pytest.approx(1.0)),
        ("wsd", lambda lr: lr < 0.11),
    ],
)
def test_get_lr_schedules(schedule, end_check):
    peak = 1.0
    mid = get_lr(500, 100, 1000, peak, schedule=schedule)
    if schedule in ("constant", "wsd"):
        # wsd's stable fraction is 0.4, so 50% is already past the stable phase
        assert get_lr(450, 100, 1000, peak, schedule=schedule) == pytest.approx(peak)
    else:
        assert 0.1 * peak < mid < peak
    assert end_check(get_lr(999, 100, 1000, peak, schedule=schedule))


def test_get_lr_wsd_stable_frac():
    peak = 1.0
    # stable_frac 0.8: still at peak at 70% of the run, lower at 95%
    assert get_lr(730, 100, 1000, peak, schedule="wsd", wsd_stable_frac=0.8) == pytest.approx(peak)
    assert get_lr(950, 100, 1000, peak, schedule="wsd", wsd_stable_frac=0.8) < peak


def test_get_lr_rejects_unknown_schedule():
    with pytest.raises(ValueError):
        get_lr(10, 100, 1000, 1e-3, schedule="poly")


def test_evaluate_accepts_packed_batches():
    """Packed (x, y, segments) batches go through the same token-weighted mean."""
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=64, context_len=8, n_layers=1,
                      d_model=16, n_heads=2, d_ff=16)
    model = FableLM(cfg).eval()
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))
    segments = torch.zeros(2, 8, dtype=torch.long)
    with torch.no_grad():
        _, loss = model(x, y, segments=segments)
    got = evaluate(model, [(x, y, segments)], torch.device("cpu"))
    assert abs(got - loss.item()) < 1e-6



def test_evaluate_weights_batches_by_supervised_tokens():
    """Two batches of different supervised-token counts must not be averaged as
    equals (the old batch-mean behaviour)."""
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=64, context_len=8, n_layers=1,
                      d_model=16, n_heads=2, d_ff=16)
    model = FableLM(cfg).eval()
    x1 = torch.randint(0, 64, (2, 8))
    y1 = torch.randint(0, 64, (2, 8))
    y1[0, -1] = -100  # 15 supervised tokens
    x2 = torch.randint(0, 64, (1, 8))
    y2 = torch.randint(0, 64, (1, 8))
    y2[0, :4] = -100  # 4 supervised tokens
    batches = [(x1, y1), (x2, y2)]

    with torch.no_grad():
        l1 = model(x1, y1)[1].item()
        l2 = model(x2, y2)[1].item()
    expected = (l1 * 15 + l2 * 4) / 19
    got = evaluate(model, batches, torch.device("cpu"))
    assert abs(got - expected) < 1e-6
    # and not the plain batch mean
    assert abs(got - (l1 + l2) / 2) > 1e-6
