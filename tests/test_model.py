import torch

from isinglass import model


def test_correlated_noise_unit_std_and_smoother():
    torch.manual_seed(0)
    white = model._correlated_noise((64, 64), 0.0, 1)
    smooth = model._correlated_noise((64, 64), 4.0, 1)
    assert abs(float(white.std()) - 1.0) < 0.05
    assert abs(float(smooth.std()) - 1.0) < 0.05
    assert float(smooth.diff(dim=1).abs().mean()) < float(white.diff(dim=1).abs().mean())


def test_thermal_deterministic_and_valid():
    a = model.thermal((32, 40), 1.5, 0.3, 0.0, 8, 7, torch.device("cpu"), correlation=2.0)
    b = model.thermal((32, 40), 1.5, 0.3, 0.0, 8, 7, torch.device("cpu"), correlation=2.0)
    assert torch.equal(a, b)
    assert set(torch.unique(a).tolist()) <= {-1.0, 1.0}


def test_thermal_temperature_gradient_and_focus():
    s = model.thermal(
        (32, 40),
        1.4,
        0.2,
        0.0,
        8,
        11,
        torch.device("cpu"),
        correlation=2.0,
        temp_gradient=0.3,
        focus=0.4,
        focus_radius=0.2,
    )
    assert s.shape == (32, 40)
    assert torch.isfinite(s).all()


def test_avalanche_returns_activity():
    s, activity = model.avalanche(
        (32, 40), 1.0, -0.2, 24, 3, torch.device("cpu"), correlation=1.5, nucleate=True
    )
    assert s.shape == (32, 40)
    assert activity.shape == (32, 40)
    assert float(activity.min()) >= 0.0


def test_ea_runs():
    s = model.ea((24, 24), 1.5, 1.0, 0.3, 0.0, 6, 5, torch.device("cpu"), correlation=1.0)
    assert s.shape == (24, 24)
    assert set(torch.unique(s).tolist()) <= {-1.0, 1.0}
