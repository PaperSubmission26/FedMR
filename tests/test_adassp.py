import numpy as np
import pytest
from privacy.adassp import noise_scales, fit_adassp
from privacy.huber_dp import analytic_delta


@pytest.mark.parametrize('m', [3, 5, 10, 20])
@pytest.mark.parametrize('epsilon', [.5, 1., 2., 5., 10.])
def test_joint_calibration(m, epsilon):
    s = noise_scales(epsilon, 1e-6, m)
    whitened = np.sqrt(np.sum(m * np.array([18., 12., 9.]) / s**2))
    assert analytic_delta(epsilon, 1., whitened) <= 1e-6


def test_fit_shape_and_reproducibility():
    A = np.broadcast_to(np.diag([100., 30., 50.]), (3, 3, 3))
    b = np.ones((3, 3))
    x = fit_adassp(A, b, 2., 1e-6, 50, np.random.default_rng(1))
    y = fit_adassp(A, b, 2., 1e-6, 50, np.random.default_rng(1))
    assert x[0].shape == (50, 3, 3)
    assert x[1].shape == x[2].shape == (50, 3)
    assert np.isfinite(x[0]).all()
    assert (x[1] >= 0).all()
    for a, b in zip(x, y):
        np.testing.assert_array_equal(a, b)


def test_zero_noise_reference(monkeypatch):
    monkeypatch.setattr('privacy.adassp.noise_scales', lambda *args: np.zeros(3))
    A = np.array([[[10., 2., 1.], [2., 4., 0.], [1., 0., 6.]]])
    b = np.array([[2., 3., 1.]])
    theta, ridge, bad = fit_adassp(A, b, 2., 1e-6, 2, np.random.default_rng(1))
    expected = np.linalg.solve(A + np.eye(3), b[..., None])[..., 0]
    np.testing.assert_allclose(theta, np.broadcast_to(expected, theta.shape))
    assert not ridge.any() and not bad.any()


def test_invalid_inputs():
    with pytest.raises(ValueError):
        noise_scales(1., 1e-6, 0)
    with pytest.raises(ValueError):
        fit_adassp(np.eye(3), np.ones(3), 1., 1e-6, 1, np.random.default_rng(1))


def test_runner_preserves_existing_methods(monkeypatch):
    import pandas as pd
    from privacy.huber_dp import joint_sensitivity, calibrate_sigma
    from synthetic import run_ssp_comparison as runner
    sim = runner.sim
    monkeypatch.setattr(sim, 'N_VALUES', [729])
    monkeypatch.setattr(sim, 'M_VALUES', [3])
    monkeypatch.setattr(sim, 'FULL_REPS', 1)
    monkeypatch.setattr(sim, 'EPS', [2.])
    monkeypatch.setattr(runner, 'SCENARIOS', runner.SCENARIOS[:1])
    seed, panel, scaled, exp, out, huber = runner.prepare_dataset(729, 3, 0, .3, 'strong', 0)
    sens = joint_sensitivity(n=729, m=3, tau=sim.TAU, ridge=sim.LAMBDA,
                             cx=sim.CX, scale=1., eta=sim.OPT_ETA)
    sigma = sim.BETA_SCALE * calibrate_sigma(2., sim.DELTA, sens)
    B = huber[None, :] + np.random.default_rng(seed + 20000 + 9999999).normal(
        0., sigma, (runner.DRAWS, 3))
    met = runner.evaluate(B, out.beta, out.se, panel.beta_gx, exp.beta, .3, False)
    baseline = pd.DataFrame([dict(scenario='strong_alternative', total_n_per_role=729,
        panel_size=3, repetition=0, epsilon_total=2., DP_MR_sq_error_mean=met['MR_MSE'],
        DP_MR_bias_mean=met['MR_bias'], DP_coefficient_sq_error_mean=met['exposure_MSE'],
        invalid_DP_MR_rate=met['invalid_rate'])])
    monkeypatch.setattr(runner.pd, 'read_csv', lambda *a, **kw: baseline.copy())
    old = runner.run_comparison(False)
    new = runner.run_comparison(False, True)
    pd.testing.assert_frame_equal(old, new[new.method != 'AdaSSP_central'][old.columns].reset_index(drop=True))
    assert len(new) == 6
    assert new.loc[new.method == 'AdaSSP_central', 'n_valid_draws'].iloc[0] == runner.DRAWS
    _, summary = runner.summarize(new)
    assert len(summary) == 6
