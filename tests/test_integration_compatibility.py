"""Public compatibility and independent premerge numeric oracles (6e34efe/b185b97)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from core import build_cnp, train_cnp
from core.surrogate_cnp import (
    CnpOutput,
    cnp_loss,
    practice_truth_loss,
    resum_binary_moments,
    split_context_target,
    theory_truth_logit_loss,
    theory_truth_loss,
)
from data import for_scenario
from schemas.config import CNPConfig, EncoderConfig, TrainingConfig

FIXTURES = Path(__file__).parent / "fixtures/integration04a"


def frozen(name):
    return json.loads((FIXTURES / name).read_text())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("eps", [1e-6, 0.01])
def test_loss_contracts_against_premerge_oracles(dtype, eps):
    mu = torch.tensor(
        [[-100.0, -15.0, -2.0, 0.0, 2.0, 15.0, 100.0]], dtype=dtype, requires_grad=True
    )
    out = CnpOutput(mu, torch.zeros_like(mu))
    labels = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]], dtype=dtype)
    key = f"loss_{dtype}_{eps}"
    old = frozen("numeric-upstream.json")[key]
    stable = frozen("numeric-ann.json")[key]
    loss = theory_truth_loss(out, labels, eps=eps)
    loss.backward()
    assert loss.item() == pytest.approx(old["value"], rel=1e-7)
    np.testing.assert_allclose(mu.grad, old["gradient"], rtol=1e-6, atol=1e-9)
    assert practice_truth_loss(out, labels).item() == pytest.approx(old["practice"], rel=1e-7)
    assert cnp_loss(out, labels, eps=eps).item() == loss.item()
    mu.grad = None
    logit_loss = theory_truth_logit_loss(out, labels)
    logit_loss.backward()
    assert logit_loss.item() == pytest.approx(stable["value"], rel=1e-7)
    np.testing.assert_allclose(mu.grad, stable["gradient"], rtol=1e-6, atol=1e-9)
    assert cnp_loss(out, labels, stable_logits=True).item() == logit_loss.item()
    assert cnp_loss(out, labels, weights=torch.ones_like(labels)).item() == logit_loss.item()


@pytest.mark.parametrize("objective", ["theory-truth", "practice-truth"])
def test_seeded_training_against_original_state(objective):
    expected = frozen("training-upstream.json")[objective]
    torch.manual_seed(19)
    np.random.seed(19)
    gen = for_scenario("S1", seed=3)
    model = build_cnp(
        EncoderConfig(type="mlp", latent_dim=4, hidden_dims=[8]), gen.dim_theta, gen.dim_phi
    )
    history = train_cnp(
        model,
        gen,
        cnp_config=CNPConfig(n_context_min=3, n_context_max=5, objective=objective),
        training_config=TrainingConfig(
            n_steps=20, batch_size=3, n_events_per_trial=12, eval_every=0, seed=7
        ),
    )
    np.testing.assert_allclose(history["loss"], expected["loss"], rtol=1e-6, atol=1e-8)
    for key, value in model.state_dict().items():
        np.testing.assert_allclose(value, expected["parameters"][key], rtol=1e-6, atol=1e-8)
    ctx, tgt = split_context_target(gen.generate(n_trials=3, n_events=12, seed=9), 4, seed=11)
    np.testing.assert_allclose(
        resum_binary_moments(model(ctx, tgt))[0].detach(), expected["mean"], rtol=1e-6, atol=1e-8
    )


def test_coverage_call_forms_keep_distinct_defaults():
    from core.mfgp_pipeline import evaluate_mfgp_coverage_from_batch
    from core.surrogate_mfgp import MultiFidelityGP
    from schemas.data_models import InputMode, StandardBatch

    x = np.linspace(-1, 1, 3)[:, None]
    gp = MultiFidelityGP(2, 1).fit([x, x], [0.2 + x * 0.01, 0.3 + x * 0.01], n_restarts=0)
    batch = StandardBatch(
        mode=InputMode.DESIGN_ONLY,
        theta=x,
        labels=np.array([[1, 0, 0, 0], [0, 1, 1, 1], [1, 1, 0, 0]]),
    )
    old = evaluate_mfgp_coverage_from_batch(gp, None, batch)
    old_kw = evaluate_mfgp_coverage_from_batch(gp, cnp=None, holdout_hf_batch=batch)
    new = evaluate_mfgp_coverage_from_batch(gp, batch)
    new_kw = evaluate_mfgp_coverage_from_batch(gp, holdout_batch=batch)
    np.testing.assert_array_equal(old["y_obs"], old_kw["y_obs"])
    np.testing.assert_array_equal(
        old["y_obs"], split_context_target(batch, 2, seed=12346)[1].labels.mean(1)
    )
    np.testing.assert_array_equal(new["y_obs"], batch.labels.mean(1))
    np.testing.assert_array_equal(new_kw["y_obs"], new["y_obs"])
    assert "metrics" not in old and "metrics" in new
    for kwargs in [
        dict(cnp=object(), holdout_batch=batch),
        dict(holdout_hf_batch=batch, holdout_batch=batch),
    ]:
        with pytest.raises(ValueError, match="combine"):
            evaluate_mfgp_coverage_from_batch(gp, **kwargs)


def test_active_loop_aliases_and_positional_constructor():
    from core import ActiveLearningLoop, BoxBounds, HighFidelityObservation, MultiFidelityGP

    x = np.linspace(-1, 1, 3)[:, None]
    xs = [x.copy() for _ in range(3)]
    ys = [0.2 + k * 0.01 + x * 0.01 for k in range(3)]
    gp = MultiFidelityGP(3, 1).fit(xs, ys, n_restarts=0)
    bounds = BoxBounds(np.array([-1.0]), np.array([1.0]))
    data = dict(X_lf=xs[0], X_hf=xs[1], Y_lf_cnp=ys[0], Y_hf_cnp=ys[1], Y_hf_raw=ys[2])

    def provider(theta, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(beta_bar=0.25, y_raw=0.2)

    old = ActiveLearningLoop(
        gp, bounds, data, provider, n_mc_samples=8, n_candidates_per_axis=5, refit_n_restarts=0
    )
    new = ActiveLearningLoop(
        gp,
        bounds,
        X_list=xs,
        Y_list=ys,
        observed_levels={1: "model_mean", 2: "observed_fraction"},
        observation_provider=provider,
        n_mc_samples=8,
        n_candidates_per_axis=5,
        refit_n_restarts=0,
    )
    a, b = old.step(), new.step()
    np.testing.assert_array_equal(a.theta_next, b.theta_next)
    np.testing.assert_array_equal(old.mfgp.model.param_array, new.mfgp.model.param_array)
    assert len(old.data["X_hf"]) == 4 and len(old.data["X_lf"]) == 3
    assert a.beta_bar_obs == b.observation.model_mean == 0.25
    assert a.y_raw_obs == b.observation.observed_fraction == 0.2
    with pytest.raises(ValueError, match="Conflicting"):
        HighFidelityObservation(0.2, 0.3, model_mean=0.4)
    with pytest.raises(ValueError, match="either"):
        ActiveLearningLoop(gp, bounds, data, provider, X_list=xs)
    noisy = MultiFidelityGP(3, 1).fit(xs, ys, n_restarts=0, point_noise=[np.ones(3) * 0.01] * 3)
    with pytest.raises(ValueError, match="point_noise"):
        ActiveLearningLoop(noisy, bounds, data, provider)


def test_gp_and_ivr_against_premerge_oracle():
    from core import BoxBounds, IvrAcquisition, MultiFidelityGP

    expected = frozen("numeric-upstream.json")["gp"]
    np.random.seed(17)
    x = np.linspace(-1, 1, 9)[:, None]
    xs = [x, x[::2], x[::4]]
    ys = [0.2 + 0.05 * z**2 + 0.01 * k for k, z in enumerate(xs)]
    gp = MultiFidelityGP(3, 1).fit(xs, ys, n_restarts=0)
    q = np.linspace(-0.9, 0.9, 7)[:, None]
    mean, variance = gp.predict(q)
    actual = {
        "parameters": gp.model.param_array,
        "mean": mean,
        "variance": variance,
        "ivr": IvrAcquisition(
            gp, BoxBounds(np.array([-1.0]), np.array([1.0])), n_mc_samples=20, seed=4
        ).score(q),
    }
    for key, value in actual.items():
        np.testing.assert_allclose(value, expected[key], rtol=1e-6, atol=1e-9)


def test_explicit_none_preserves_legacy_synthetic_coverage():
    from core import MultiFidelityGP
    from core.mfgp_pipeline import evaluate_mfgp_coverage

    gen = for_scenario("S1", seed=3)
    x = np.linspace(-1, 1, 3)[:, None]
    gp = MultiFidelityGP(2, 1).fit([x, x], [0.2 + x * 0.01, 0.3 + x * 0.01], n_restarts=0)
    old = evaluate_mfgp_coverage(gp, None, gen, n_test_trials=3, n_test_events=12)
    new = evaluate_mfgp_coverage(gp, gen, n_test_trials=3, n_test_events=12)
    assert "metrics" not in old and "metrics" in new
    np.testing.assert_array_equal(old["y_obs"], new["y_obs"])


def test_practice_objective_rejects_focal_option():
    out = CnpOutput(torch.zeros(1, 2), torch.zeros(1, 2))
    with pytest.raises(ValueError, match="theory-truth"):
        cnp_loss(out, torch.zeros(1, 2), objective="practice-truth", focal_gamma=1)
