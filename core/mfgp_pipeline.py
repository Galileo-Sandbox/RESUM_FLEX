"""Glue between event models and the multi-fidelity GP, for any number of levels.

This module is the only place where torch and GPy meet, and only at the numpy boundary:
event models turn batches into per-design-point arrays, which :func:`fit_mfgp` fits as GP
levels ordered from the lowest to the highest fidelity.

Each level is one (X, Y) pair built from a batch:

* ``model_mean``: mean predicted p over each design point's target events (an
  :class:`EventSurrogate` or the historical two-output :class:`ConditionalNeuralProcess`).
* ``observed_fraction``: hit fraction m/N over the same target events.

With ``n_context`` each design point's events are split into context and targets with ``seed``;
levels built from the same batch, ``n_context`` and ``seed`` share their targets.

EVENT_ONLY data have no ``θ`` and can't drive a GP; the entry points reject them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.surrogate_cnp import ConditionalNeuralProcess, split_context_target
from core.surrogate_mfgp import MultiFidelityGP
from core.surrogates.base import EventSurrogate
from core.training import cnp_trial_predictive
from data.pseudo_generator import PseudoDataGenerator
from schemas.config import MFGPConfig
from schemas.data_models import InputMode, StandardBatch

SOURCES = ("model_mean", "observed_fraction")


def model_mean(
    model: EventSurrogate | ConditionalNeuralProcess,
    batch: StandardBatch,
    *,
    n_context: int | None = None,
    seed: int = 0,
    n_mc_samples: int = 50,
) -> np.ndarray:
    """Mean predicted p per design point [B] over the target events.

    Context models need ``n_context``; context-free models use every event unless
    ``n_context`` is given (then the same targets as an observed fraction).
    ``n_mc_samples`` applies only to the two-output CNP.
    """
    legacy = isinstance(model, ConditionalNeuralProcess)
    uses_context = legacy or model.uses_context
    if n_context is None:
        if uses_context:
            raise ValueError("Context models need n_context for their context/target split")
        return model.predict(batch).mean
    context, target = split_context_target(batch, n_context, seed=seed)
    if legacy:
        return cnp_trial_predictive(model, context, target, n_mc_samples=n_mc_samples)["y_cnp"]
    return model.predict(target, context=context if uses_context else None).mean


def observed_fraction(
    batch: StandardBatch, *, n_context: int | None = None, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Hit fraction [B] and event count [B] per design point, over the target events if split."""
    if n_context is not None:
        batch = split_context_target(batch, n_context, seed=seed)[1]
    hits = np.where(batch.event_mask, batch.labels, 0).sum(axis=1).astype(float)
    events = batch.events_per_design_point.astype(float)
    return hits / events, events


@dataclass(frozen=True)
class BatchLevel:
    """One GP level built from a batch; see the module docstring."""

    source: str
    batch: StandardBatch
    n_context: int | None = None
    seed: int = 0

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {self.source!r}")
        _reject_event_only(self.batch, f"{self.source} batch")


def levels_from_batches(
    model: EventSurrogate | ConditionalNeuralProcess | None,
    levels: list[BatchLevel],
    *,
    n_mc_samples: int = 50,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """X_list [n_k, D_θ] and Y_list [n_k, 1], lowest fidelity first; pass to fit_mfgp."""
    X_list, Y_list = [], []
    for level in levels:
        if level.source == "model_mean":
            if model is None:
                raise ValueError("model_mean levels need an event model")
            y = model_mean(
                model,
                level.batch,
                n_context=level.n_context,
                seed=level.seed,
                n_mc_samples=n_mc_samples,
            )
        else:
            y = observed_fraction(level.batch, n_context=level.n_context, seed=level.seed)[0]
        X_list.append(level.batch.theta)
        Y_list.append(np.asarray(y, dtype=float).reshape(-1, 1))
    return X_list, Y_list


def fit_targets(
    values: np.ndarray,
    events: np.ndarray,
    *,
    source: str,
    output_transform: str,
    pseudocount: float = 0.5,
    floor: float = 1e-12,
) -> np.ndarray:
    """GP target [n] of one level in original units, from values [n] and events [n].

    Identity mode: unchanged. Log mode: observed fractions become (m + a)/(N + 2a)
    with a = pseudocount; model means must be finite and nonnegative and are floored.
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    values = np.asarray(values, dtype=float)
    if output_transform != "log":
        return values
    if source == "observed_fraction":
        events = np.asarray(events, dtype=float)
        return (values * events + pseudocount) / (events + 2 * pseudocount)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Log-space MFGP requires nonnegative finite model means")
    return np.maximum(values, floor)


def binomial_log_moments(
    probability: np.ndarray, events: np.ndarray, pseudocount: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact mean and variance [n] of log((m + a)/(N + 2a)) for m ~ Binomial(N, p).

    probability, events: [n], 0 < p < 1, N >= 1. Sums the pmf over the central range
    holding all but < 1e-12 of the mass.
    """
    from scipy.stats import binom

    p = np.asarray(probability, dtype=float)
    n = np.asarray(events, dtype=float)
    if p.shape != n.shape or p.ndim != 1:
        raise ValueError("probability and events must be matching vectors")
    if not ((p > 0) & (p < 1)).all() or not (n >= 1).all() or not pseudocount > 0:
        raise ValueError("Need 0 < p < 1, N >= 1 and a positive pseudocount")
    mean, variance = np.empty_like(p), np.empty_like(p)
    for i, (pi, ni) in enumerate(zip(p, n, strict=True)):
        low = int(max(0, binom.ppf(1e-13, ni, pi) - 1))
        high = int(min(ni, binom.ppf(1 - 1e-13, ni, pi) + 1))
        m = np.arange(low, high + 1)
        weight = binom.pmf(m, ni, pi)
        weight /= weight.sum()
        log_y = np.log((m + pseudocount) / (ni + 2 * pseudocount))
        mean[i] = weight @ log_y
        variance[i] = weight @ (log_y - mean[i]) ** 2
    return mean, variance


def log_target_offset(
    probability: np.ndarray, events: np.ndarray, pseudocount: float
) -> np.ndarray:
    """E[log((m + a)/(N + 2a))] − log p [n]: pseudocount shift plus Jensen shift."""
    mean, _ = binomial_log_moments(probability, events, pseudocount)
    return mean - np.log(np.asarray(probability, dtype=float))


REFIT_TOLERANCE = 0.01
"""Largest change at convergence: offsets and log-mode noise in log units; identity-mode
noise as the relative change of its standard deviation."""


def resolve_max_refits(max_refits, output_transform, observation_noise="learned"):
    """Largest number of refits: None -> 8 when anything is refitted, else 0.

    Refits correct the log target (log mode) and update binomial point noise
    (observation_noise: binomial); identity mode with learned noise has nothing to refit.
    """
    needed = output_transform == "log" or observation_noise == "binomial"
    if max_refits is None:
        return 8 if needed else 0
    if max_refits < 0:
        raise ValueError("max_refits must be nonnegative")
    if max_refits and not needed:
        raise ValueError("max_refits needs output_transform: log or observation_noise: binomial")
    if observation_noise == "binomial" and not max_refits:
        raise ValueError("observation_noise: binomial needs max_refits > 0")
    return max_refits


@dataclass
class CorrectedFit:
    """Result of :func:`fit_mfgp_corrected`; per-level arrays [n_k] or None.

    ``outside[k]``: points of level k whose rate in the last refit was outside (0, 1); they
    got no offset and no binomial noise (learned level noise only), never a clipped rate.
    """

    gp: MultiFidelityGP
    offsets: list[np.ndarray | None]
    point_noise: list[np.ndarray | None]
    outside: list[int | None]
    refits: int
    converged: bool
    max_change: float

    def summary(self) -> dict:
        return dict(
            refits=self.refits,
            converged=self.converged,
            max_change=self.max_change,
            bias_correction=any(v is not None for v in self.offsets),
            point_noise=any(v is not None for v in self.point_noise),
            rates_outside_unit_interval=self.outside,
        )


def _inside(rate):
    """Mask [n] of rates strictly inside (0, 1); the others are counted, never clipped."""
    return (rate > 0) & (rate < 1)


def count_noise(
    rate: np.ndarray, events: np.ndarray, *, output_transform: str, pseudocount: float = 0.5
) -> tuple[np.ndarray, int]:
    """Binomial count noise [n] of an observed fraction in fitted units, at the rate [n].

    Log mode: Var[log((m + a)/(N + 2a))] (exact); identity: p(1 − p)/N. A rate outside
    (0, 1) is not clipped: that point gets 0 (learned noise only). Returns the noise and
    the number of such points.
    """
    rate = np.asarray(rate, dtype=float)
    events = np.asarray(events, dtype=float)
    inside = _inside(rate)
    noise = np.zeros_like(rate)
    if output_transform == "log":
        noise[inside] = binomial_log_moments(rate[inside], events[inside], pseudocount)[1]
    else:
        noise[inside] = rate[inside] * (1 - rate[inside]) / events[inside]
    return noise, int((~inside).sum())


def fit_mfgp_corrected(
    X_list: list[np.ndarray],
    Y_list: list[np.ndarray],
    *,
    events: list[np.ndarray | None],
    output_transform: str,
    max_refits: int,
    pseudocount: float = 0.5,
    point_noise: bool = False,
    n_restarts: int = 5,
    **fit_kwargs,
) -> CorrectedFit:
    """MFGP fit with refits that use the rate the previous fit predicts at each point.

    Y_list[k]: [n_k, 1] targets in original units (fit_targets); events[k]: [n_k] event
    counts of an observed-fraction level, None for other levels. The first fit
    (``n_restarts``) has the learned constant noise of each level only. Each refit starts
    from the previous hyperparameters (one optimizer run) and, per observed-fraction level,
    at the rate p the previous fit predicts there:

    * log mode: divides the target by exp(offset), offset = E[log y] − log p
      (log_target_offset), so the targets average to log p (bias correction);
    * ``point_noise``: adds the count noise (count_noise) as a fixed variance per point on
      top of the learned level noise. Identity mode refits only for this.

    A point whose rate is outside (0, 1) gets neither (offset 0, learned noise only) and is
    counted in ``outside``; rates are never clipped. Refits stop when nothing changes by
    more than REFIT_TOLERANCE (a point changing sides counts as a change), or after
    ``max_refits``.
    """
    log = output_transform == "log"
    if len(events) != len(Y_list):
        raise ValueError("events needs one entry (or None) per level")
    if max_refits < 0:
        raise ValueError("max_refits must be nonnegative")
    if point_noise and not max_refits:
        raise ValueError("point_noise needs at least one refit")
    if not log and not point_noise:
        raise ValueError("identity mode refits only for point_noise")
    n = len(Y_list)
    gp = fit_mfgp(
        X_list, Y_list, output_transform=output_transform, n_restarts=n_restarts, **fit_kwargs
    )
    offsets: list[np.ndarray | None] = [None] * n
    noises: list[np.ndarray | None] = [None] * n
    outside: list[int | None] = [None] * n
    masks: list[np.ndarray | None] = [None] * n
    refits, change = 0, float("inf")
    while refits < max_refits and change > REFIT_TOLERANCE:
        targets, change = list(Y_list), 0.0
        for k, counts in enumerate(events):
            if counts is None:
                continue
            counts = np.asarray(counts, dtype=float)
            rate, _ = gp.predict(X_list[k], fidelity=k)
            inside = _inside(rate)
            outside[k] = int((~inside).sum())
            if masks[k] is not None and (masks[k] != inside).any():
                change = float("inf")  # a point changed sides
            masks[k] = inside
            noise = np.zeros_like(rate)
            if log:
                offset = np.zeros_like(rate)
                mean_log, noise[inside] = binomial_log_moments(
                    rate[inside], counts[inside], pseudocount
                )
                offset[inside] = mean_log - np.log(rate[inside])
                previous = np.zeros_like(offset) if offsets[k] is None else offsets[k]
                change = max(change, float(np.abs(offset - previous).max()))
                offsets[k] = offset
                targets[k] = Y_list[k] * np.exp(-offset)[:, None]
                if point_noise:
                    previous = np.zeros_like(noise) if noises[k] is None else noises[k]
                    change = max(change, float(np.abs(noise - previous).max()))
            else:
                noise[inside] = rate[inside] * (1 - rate[inside]) / counts[inside]
                if noises[k] is None:
                    change = float("inf")
                else:
                    both = inside & (noises[k] > 0)
                    ratio = np.sqrt(noise[both] / noises[k][both])
                    change = max(change, float(np.abs(ratio - 1).max(initial=0.0)))
            if point_noise:
                noises[k] = noise
        gp = fit_mfgp(
            X_list,
            targets,
            output_transform=output_transform,
            n_restarts=1,
            initial_parameters=gp.model.param_array.copy(),
            point_noise=noises if point_noise else None,
            **fit_kwargs,
        )
        refits += 1
    return CorrectedFit(
        gp,
        offsets,
        noises,
        outside,
        refits,
        converged=change <= REFIT_TOLERANCE,
        max_change=change,
    )


def fit_mfgp(
    X_list: list[np.ndarray],
    Y_list: list[np.ndarray],
    *,
    kernel: str = "rbf",
    n_restarts: int = 5,
    verbose: bool = False,
    output_transform: str = "identity",
    initial_parameters: np.ndarray | None = None,
    point_noise: list[np.ndarray | None] | None = None,
) -> MultiFidelityGP:
    """Fit a linear multi-fidelity GP with one level per (X, Y) pair, lowest fidelity first.

    X_list[k]: [n_k, D_theta]; Y_list[k]: [n_k, 1]. Log mode requires strictly positive
    targets, already smoothed or floored by the caller. point_noise[k] [n_k]: fixed
    observation variance per point in fitted units (MultiFidelityGP.fit).
    """
    if len(X_list) != len(Y_list) or len(X_list) < 2:
        raise ValueError("Need matching X/Y lists with at least two levels")
    return MultiFidelityGP(
        n_fidelities=len(X_list),
        dim_theta=X_list[0].shape[1],
        kernel=kernel,
        output_transform=output_transform,
    ).fit(
        X_list,
        Y_list,
        n_restarts=n_restarts,
        verbose=verbose,
        initial_parameters=initial_parameters,
        point_noise=point_noise,
    )


def evaluate_mfgp_coverage_from_batch(
    mfgp: MultiFidelityGP,
    cnp=None,
    holdout_hf_batch: StandardBatch | None = None,
    *,
    holdout_batch: StandardBatch | None = None,
    n_context: int | None = None,
    seed: int = 12345,
    level: int | None = None,
) -> dict:
    """Coverage for either historical CNP/batch or general batch call forms.

    ``(gp, cnp, holdout_hf_batch)`` retains the historical half-context default.
    ``(gp, holdout_batch)`` or ``holdout_batch=`` uses all events by default.
    Explicit ``n_context`` selects the same split in either form. Mixed forms fail.
    """
    legacy = not isinstance(cnp, StandardBatch) and holdout_batch is None
    if isinstance(cnp, StandardBatch):
        if holdout_hf_batch is not None or holdout_batch is not None:
            raise ValueError("Do not combine coverage batch argument forms")
        batch = cnp
    elif holdout_batch is not None:
        if cnp is not None or holdout_hf_batch is not None:
            raise ValueError("Do not combine cnp/holdout_hf_batch with holdout_batch")
        batch = holdout_batch
    else:
        batch = holdout_hf_batch
    if not isinstance(batch, StandardBatch):
        raise TypeError("Provide holdout_hf_batch (legacy) or holdout_batch")
    _reject_event_only(batch, "holdout_hf_batch / holdout_batch")
    if legacy:
        batch.require_rectangular("legacy coverage")
        n_context = batch.n_events // 2 if n_context is None else n_context
    y_obs = observed_fraction(batch, n_context=n_context, seed=seed + 1)[0]
    level = mfgp.n_fidelities - 1 if level is None else level
    theta = batch.theta
    mu, var = mfgp.predict(theta, fidelity=level)
    sigma = np.sqrt(var)
    result = {"theta": theta, "y_obs": y_obs, "mu": mu, "sigma": sigma}
    if legacy:
        # Preserve original floating-point boundary arithmetic and return keys.
        result.update(
            {f"{k}sigma": float((np.abs(y_obs - mu) <= k * sigma).mean()) for k in (1, 2, 3)}
        )
    else:
        from core.gp_metrics import mfgp_metrics

        intervals = {k: mfgp.predict_interval(theta, fidelity=level, n_sigma=k) for k in (1, 2, 3)}
        result.update(
            {
                f"{k}sigma": float(((y_obs >= lo) & (y_obs <= hi)).mean())
                for k, (lo, hi) in intervals.items()
            }
        )
        result["metrics"] = mfgp_metrics(mfgp, theta, y_obs, fidelity=level, seed=seed)
    return result


# ---------------------------------------------------------------------------
# Synthetic-data wrappers (known truth from a PseudoDataGenerator).
# ---------------------------------------------------------------------------


def synthetic_levels(
    model: EventSurrogate | ConditionalNeuralProcess | None,
    generator: PseudoDataGenerator,
    levels: list[tuple[str, str]],
    *,
    n_trials: dict[str, int],
    n_events: dict[str, int],
    n_mc_samples: int = 50,
    seed: int = 0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """GP levels from fresh synthetic batches, one batch per fidelity.

    levels: (source, fidelity) pairs, lowest fidelity first, e.g. the paper's recipe
    ``[("model_mean", "lf"), ("model_mean", "hf"), ("observed_fraction", "hf")]``.
    Fidelity k (lf before hf) is drawn with seed ``seed + 100 k`` and split in half
    with seed ``seed + 100 k + 1``, so levels of one fidelity share their targets.
    """
    if generator.mode is InputMode.EVENT_ONLY:
        raise ValueError("MFGP needs θ as input; generator mode=EVENT_ONLY has no θ.")
    fidelities = sorted({fidelity for _, fidelity in levels}, key=["lf", "hf"].index)
    batches = {
        fidelity: generator.generate(
            n_trials=n_trials[fidelity], n_events=n_events[fidelity], seed=seed + 100 * k
        )
        for k, fidelity in enumerate(fidelities)
    }
    split_seed = {fidelity: seed + 100 * k + 1 for k, fidelity in enumerate(fidelities)}
    return levels_from_batches(
        model,
        [
            BatchLevel(source, batches[fidelity], n_events[fidelity] // 2, split_seed[fidelity])
            for source, fidelity in levels
        ],
        n_mc_samples=n_mc_samples,
    )


_UNSET_CNP = object()


def evaluate_mfgp_coverage(
    mfgp: MultiFidelityGP,
    cnp=_UNSET_CNP,
    generator: PseudoDataGenerator | None = None,
    *,
    level: int | None = None,
    n_test_trials: int = 100,
    n_test_events: int = 128,
    seed: int = 12345,
) -> dict:
    """Synthetic coverage, accepting both (gp, cnp, generator) and (gp, generator)."""
    legacy = cnp is not _UNSET_CNP and not isinstance(cnp, PseudoDataGenerator)
    if isinstance(cnp, PseudoDataGenerator):
        if generator is not None:
            raise ValueError("Do not supply generator twice")
        generator = cnp
    if generator is None:
        raise TypeError("A generator is required")
    test = generator.generate(n_trials=n_test_trials, n_events=n_test_events, seed=seed)
    if legacy:
        return evaluate_mfgp_coverage_from_batch(
            mfgp, cnp, test, level=level, n_context=n_test_events // 2, seed=seed
        )
    return evaluate_mfgp_coverage_from_batch(
        mfgp, test, level=level, n_context=n_test_events // 2, seed=seed
    )


def _reject_event_only(batch: StandardBatch, label: str) -> None:
    if batch.mode is InputMode.EVENT_ONLY:
        raise ValueError(
            f"{label} must contain θ (mode FULL or DESIGN_ONLY); got mode={batch.mode.value}"
        )


def prepare_mfgp_datasets_from_batches(
    cnp: ConditionalNeuralProcess,
    lf_batch: StandardBatch,
    hf_batch: StandardBatch,
    *,
    n_lf_context: int | None = None,
    n_hf_context: int | None = None,
    n_mc_samples: int = 50,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Build LF / MF / HF datasets from a trained CNP and two pre-built batches.

    Use this entry point when you have your own simulation data already
    bundled into :class:`StandardBatch` objects.

    Parameters
    ----------
    cnp
        A trained Conditional Neural Process.
    lf_batch
        Low-fidelity batch — many trials with fewer events per trial.
        Mode must be ``FULL`` or ``DESIGN_ONLY`` (must contain ``θ``).
    hf_batch
        High-fidelity batch — fewer trials with more events per trial.
        Same modality requirement as ``lf_batch``. Both ``β̄`` and
        ``y_raw`` are aggregated over the *target* half of this batch.
    n_lf_context, n_hf_context
        Number of events used as the CNP's context window per trial.
        ``None`` (default) → half of the batch's event count.
    n_mc_samples
        MC samples for the CNP predictive distribution per trial.
    seed
        Reproducibility seed for the context/target split RNG.

    Returns
    -------
    dict
        Five numpy arrays keyed as below; pass directly to
        :func:`fit_mfgp_three_fidelity`.

        ===========  ============================  ===============================
        key          shape                         meaning
        ===========  ============================  ===============================
        X_lf         ``(n_lf_trials, D_θ)``        per-trial θ for the LF dataset
        Y_lf_cnp     ``(n_lf_trials, 1)``          β̄(θ) per LF trial
        X_hf         ``(n_hf_trials, D_θ)``        per-trial θ for the HF dataset
        Y_hf_cnp     ``(n_hf_trials, 1)``          β̄(θ) per HF trial
        Y_hf_raw     ``(n_hf_trials, 1)``          ``m/N`` per HF trial
        ===========  ============================  ===============================

    Notes
    -----
    Per the meta-learning paradigm, ``β̄`` for a trial is computed by
    splitting the trial's events into a context half and a target half
    (50/50 by default), running the CNP, and averaging predicted ``β``
    over the target events. ``y_raw`` averages the binary ``X`` over
    the same target events so the two metrics aggregate identically.
    """
    _reject_event_only(lf_batch, "lf_batch")
    _reject_event_only(hf_batch, "hf_batch")

    n_lf_ctx = n_lf_context if n_lf_context is not None else lf_batch.n_events // 2
    n_hf_ctx = n_hf_context if n_hf_context is not None else hf_batch.n_events // 2

    lf_ctx, lf_tgt = split_context_target(lf_batch, n_context=n_lf_ctx, seed=seed + 1)
    pred_lf = cnp_trial_predictive(cnp, lf_ctx, lf_tgt, n_mc_samples=n_mc_samples)

    hf_ctx, hf_tgt = split_context_target(hf_batch, n_context=n_hf_ctx, seed=seed + 101)
    pred_hf = cnp_trial_predictive(cnp, hf_ctx, hf_tgt, n_mc_samples=n_mc_samples)
    y_hf_raw = hf_tgt.labels.mean(axis=1).astype(float)

    assert lf_batch.theta is not None and hf_batch.theta is not None
    return {
        "X_lf": lf_batch.theta,
        "Y_lf_cnp": pred_lf["y_cnp"].reshape(-1, 1),
        "X_hf": hf_batch.theta,
        "Y_hf_cnp": pred_hf["y_cnp"].reshape(-1, 1),
        "Y_hf_raw": y_hf_raw.reshape(-1, 1),
    }


def fit_mfgp_three_fidelity(
    data: dict[str, np.ndarray],
    *,
    config: MFGPConfig | None = None,
    kernel: str | None = None,
    n_restarts: int = 5,
    verbose: bool = False,
) -> MultiFidelityGP:
    """Fit a 3-fidelity MFGP on ``(LF β̄, HF β̄, HF y_raw)``.

    Takes the dict produced by
    :func:`prepare_mfgp_datasets_from_batches` (or the synthetic-data
    wrapper :func:`prepare_mfgp_datasets`).
    """
    if config is not None and kernel is not None:
        raise ValueError("pass either config or kernel, not both")
    selected_kernel = config.kernel if config is not None else (kernel or "rbf")
    dim_theta = data["X_hf"].shape[1]
    X_list = [data["X_lf"], data["X_hf"], data["X_hf"]]
    Y_list = [data["Y_lf_cnp"], data["Y_hf_cnp"], data["Y_hf_raw"]]
    return MultiFidelityGP(
        n_fidelities=3,
        dim_theta=dim_theta,
        kernel=selected_kernel,
    ).fit(X_list, Y_list, n_restarts=n_restarts, verbose=verbose)


def prepare_mfgp_datasets(
    cnp: ConditionalNeuralProcess,
    generator: PseudoDataGenerator,
    *,
    n_lf_trials: int = 100,
    n_lf_events: int = 64,
    n_hf_trials: int = 8,
    n_hf_events: int = 128,
    n_mc_samples: int = 50,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Synthetic-data convenience wrapper around
    :func:`prepare_mfgp_datasets_from_batches`.

    Draws fresh LF and HF batches from ``generator`` at the given
    sizes and delegates. Use this in validation / benchmarking scripts
    where the truth is known; for real data, build batches yourself
    and call :func:`prepare_mfgp_datasets_from_batches` directly.
    """
    if generator.mode is InputMode.EVENT_ONLY:
        raise ValueError("MFGP needs θ as input; generator mode=EVENT_ONLY has no θ.")

    lf_batch = generator.generate(
        n_trials=n_lf_trials,
        n_events=n_lf_events,
        seed=seed,
    )
    hf_batch = generator.generate(
        n_trials=n_hf_trials,
        n_events=n_hf_events,
        seed=seed + 100,
    )
    return prepare_mfgp_datasets_from_batches(
        cnp,
        lf_batch,
        hf_batch,
        n_lf_context=n_lf_events // 2,
        n_hf_context=n_hf_events // 2,
        n_mc_samples=n_mc_samples,
        seed=seed,
    )
