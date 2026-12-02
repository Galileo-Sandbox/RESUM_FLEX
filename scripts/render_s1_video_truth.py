"""Draw the configured analytical S1 truth and its event-averaged rate; no model fitting."""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.pseudo_generator import for_scenario  # noqa: E402

out = ROOT / "docs/media/framework-assets/s1-truth-and-rate.png"
truth = for_scenario("S1", seed=0).truth
theta = np.linspace(-1, 1, 100)
phi = np.linspace(-1, 1, 400)
field = truth.evaluate(theta=theta[:, None, None], phi=phi[None, :, None])
rate = field.mean(axis=1)  # Same uniform-grid approximation as the notebook.
fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5), layout="constrained")
im = axes[0].imshow(
    field.T, origin="lower", extent=[-1, 1, -1, 1], aspect="auto", cmap="viridis", vmin=0, vmax=0.4
)
axes[0].set(
    xlabel="Design setting θ", ylabel="Event condition φ", title="Known event probability p(θ, φ)"
)
fig.colorbar(im, ax=axes[0], label="Probability")
axes[1].plot(theta, rate, color="#147c7c", linewidth=2.5)
axes[1].set(
    xlabel="Design setting θ",
    ylabel="Mean success rate",
    title="Average over uniform φ in [−1, 1]",
    ylim=(0, 0.21),
)
axes[1].grid(alpha=0.2)
fig.savefig(out, dpi=160)
plt.close(fig)
(out.with_suffix(".provenance.json")).write_text(
    json.dumps(
        {
            "source": "data/pseudo_generator.py:for_scenario('S1', seed=0).truth",
            "source_sha256": hashlib.sha256(
                (ROOT / "data/pseudo_generator.py").read_bytes()
            ).hexdigest(),
            "parameters": {
                "theta_peak": truth.theta_peak.tolist(),
                "phi_peak": truth.phi_peak.tolist(),
                "sigma_theta": truth.sigma_theta,
                "sigma_phi": truth.sigma_phi,
                "t_max": truth.t_max,
            },
            "rate": "Mean over 400 evenly spaced phi values in [-1,1], as in minimal_example.ipynb",
            "kind": "Analytical illustration, not a new model run or measured improvement",
            "image_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        },
        indent=2,
    )
    + "\n"
)
print(out)
