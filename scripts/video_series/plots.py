"""Saved scientific plots, re-set for 1080p video without changing their data.

* S1 maps: analytic truth (data/pseudo_generator.py S1) and the saved 60x60 grid_residual from
  docs/evidence/phase04a/s1-result.json (CNP estimate = truth + residual; asserted against the
  recorded grid error).
* GP figures: the actual matplotlib outputs of the saved demo notebook
  (outputs/video-demo/baseline/minimal_example.executed.ipynb, cells 19 and 25). Their axes
  interiors are cropped unchanged; the small matplotlib legend is covered with plot background
  (it lies over empty plot area) and replaced by a large legend outside the axes; ticks are
  re-set in vector type at positions calibrated from the original spines and tick marks.
"""

from __future__ import annotations

import base64
import io
import json
from functools import cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
S1_RESULT = REPO / "docs/evidence/phase04a/s1-result.json"
NOTEBOOK_REL = "outputs/video-demo/baseline/minimal_example.executed.ipynb"


def notebook_path():
    """The saved demo notebook, found via storage.demo_roots() (machine config video_demo_checkout)."""  # noqa: E501
    from storage import demo_roots

    for root in demo_roots():
        if (Path(root) / NOTEBOOK_REL).is_file():
            return Path(root) / NOTEBOOK_REL
    raise SystemExit(
        f"saved demo notebook not found ({NOTEBOOK_REL}); set video_demo_checkout in storage.local.toml"  # noqa: E501
    )


def png_uri(img):
    from PIL import Image

    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def colormap(values, vmin, vmax, name="viridis"):
    import matplotlib

    cm = matplotlib.colormaps[name]
    return (cm(np.clip((values - vmin) / (vmax - vmin), 0, 1))[..., :3] * 255).astype(np.uint8)


@cache
def s1():
    d = json.loads(S1_RESULT.read_text())
    th, ph = np.array(d["grid_axes"]["theta"]), np.array(d["grid_axes"]["phi"])
    res = np.array(d["grid_residual"])  # [theta, phi] estimate - truth
    T, P = np.meshgrid(th, ph, indexing="ij")
    truth = s1_truth(T, P)
    assert abs(np.abs(res).mean() - d["grid_mae"]) < 1e-15
    return {
        "theta": th,
        "phi": ph,
        "truth": truth,
        "estimate": truth + res,
        "residual": res,
        "grid_mae": d["grid_mae"],
        "ivr_trace": d["ivr_trace"],
    }


def s1_truth(t, p):
    return 0.4 * np.exp(-((t - 0.2) ** 2) / (2 * 0.4**2)) * np.exp(-((p + 0.2) ** 2) / (2 * 0.4**2))


def s1_rate(t):
    return float(np.mean(s1_truth(t, np.linspace(-1, 1, 400))))


def map_image(field, vmin, vmax, cmap):
    """[theta, phi] array -> RGB image with theta along x and phi upward."""
    return colormap(field[:, ::-1].T, vmin, vmax, cmap)


@cache
def notebook_figure(cell):
    from PIL import Image

    nb = json.loads(notebook_path().read_text())
    for o in nb["cells"][cell]["outputs"]:
        if "image/png" in o.get("data", {}):
            return Image.open(io.BytesIO(base64.b64decode(o["data"]["image/png"]))).convert("RGB")
    raise SystemExit(f"no figure in notebook cell {cell}")


# Calibration measured on the saved figures (pixels): spines, tick marks, legend frames.
GP_PANELS = {
    "initial": {
        "cell": 19,
        "box": (71, 32, 680, 336),
        "legend": (77, 38, 242, 131),
        "x": {-1: 98, -0.5: 236, 0: 375, 0.5: 514, 1: 652},
        "y": {0.0: 289, 0.1: 193, 0.2: 96},
    },
    "after": {
        "cell": 25,
        "box": (71, 32, 595, 357),
        "legend": (77, 38, 251, 151),
        "x": {-1: 94, -0.5: 213, 0: 333, 0.5: 452, 1: 571},
        "y": {0.0: 309, 0.1: 200, 0.2: 91},
    },
}


def gp_panel(name):
    """Cropped axes interior (legend covered by plot background) + calibration in crop pixels."""
    cfg = GP_PANELS[name]
    img = notebook_figure(cfg["cell"]).copy()
    l0, t0, l1, t1 = cfg["legend"]
    a = np.asarray(img).copy()
    below = a[t1 + 4, l0 - 1 : l1 + 2]  # vertical gridlines continue below the legend
    right = a[t0 - 1 : t1 + 2, l1 + 4]  # horizontal gridlines continue to its right
    a[t0 - 1 : t1 + 2, l0 - 1 : l1 + 2] = np.minimum(below[None, :, :], right[:, None, :])
    from PIL import Image

    img = Image.fromarray(a)
    x0, y0, x1, y1 = cfg["box"]
    crop = img.crop((x0, y0, x1, y1))
    return {
        "image": crop,
        "size": crop.size,
        "x": {v: p - x0 for v, p in cfg["x"].items()},
        "y": {v: p - y0 for v, p in cfg["y"].items()},
    }


def red_markers(name):
    """Centroids (crop pixels) of the red pick stars in the 'after' panel, left to right."""
    p = gp_panel(name)
    a = np.asarray(p["image"]).astype(int)
    red = (a[..., 0] > 200) & (a[..., 1] < 60) & (a[..., 2] < 60)
    from scipy import ndimage

    lab, n = ndimage.label(red)
    cents = [ndimage.center_of_mass(red, lab, i + 1) for i in range(n)]
    sizes = [int((lab == i + 1).sum()) for i in range(n)]
    pts = [(c[1], c[0]) for c, s in zip(cents, sizes, strict=False) if s > 60]
    return sorted(pts)


DEMO_REL = "outputs/video-demo"


@cache
def demo_result(which):
    """Saved study-result.json of the recorded demonstration ('baseline' or 'trial'):
    grid_residual [theta, phi] (estimate - truth) and grid_mae, asserted consistent."""
    from storage import demo_roots

    for root in demo_roots():
        p = Path(root) / DEMO_REL / which / "study-result.json"
        if p.is_file():
            d = json.loads(p.read_text())
            res = np.array(d["grid_residual"])
            assert abs(np.abs(res).mean() - d["grid_mae"]) < 1e-15
            import hashlib

            return {
                "residual": res,
                "grid_mae": d["grid_mae"],
                "rng": d["rng"],
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    raise SystemExit(
        f"demo result {which} not found; set video_demo_checkout in storage.local.toml"
    )
