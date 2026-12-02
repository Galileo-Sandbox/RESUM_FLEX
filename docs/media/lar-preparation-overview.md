# Synthetic LAr preparation overview

**Preparation only (phase 02a).** This overview stops before training. For CPU
training, unlabeled prediction and HF validation, see the
[training tutorial](../lar-synthetic-training.md). For the full released lifecycle, watch the
[framework overview](framework-overview.md).

Original narrated slides inspired by https://siderius.scitra.org/. Local synthetic speech; captions included. Figures and counts come from the saved `baseline-02b/report.json` preparation artifact (clean commit `d1eedc0`; archived in canonical `evidence-02b`). The preparation snapshot ran at clean commit `d1eedc0`; it is historical
preparation evidence, not phase 02b final training acceptance. This is an overview,
not a screen recording. The editable source is
[`render_overview.py`](../../examples/lar_synthetic/render_overview.py); render it
with a completed preparation report and a fresh output directory.

## 00:00:00,000 — Where are we missing samples?

Before fitting a model, we need to understand where the data are thin. This small liquid argon optical example generates a synthetic volume, prepares it with a real application, and checks the resulting rows. We will follow one question: which half of the volume is sparsely sampled, and what evidence supports that answer?

## 00:00:23,908 — One command. Fresh inputs.

Start in a fresh checkout with Git and Pixi installed. Run pixi run lar demo. The first run downloads pinned source code and a CPU Python environment. You do not need optical data or configuration edits. Each run gets a new output folder, and the command prints the exact executed notebook and report paths. Later runs reuse the runtime.

## 00:00:50,996 — A voxel, a photon, an outcome

A voxel is a small region of space. Each event is one emitted photon, with a position and momentum. Its outcome is binary: detected by any channel, or not detected. Several detector records can refer to the same photon. We count unique detected photons, not detector records. Low and high fidelity here mean fewer and more photons per voxel.

## 00:01:18,672 — Keep tests outside preparation

Roles are assigned before preparation. Development data supplies the prepared views. 4 high fidelity positions intentionally share low fidelity input positions. All other voxel volumes are separate. 12 test files remain reserved. Their positions can appear in this metadata plot, but their outcomes never enter the provider. This matters because the pinned provider automatically reports outcomes during preparation.

## 00:01:49,786 — Real provider. Checked rows.

The actual application builds a shared event cache and two views: offsets from each voxel centre, and absolute positions. We independently match event IDs, recount photons and detections, and reverse normalization to check features. One sample file has 128 photons, 73 detector records, and 35 distinct detected photons. Every development file is checked.

## 00:02:21,495 — Equal volume. Unequal sampling.

The two halves have equal volume. Negative x has 24 unique sampled positions and 5376 photons. Positive x has only 6 positions and 416 photons. Count positions separately from files, because nested low and high fidelity files share positions. The positive half has both larger spatial gaps and fewer photons per position.

## 00:02:52,311 — Sparse is not inefficient

Sparse sampling tells us where we have less information. It does not prove that the detector responds less often there, and it is not a model quality score. The detection field in this example is illustrative, not calibrated physics. A later model study could check validation performance by region. This preparation example stops before any training or scoring.

## 00:03:19,024 — Ask. Run. Read the evidence.

Ask Codex or Claude Code to generate and prepare the synthetic liquid argon example, then explain which region is sparsely sampled and cite the saved counts. Both hosts share the same skill. For an existing result, ask for inspection only. The report records source revisions, settings, counts and exact output paths. Test outcomes remain reserved. Now open the notebook and follow the evidence yourself.
