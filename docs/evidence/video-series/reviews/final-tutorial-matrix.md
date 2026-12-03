# Final series: tutorials, examples, code and media

Final check base: video worktree `7632ac0b6aa88345c7dcb5d11cf75900f99352db`.
All four canonical final MP4s passed the independent checks recorded in `final-all4-check.json`.
This matrix closes the earlier draft review using final caption HTML, media receipts and decoded-frame samples.

| Tutorial / example | User operation and actual implementation | Final video mapping | Status |
|---|---|---|---|
| General minimal tutorial: `docs/general-minimal-example.md` | `pixi run demo`; `pixi.toml` delegates to `scripts/run_minimal_example.py`; fresh output, copied config, executed notebook and study-result JSON | E1 full S1 pipeline; E4 recorded run command | Source/tutorial and final E1/E4 captions/receipts verified |
| General notebook: `notebooks/minimal_example.ipynb`, `notebooks/config_minimal.yaml` | CNP context/target source cells; 500 steps; GP 80 x 64 and 8 x 128 events with half splits; three IVR selections; saved integrated predictive variance | E1 science scenes; E3 actual saved baseline | Notebook source, final E1/E3 captions and sampled final science frames agree |
| General comparison tutorial: `docs/general-study-comparison.md` | Saved baseline -> sampling-seed proposal -> explicit fresh execution -> comparison; `scripts/s1_studies.py` checks grid/config/packages/source and returns difference with winner null | E3 0.0105 -> 0.0138; E4 actual user/agent interaction | E3/E4 final MP4/HTML captions/receipts PASS |
| Synthetic LAr preparation: `docs/lar-synthetic-preparation.md`, preparation notebook | `pixi run lar-demo`; generated fixtures, binary any-channel labels and development-only preparation; no training implicit in preparation | E4 capability map and getting-started scene | Documented capability, not a claim that E2's real pilot runs this fixture; final E4 captions/receipt PASS |
| Synthetic LAr training: `docs/lar-synthetic-training.md`, training notebook | `pixi run lar-train`; default two-voxel arithmetic demo; MLP [16,16], 30 steps, 128 BLL draws; absolute-position view, LF checkpoint selection | E4 supported synthetic integration | Source/tutorial distinction verified; not conflated with real pilot [32,32], 1000 steps, 32 HF voxels |
| Complete synthetic tutorial: `docs/lar-complete-example.md`, `examples/lar_synthetic/research.toml` | `pixi run lar-research --framework-source integrated`; 16 + 8 validation voxels, 512 photons each, 1024 draws; bounded MLP/field proposals, compare, freeze/finalize/export | E4 shared skill support and input/output scope | Current parser and model-switch options verified read-only; final E4 captions/receipt PASS |
| Real pilot tutorial: `docs/lar-real-pilot.md`, `examples/lar_real/` | `pixi run lar-real-pilot`; requires NERSC access; reconstruct split, fixed 64/16/8/32 roles, centre + offsets + momenta, LF-only training, donor scoring, count check/replay | E2 full real-pilot episode | Final E2 automatic acceptance PASS. Counts, donor assumptions, binomial approximation and negative result agree |
| Real target explanation: `docs/lar-target-audit.md` | Unique hit-event membership -> one binary label per primary photon -> sum per voxel; optical-hit multiplicity remains a separate quantity | E2 count illustration and count-scoring scenes | Final caption text and decoded count frame checked; illustrative 2,0,1 records -> 1,0,1 labels is clearly marked |
| Agent capability guide and contracts: `docs/study-capabilities.md`, `docs/contracts/study-capabilities.*` | 13 shared skills; S1 seed-only follow-up, bounded synthetic MLP/field, fixed real pilot/read; descriptive contract metadata, command-owned validation | E4 map, proposal input/output, recorded run/compare | Binding checker PASS; final E4 media/captions PASS |

Read-only command checks repeated for final delivery preparation:
`examples/lar_synthetic/bootstrap.py --help`, `examples/lar_synthetic/trials.py --help`,
`scripts/s1_studies.py --help`. Their options match the current tutorials. No tutorial was
rerun and no new scientific scoring or final-test evaluation was performed.

## Publication alignment closed

- Root README and docs index now point to the four-episode entry.
- General minimal and complete synthetic tutorials now link to `media/series/README.md`.
- `docs/release-verification.md` now calls the four-episode series current and the combined movie historical.
- Final series README lists the four checked filenames/durations and explains the frozen approved request plan versus completed cache/render receipts.

## Exact operator download list

These four exact names passed final receipt/hash checks:

```
episode-1.mp4
episode-2.mp4
episode-3.mp4
episode-4.mp4
```

The operator already uses SSH alias `lilab`. Final delivery should give a local-terminal loop
over the explicit integers 1 2 3 4, with the exact verified remote scratch directory. Do not
use `episode-*.mp4`: it also matches historical PREVIEW exports. Do not include `.part.mp4`.

All rows were closed against final receipts/caption HTML/media samples, not only old proofs.
Continuous listening and subjective delivery judgement are not claimed by this audit;
caption timing uses measured pauses with heuristic sentence placement, not word-level ASR alignment.
