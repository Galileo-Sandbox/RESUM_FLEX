# RESUM_FLEX framework overview — storyboard

Authored by Claude Opus 5.5 (claude-opus-5-5). Generated from `SCENES` in `scripts/render_framework_overview.py`; edit there.
Duration 277.0s, 1920x1080 @ 24 fps.

| Scene | Time (s) | Visuals | Commands shown/documented | Evidence |
| --- | --- | --- | --- | --- |
| 01-title Overview | 0.0–20.6 | Arrow, Node, Text |  | CLAUDE.md (pipeline)<br>docs/media/framework-assets/PROVENANCE.md |
| 02-architecture Architecture | 20.6–45.0 | Arrow, Node, Text |  | docs/study-plugins.md<br>CLAUDE.md (module layout, decoupling rules) |
| 03-operations Independent operations | 45.0–65.7 | Arrow, Node, Text |  | .agents/skills/*/SKILL.md<br>docs/lar-complete-example.md |
| 04-general-demo General minimal example | 65.7–97.4 | Command, Picture, Stat, Text; `docs/images/s1-reconstruction.png`; `docs/images/s1-initial-gp.png`; `docs/images/s1-ivr.png` | `pixi run demo` | outputs/s1/delivery-baseline/study-result.json: grid_mae, initial_posterior, first_acquisition, ivr_trace<br>docs/general-minimal-example.md |
| 05-general-trial General explicit trial | 97.4–115.9 | Bars, Command, Node, Text | `pixi run demo --proposal outputs/proposals/s1-seed1.json --output-dir outputs/s1/trial` | outputs/s1/delivery-baseline/study-result.json: grid_mae<br>outputs/s1/delivery-trial/study-result.json: grid_mae, proposal<br>outputs/proposals/s1-delivery.json: config_diff |
| 06-lar-preparation LAr application · preparation | 115.9–132.3 | Bullets, Command, Picture; `docs/images/lar-roles.png` | `pixi run lar-demo` | docs/lar-synthetic-preparation.md<br>docs/images/lar-roles.png |
| 07-lar-baseline LAr application · baseline | 132.3–154.4 | Command, Picture, Stat, Text; `outputs/lar-training/delivery-baseline/diagnostics.png` | `pixi run lar-research --output-dir outputs/lar-training/baseline` | outputs/lar-training/delivery-baseline/training-report.json<br>outputs/proposals/delivery.json: rationale<br>outputs/lar-delivery/final-report.json: selection.reason<br>docs/lar-complete-example.md |
| 08-lar-trial LAr application · diagnose, propose, trial, compare | 154.4–185.0 | Arrow, Command, Node, Picture, Table, Text; `outputs/lar-training/delivery-trial/diagnostics.png` | `pixi run lar-train --proposal outputs/proposals/lar-steps300.json --output-dir outputs/lar-training/trial`<br>`python3 examples/lar_synthetic/studies.py compare outputs/lar-training/baseline outputs/lar-training/trial` | outputs/proposals/delivery.json: config_diff, rationale<br>outputs/lar-delivery/final-report.json: selection.reason<br>outputs/lar-training/delivery-trial/training-report.json<br>docs/lar-study-comparison.md |
| 09-recovery LAr application · recovery | 185.0–206.1 | Command, Node | `pixi run lar-train --resume outputs/lar-training/trial` | docs/study-recovery.md<br>.agents/skills/recover-study-run/SKILL.md |
| 10-select-finalize LAr application · select and test once | 206.1–236.7 | Command, Node, Picture, Table, Text; `outputs/lar-delivery/map-and-test.png` | `pixi run lar-select RUN --reason 'DEVELOPMENT RATIONALE'`<br>`pixi run lar-finalize RUN` | outputs/lar-delivery/final-report.json: selection.best_step, test_protocol, verification.mae<br>outputs/lar-delivery/test-predictions.csv<br>docs/study-finalization.md |
| 11-export-caveats LAr application · export and limits | 236.7–263.4 | Arrow, Command, Node | `pixi run study-export lar outputs/lar-training/trial --output-dir outputs/lar-delivery` | outputs/lar-delivery/final-report.json: scope, uncertainty, selection.post_test<br>outputs/lar-delivery/map.csv<br>outputs/lar-delivery/report.html |
| 12-close Recap | 263.4–277.0 | Bullets, Node, Text |  | docs/general-minimal-example.md<br>docs/lar-complete-example.md |
