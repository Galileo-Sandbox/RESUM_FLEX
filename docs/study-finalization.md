# Freeze a choice, then open the final test

Complete the [LAr research example](lar-study-comparison.md) first. Use validation
to decide which completed run to deliver. Selection and final evaluation are
separate operations:

```bash
pixi run lar-select outputs/lar-training/trial --reason 'Deliver this validation-reviewed candidate; no claim of detector qualification.'
pixi run lar-finalize outputs/lar-training/trial
```

The first command writes `selection.json` beside the shared preparation, with
the run, best checkpoint, model hashes, development rationale and test protocol.
It does **not** read test files or manifests. A different candidate cannot replace
that selection. Further proposals or training on the same preparation are closed.
Saved validation inspection and comparison remain available.

The second command explicitly authorizes final test access. It records a started
attempt **before** preparing test inputs. Only the frozen candidate is evaluated;
there is no new training or checkpoint selection. The real application prepares
a separate view with the original training normalization, scores the selected
HF test cohort with other-voxel donor photons, and builds its benchmark report.
Raw unique-photon counts and saved probability draws independently check the scores.

## Which test voxels are measured?

The synthetic fixture reserves six HF `rate_test` voxels: three negative-x voxels
with 512 photons and three positive-x voxels with 128 photons. The unchanged
validation cohort rule selects the largest equal-count group, breaking ties
toward the larger photon count. Thus final evaluation scores **three 512-photon
negative-x voxels** and explicitly excludes the three 128-photon positive-x voxels.
The final score provides **no sparse-region test evidence**. `evt_test` stays
reserved and unused. Original roles and photon counts are not relabeled or regenerated.

The pinned donor API requires equal photon counts. It has no separate
`sample_heldout` ensemble entry point: the actual `core.surrogates score` path uses
`donors: scored`, seed 0, excludes self-donors, transfers emission positions through
the application provider and uses the selected checkpoint's saved last-layer
draw settings. The test cohort is smaller than the 24-voxel research validation
cohort. Do not rank a validation score against a test score as a paired comparison.

Count NLL is the equally weighted mean over scored voxels of the negative log
**binomial count probability mass averaged over saved probability draws**.
Trained-weight plug-in NLL and benchmark NLL at the sampled predictive fraction
mean remain separate quantities. The report retains draw concentration and
half-draw sensitivity checks; flags do not remove voxels. More draws alone do
not repair model bias. Donor Monte Carlo error, non-final weight uncertainty,
training variability and misspecification are not in the conditional intervals.

## Failure, duplicates and concurrency

Finalization permits **at most one attempt per preparation directory**. If it is
interrupted or fails, `attempt.json` remains noncomplete, logs are retained, and
the public command refuses to rescore. This is deliberately more conservative
than promising an exactly-once successful result after an arbitrary crash.
`--resume` recovers development stages only; it cannot retry a final test.

With the recorded source files unchanged, repeating a successfully completed
finalization validates and returns the same report without another scoring call.
Source drift fails closed even for a completed retry; saved-evidence export
remains available without executing the changed source. A second concurrent operation fails while
the first owns the local lock. A new output path cannot bypass the study record:
finalization always lives at `PREPARATION/finalization/`.

Test results must never feed back into this study's model search. If they motivate
new research, document a new study and its changed question, with new independent
confirmation data. Generating the same seeded fixture again does not make its
already inspected test outcomes independent.

## Open or export the result

The final command prints `report.html`. Open it directly in a browser: the figure
is embedded and the report includes configs, source revisions, imported paths,
model identity, selected/excluded IDs, donor assignments and verified scores.
`attempt.json → status: complete` is the completion authority; a surviving plot
or HTML file alone is not evidence of successful finalization.

| Artifact | Meaning |
|---|---|
| `map.csv`, `map.npz` | Selected model's existing own-photon predictions at eight unlabeled positions; coordinates in metres |
| `map-and-test.png` | Sampled map projected into x-y plus final test observations and conditional intervals |
| `test-predictions.csv` | Scored IDs, donors, counts, predicted fractions and nominal 95.45% (two-sigma) intervals |
| `final-report.json` | Configs, provenance, raw-count verification and draw diagnostics |
| `report.html`, `report.md` | Readable reproducibility report |
| `score/`, `benchmark/` | Actual pinned framework/application outputs |

The sampled map is **not** a continuous detector map or real-data qualification.
The model remains an LF support model, not a fair comparator for rate models
trained on LF2 plus HF data.

Copy the verified delivery into a new directory without any model execution:

```bash
pixi run study-export lar outputs/lar-training/trial --output-dir outputs/lar-delivery
```

S1 has a separate saved-evidence export and no LAr held-out HF protocol:

```bash
pixi run study-export s1 outputs/s1/trial --output-dir outputs/s1-delivery
```

Both exports preserve source runs. Destinations must be new; an export reads
saved artifacts and writes a new report, without training or measurements.

Artifact IDs retain the original absolute source paths for provenance. The
HTML embeds its plot and opens after copying; replaying scientific commands
requires the recorded inputs/runtime at those paths or an explicitly documented
new run. This export is evidence, not a relocatable execution environment.

The bounded LAr candidates are MLP/BLL and Fourier-theta field/BLL. Before reserved
preparation, selection validation checks the report, native experiment and checkpoint
model identities and the fitted BLL artifact; the worker loads that native checkpoint
before reading labels. Unsupported families fail before unblinding. Historical runs
need their recorded source/runtime for execution, with no identity migration.
