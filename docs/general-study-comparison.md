# Compare general S1 runs and repeat a training seed

The same independent diagnosis, comparison, proposal and execution skills work
without the optical application. Follow [the S1 setup](general-minimal-example.md)
and run these commands from the checkout root:

```bash
pixi run demo --output-dir outputs/s1/baseline
python3 scripts/s1_studies.py diagnose outputs/s1/baseline
```

The actual notebook trains CNP, fits the multi-fidelity GP, plots residuals
against known synthetic probability, and acquires three simulation design points
with IVR. `study-result.json` saves the grid MAE/residuals, initial posterior,
IVR trace, recorded config, seeds, package versions and source fingerprints.
`minimal_example.executed.ipynb` retains the real plots and computations.
Historical notebooks without the JSON record can still be inspected directly;
the new helper reports missing evidence rather than rerunning them.

Ask: “Diagnose this S1 run from saved evidence.” Then: “Propose a CNP training
sampling-seed repeat using the analytical grid residuals; save it but do not
run it.” A concrete proposal command is:

```bash
python3 scripts/s1_studies.py propose outputs/s1/baseline --seed 1 \
  --rationale 'Check sensitivity of the saved analytical-grid reconstruction error to CNP training sampling; one repeat cannot establish robustness.' \
  --output outputs/proposals/s1-seed1.json
```

Only after an explicit execution request:

```bash
pixi run demo --proposal outputs/proposals/s1-seed1.json --output-dir outputs/s1/trial
python3 scripts/s1_studies.py compare outputs/s1/baseline outputs/s1/trial
```

The child records the proposal and its hash. Its effective config is saved in
`config.yaml`. CNP initialization remains seed 0; the override changes CNP
training sampling (and the training RNG), while grid context, GP data and IVR
seeds remain fixed. This is different from acquiring a new simulation design
point. A direct explicitly requested repeat can also use `--training-seed 1`;
use a proposal when you need rationale and lineage.

Diagnosis and comparison use only standard-library JSON and hash checks. They
make no writes or installations. Incompatible grid/config/source/runtime evidence
is rejected. The comparison reports a numerical grid-MAE difference with no
winner: the analytical grid is exploratory synthetic evidence, not a detector
test or an independent confirmation set. Final-test coverage is not used to
choose these follow-ups. No LAr package or count-likelihood definition is needed.


Export the completed trial into a new readable report:

```bash
pixi run study-export s1 outputs/s1/trial --output-dir outputs/s1-delivery
```

Open `report.html` in that directory. It contains the real notebook figures and
recorded provenance. Export never repeats fitting. S1 has no partial notebook
resume or LAr-style HF finalization; [the general tutorial](general-minimal-example.md)
explains these boundaries and shows actual plots.
