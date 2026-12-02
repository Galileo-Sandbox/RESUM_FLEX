# Executed command provenance

Working directory `/tmp/resum-flex-04a` unless noted. Full suite source was the
resolved merge, then committed as f1f93cb with unchanged executable bytes. Tests
were corrected after the full runs; each affected test was rerun. Logs are quiet
pytest output, so the corresponding selectors are preserved here explicitly.

| Log | Interpreter and pytest selector | Environment |
|---|---|---|
| full-numpy2.log | `.venv-numpy2/bin/python -m pytest tests -q` | BLAS/OMP/MKL=1, timeout600 |
| full-numpy1.log | `.venv-numpy1/bin/python -m pytest tests -q` | BLAS/OMP/MKL=2, timeout600 |
| numpy2-notebook-enabled.log | `.venv-numpy2/bin/python -m pytest tests/test_minimal_example_journey.py -q` | local socket permission, threads1 |
| mixup-roundoff-fixed.log | `.venv-numpy2/bin/python -m pytest tests/test_surrogates.py -k mixup_shared_training_and_checkpoint -q` | threads1 |
| numpy1-mixup-fixed.log | same selector, `.venv-numpy1/bin/python` | threads2 |
| numpy1-covariance-fixed.log | `.venv-numpy1/bin/python -m pytest tests/test_last_layer.py -k transformer_features_are_joined_over_inference_chunks -q` | threads2 |
| numpy2-covariance-fixed.log | same selector, `.venv-numpy2/bin/python` | threads1 |
| ann-mixup-roundoff.log | absolute NumPy2 interpreter, same mixup selector | cwd `/tmp/resum-04a-evidence/reference-ann`, immutable git archive b185b97 |
| ann-numpy1-covariance.log | absolute NumPy1 interpreter, same covariance selector | same original Ann archive, threads2 |
| review-core-regressions.log | `.venv-numpy2/bin/python -m pytest tests/test_integration_compatibility.py -q` | threads1 |
| lar-installed-adapters.log | `outputs/lar-runtime/environment-integrated/bin/python -m pytest examples/lar_synthetic/tests -q` | threads1, no PYTHONPATH substitution |

The three added cases in the 11-case oracle file are
`test_gp_and_ivr_against_premerge_oracle`,
`test_explicit_none_preserves_legacy_synthetic_coverage`, and
`test_practice_objective_rejects_focal_option`.

Actual lifecycle: `/usr/bin/python3 examples/lar_synthetic/bootstrap.py --stage
training --profile research --framework-source integrated --output-dir
outputs/lar-training/phase04a-integrated`; selection and finalization through
`examples/lar_synthetic/finalization.py`, then `scripts/export_study.py lar`.
The same `environment-integrated/bin/python` executed
`scripts/run_minimal_example.py --output-dir outputs/minimal/phase04a-integrated-network`.
The initial S1 sandbox socket denial produced a distinct incomplete directory;
no successful evidence was overwritten. Finalization's cache denial preceded its
attempt receipt; the enabled final scoring ran exactly once.

All scientific execution used CPU, single-threaded except the canonical NumPy1
suite. Full original and integrated paper notebooks used `RESUM_GP_RESTARTS=1`;
JSON evidence records the actual elapsed times and parameters. Full source hashes,
package versions and absolute runtime paths are preserved in the linked receipts.
