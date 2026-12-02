# Frozen premerge numerical references

Captured from separate `git archive` trees before resolving scientific conflicts:
upstream `6e34efe509c49bc7182453a2308766c98c068770` and Ann
`b185b97dceb8158513a74b1c1b17fe7821f3cfed`. No integrated implementation is imported
by the reference scripts: execute each with its original archive as current directory.
Environment: NumPy 1.26.4, Torch 2.11.0 CPU, GPy 1.13.2, one BLAS/OMP thread.

The scripts are preserved verbatim as `.py.txt`; copy them outside the checkout to execute.
`capture_numeric.py SOURCE OUTPUT` records extreme losses, gradients, nondefault
clamping, S1/S5/S7 seeded forward/split behavior and a three-level GP/IVR without
optimization. `capture_training.py OUTPUT` records 20 actual optimizer steps for
each old CNP objective, full small model states and predictions. The manifest seals
original JSON and script bytes; audit-only manifest entries refer to the integration
review evidence directory. Do not regenerate fixtures with current code to fix a test.

The stable-logit and clamped objectives deliberately differ in the tails. Tests
compare each public contract with its own original reference, including nonzero
stable-tail gradients and the old caller-supplied epsilon.
