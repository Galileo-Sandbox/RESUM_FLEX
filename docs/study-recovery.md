# Recover a saved LAr run

Use the original checkout, revision, runtime and output paths. Recovery preserves
run identity and reuses each completed stage after checking its source, config
and output hashes:

```bash
pixi run lar-train --resume outputs/lar-training/trial
```

A successful training receipt means the training process exited successfully and
its outputs were recorded. Recovery verifies and skips that training, then runs
unfinished prediction, HF **validation** scoring and reporting. Completed runs
return their existing result. Changing settings while recovering is rejected.

To try a deliberate interruption at a durable boundary:

```bash
pixi run lar-research --output-dir outputs/lar-training/recovery --stop-after train
pixi run lar-train --resume outputs/lar-training/recovery
```

The first command intentionally stops with a nonzero exit and a failed notebook;
its successful training receipt remains. The second command keeps the same run
and model, and saves a completed notebook. Failed prediction/scoring outputs are
preserved in `attempts/` before an explicit recovery retries that stage. A stage permits at most three
archived retries; further failures stop for diagnosis.

This is **stage recovery**, not partial optimizer resume. The pinned checkpoints
contain model weights and posterior state, but no optimizer or RNG state. If
training was attempted without a durable success receipt, recovery refuses to
restart it—even if weights or history exist. A crash after training exits but
before its receipt is saved has the same ambiguous status. Preserve that run;
explicitly start a new run if you choose to repeat the work. Interrupted initial
preparation is also unsupported. No command silently treats a warm start as resume.

The local POSIX lock spans the launcher, notebook kernel and scientific child.
A second operation fails while any of those processes still holds it. Do not
remove the lock file to bypass a live operation. Windows recovery is unsupported.

The S1 notebook does not persist recoverable model stages. Inspect its failed
notebook, then explicitly start a new output directory if needed. Recovery never
applies to final held-out test scoring: finalization consumes at most one attempt,
and an interrupted or failed test attempt cannot be retried by this command.
