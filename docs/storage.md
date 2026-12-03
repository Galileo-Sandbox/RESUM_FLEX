# Keep large outputs in scratch

Keep source code, documentation and small reference assets in the checkout. Put
large datasets, run outputs and rebuildable caches in scratch. The operator's
home-directory limit is 100 GB.

When configured on a machine, this checkout records its storage locations in ignored
`storage.local.toml`. A fresh clone does not include that local file or its symlinks.

| Setting | Purpose |
| --- | --- |
| `scratch_root` | Project storage on the scratch filesystem |
| `runs_root` | Fresh study outputs and application runtimes |
| `data_root` | Downloaded input data |
| `cache_root` | Rebuildable caches |

The existing public study commands write under `outputs/`. When this ignored path
links to `runs_root`, the commands need no new storage flags. This routing is
configured locally for the operator's current checkout.
The local settings file records the policy; it does not automatically relocate
other caches or override every command. A command with an explicit output path
still uses that path.

To inspect the local routing without running a study:

```bash
readlink -f outputs
```

Keep lightweight manifests, checksums and reproducibility instructions in the
repository. Do not add large generated outputs or caches to Git.
Scratch is a separate storage location, not a backup guarantee; preserve the
source and the metadata needed to reproduce a study.

Before relocating existing artifacts, check for active writers and preserve their
recorded identity. Move or copy only the named project files, verify copies, and
retain compatible pointers when needed. Do not clean unrelated projects or delete
raw data as a side effect of changing output locations.
