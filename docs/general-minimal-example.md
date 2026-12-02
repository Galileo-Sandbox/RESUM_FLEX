# Where should the simulator run next?

From the repository root, with [Pixi](https://pixi.sh/) installed, run:

```bash
pixi run demo
```

Pixi prepares the locked CPU environment. Each run gets a fresh folder under
`outputs/s1/`. Open the executed notebook at the path printed when it finishes.
You can also [read the illustrated notebook](../notebooks/minimal_example.ipynb)
before running it.

## Read the result

Follow one design coordinate through the example. The first heatmap shows how
event probability depends on both the design and the event conditions. The GP
plot averages over events and shows what the model knows about each design.
The last plot shows where three extra simulations were spent.

For the exact numbers, find **Saved inspection result**. Its
`initial_posterior` records the GP prediction before active learning;
`first_acquisition` identifies the first design selected. The run also saves
its configuration, kernel and package versions.

## Ask Codex

> Inspect my latest completed S1 demo in outputs/s1. Which design did IVR pick
> first, and what was the initial GP prediction at the recorded query point?
> Cite the notebook and fields you used.

The [inspection skill](../.agents/skills/inspect-study-run/SKILL.md) can answer
from saved outputs. Try asking for ROC AUC as well: the demo records coverage
and prediction error, so a good answer will identify the missing ROC AUC result.
