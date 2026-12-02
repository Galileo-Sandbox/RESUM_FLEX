# Framework overview narration — reviewed narration

Author: Claude Opus 5.5 (claude-opus-5-5), session 664798d2-3aab-4b9a-9e63-7300e1ea89a5. Reviewed integration edits clarify scientific scope, units and wording.

681 spoken words; 3767 characters; 43 clips. The final audio was synthesized from these reviewed lines; see the shipped cache manifest.

## RESUM_FLEX

This is RESUM FLEX. It helps you plan expensive physics simulations.

Some events are rare. Simulating enough of them takes a long time. So a model learns from the simulations you already have.

It tells you what rates to expect, and where to simulate next.

You don't have to write the pipeline yourself. You ask your coding agent, in Codex or Claude Code.

Here's how the work splits. You ask, and you decide. The agent runs each step, and saves what it did.

## Start with a small example

How do you start? With a small example that needs no detector at all.

You ask your agent to run it. It runs the demo, and saves everything in a new folder.

Here's how to read the first plot. The model learned how likely an event is, across a grid where the true answer is known.

Its average error is 0.0105. That's about one percentage point.

The last plot shows where three extra simulations went. The first one went to the left edge of the range.

Later, you can ask what the run found. The agent reads the saved files, and runs nothing new.

## Train a model on simulated detector data

Next, a detector example. It uses synthetic liquid argon data, so anyone can run it.

You ask for a first model. The agent prepares the data, and trains on cheap simulations.

Then it checks the model on more precise simulations it never saw.

Here's how to read the result. On the left, each dot is one region of the detector. A perfect prediction sits at zero.

Every dot sits above zero. The model predicts too high, everywhere.

On the right, the crosses are what was observed. None of them falls inside the model's predicted range.

## Try a different model

What would you change? You can ask the agent to suggest one next step.

It suggests another model and saves what will change. The data and training settings stay the same.

Here you asked for a suggestion only. You can read it, then ask for the new run.

The new model is checked on the same data as the first one.

The new model's average error is a little lower: 0.290, instead of 0.311.

But look at its plot. Every region is still predicted too high.

So neither model wins yet. That's worth knowing before you spend more time.

## Try it on real data

Now, real data. This was the actual request, translated from Chinese.

The agent follows the project's saved data settings and keeps the test data out.

It downloaded only a small, fixed set of development files.

It trained on sixty-four regions of cheap simulations, and made eight predictions.

Then it checked thirty-two regions of more precise simulations. It also ran everything again, and got the same numbers.

Here's how to read the plot. The larger dots are what was observed. The vertical bars show the model's predicted ranges. The dashed line is the training average.

On average, about 1.19 photons were detected per one thousand simulated.

The model's average error was 0.70 per one thousand. Just using the training average gave 0.51. So the simple average did better.

27 of the 32 observed rates fell inside the model's ranges. That is about 84 percent, below the 95 percent target.

So this small model didn't beat the simple average. That's useful to learn early.

## Check the results and choose what to do next

After each step, you decide what happens next. Every run keeps its settings and results.

You can try another idea, or stop here.

In the synthetic example, you can also pick a model and test it once. The test data is kept aside until you ask. The real-data check has no test step.

If a synthetic run stops partway, the agent can recover it. Finished training is kept. Training cut off midway is not resumed.

And you can share a readable report of what you found.

## Open the project and try it

Ready to try it? Open the project in Codex or Claude Code.

Start with the small example. Then try the synthetic detector example.

If you have access to the real data, you can run the real-data check too.

Ask for the step you need. Read the plots. Decide what to try next.
