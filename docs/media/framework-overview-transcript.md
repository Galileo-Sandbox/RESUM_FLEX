# RESUM_FLEX framework overview — transcript

Authored by Claude Opus 5.5 (claude-opus-5-5); release-video revision: Claude Opus 5.5 (claude-opus-5-5), session 664798d2-3aab-4b9a-9e63-7300e1ea89a5. Narration: AI-generated voice (OpenAI gpt-4o-mini-tts-2025-03-20, voice sage), from cached clips. Times are measured narration clip times in `framework-overview.mp4`.

## 0.0s — Overview

- [0.5–6.4s] This is RESUM_FLEX. It helps you plan expensive physics simulations.
- [6.7–16.0s] Some events are rare. Simulating enough of them takes a long time. So a model learns from the simulations you already have.
- [16.4–20.9s] It tells you what rates to expect, and where to simulate next.
- [21.3–27.6s] You don't have to write the pipeline yourself. You ask your coding agent, in Codex or Claude Code.
- [28.0–35.9s] Here's how the work splits. You ask, and you decide. The agent runs each step, and saves what it did.

## 36.9s — First example · no detector needed: Start with a small example

- [37.4–42.9s] How do you start? With a small example that needs no detector at all.
- [43.3–49.3s] You ask your agent to run it. It runs the demo, and saves everything in a new folder.
- [49.7–57.9s] Here's how to read the first plot. The model learned how likely an event is, across a grid where the true answer is known.
- [58.3–64.6s] Its average error is 0.0105. That's about one percentage point.
- [65.0–72.8s] The last plot shows where three extra simulations went. The first one went to the left edge of the range.
- [73.2–80.2s] Later, you can ask what the run found. The agent reads the saved files, and runs nothing new.

## 81.2s — Second example · synthetic detector data: Train a model on simulated detector data

- [81.7–88.2s] Next, a detector example. It uses synthetic liquid-argon data, so anyone can run it.
- [88.6–96.0s] You ask for a first model. The agent prepares the data, and trains on cheap simulations.
- [96.4–101.0s] Then it checks the model on more precise simulations it never saw.
- [101.4–109.4s] Here's how to read the result. On the left, each dot is one region of the detector. A perfect prediction sits at zero.
- [109.8–115.6s] Every dot sits above zero. The model predicts too high, everywhere.
- [115.9–123.7s] On the right, the crosses are what was observed. None of them falls inside the model's predicted range.

## 124.7s — Second example · one change: Try a different model

- [125.2–129.5s] What would you change? You can ask the agent to suggest one next step.
- [129.8–136.6s] It suggests another model and saves what will change. The data and training settings stay the same.
- [136.9–142.3s] Here you asked for a suggestion only. You can read it, then ask for the new run.
- [142.7–147.0s] The new model is checked on the same data as the first one.
- [147.4–154.3s] The new model's average error is a little lower: 0.290, instead of 0.311.
- [154.7–159.4s] But look at its plot. Every region is still predicted too high.
- [159.8–165.4s] So neither model wins yet. That's worth knowing before you spend more time.

## 166.4s — Real data: Try it on real data

- [166.9–172.5s] Now, real data. This was the actual request, translated from Chinese.
- [172.8–178.3s] The agent follows the project's saved data settings and keeps the test data out.
- [178.7–183.6s] It downloaded only a small, fixed set of development files.
- [184.0–190.3s] It trained on sixty-four regions of cheap simulations, and made eight predictions.
- [190.7–199.4s] Then it checked thirty-two regions of more precise simulations. It also ran everything again, and got the same numbers.
- [199.8–210.6s] Here's how to read the plot. The larger dots are what was observed. The vertical bars show the model's predicted ranges. The dashed line is the training average.
- [211.0–217.9s] On average, about 1.19 photons were detected per 1,000 simulated.
- [218.2–230.6s] The model's average error was 0.70 per 1,000. Just using the training average gave 0.51. So the simple average did better.
- [231.0–241.2s] 27 of the 32 observed rates fell inside the model's ranges. That is about 84%, below the 95% target.
- [241.6–246.9s] So this small model didn't beat the simple average. That's useful to learn early.

## 247.8s — Your decisions: Check the results and choose what to do next

- [248.3–254.7s] After each step, you decide what happens next. Every run keeps its settings and results.
- [255.1–258.5s] You can try another idea, or stop here.
- [258.9–269.7s] In the synthetic example, you can also pick a model and test it once. The test data is kept aside until you ask. The real-data check has no test step.
- [270.0–280.1s] If a synthetic run stops partway, the agent can recover it. Finished training is kept. Training cut off midway is not resumed.
- [280.5–284.1s] And you can share a readable report of what you found.

## 285.1s — Get started: Open the project and try it

- [285.6–290.1s] Ready to try it? Open the project in Codex or Claude Code.
- [290.5–294.7s] Start with the small example. Then try the synthetic detector example.
- [295.0–300.5s] If you have access to the real data, you can run the real-data check too.
- [300.9–305.6s] Ask for the step you need. Read the plots. Decide what to try next.
