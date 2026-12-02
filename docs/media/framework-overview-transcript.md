# RESUM_FLEX framework overview — transcript

Authored by Claude Opus 5.5 (claude-opus-5-5); release-video revision: Claude Opus 5.5 (claude-opus-5-5), session 664798d2-3aab-4b9a-9e63-7300e1ea89a5. Narration: AI-generated voice (OpenAI gpt-4o-mini-tts-2025-03-20, voice sage), from cached clips. Scene lengths are measured; within-scene beat/caption times are estimated from text length in `framework-overview.mp4`.

## 0.0s — Overview

- [0.5–5.0s] This is RESUM_FLEX: from simulation events to the next run.
- [5.0–19.0s] Rare outcomes need many expensive simulations. RESUM_FLEX learns from the outcomes you have already simulated. It estimates rates with uncertainty, and suggests where to simulate next.
- [19.0–20.8s] We'll go in three parts.
- [20.8–26.5s] First, the toolkit pipeline, on a small problem where the answer is known.
- [26.5–30.1s] Second, a real liquid-argon pilot, step by step.
- [30.1–36.4s] Third, how you drive each step through your coding agent, and check what it saved.

## 37.2s — Toolkit pipeline · S1 toy: A known problem: events and rates

- [37.7–40.9s] Start with a toy where the truth is known.
- [40.9–51.0s] Each simulation trial has a design setting, theta. Each event inside it has its own condition, phi. Both run from minus one to one.
- [51.0–59.6s] The chance that an event succeeds is a smooth bump. It peaks at forty percent, near theta 0.2 and phi minus 0.2.
- [59.6–65.1s] Each event's outcome is a coin flip with that probability: one or zero.
- [65.1–70.9s] Two quantities matter here. The event probability depends on theta and phi.
- [70.9–78.6s] The rate of a design averages over uniformly sampled event conditions, so it depends on theta alone.
- [78.6–81.8s] That rate is what a design decision needs.

## 82.6s — Toolkit pipeline · S1 toy: Learning event probabilities: the CNP

- [83.1–87.4s] The first model is a conditional neural process, or C N P.
- [87.4–93.5s] For one trial, it sees a context set: some events with their theta, phi and outcome.
- [93.5–98.5s] It encodes each one, and averages them into a summary of that trial.
- [98.5–112.4s] Then, for a new target event, it combines that summary with the event's phi and predicts its probability. Theta enters through the context summary; every event in a trial shares that theta.
- [112.4–123.3s] Training runs five hundred steps, sixteen trials at a time, a hundred and twenty-eight events each, with thirty-two to ninety-six of them as context.
- [123.3–129.6s] It learns from the zero and one outcomes. Training does not use the true probability.
- [129.6–136.6s] Note one difference from the real liquid-argon network later. Here, context outcomes are inputs.
- [136.6–144.3s] Because the truth is known, we can check the result. Across the grid, the average error is about 0.0105.

## 145.1s — Toolkit pipeline · S1 toy: Three levels, one rate curve: MFGP

- [145.6–153.8s] Next, a multi-fidelity Gaussian process, or M F G P, turns those predictions into a rate curve, with uncertainty.
- [153.8–156.2s] It gets three levels of evidence.
- [156.2–165.6s] First, the network's averaged prediction at eighty cheap settings of theta, using sixty-four events each, half of them as context.
- [165.6–173.0s] Second, its averaged prediction at eight richer settings, with a hundred and twenty-eight events each.
- [173.0–179.2s] Third, the raw fraction of target events that succeeded, at those same eight settings.
- [179.2–191.3s] These are three views of one simulator, not three different simulators. The Gaussian process learns how the levels relate, and interpolates the mean rate across theta.
- [191.3–197.9s] In the plot, you see the known rate, the model's mean and its band, and the raw fractions.
- [197.9–211.8s] The one-sigma band describes new noisy high-fidelity fractions, including fitted observation noise. It is not just uncertainty in the mean rate. The network's own uncertainty is not passed in.

## 212.6s — Toolkit pipeline · S1 toy: Choosing the next simulation: IVR

- [213.1–215.7s] Where should the next simulation go?
- [215.7–229.7s] For each candidate theta, integrated variance reduction asks one question. If we simulated here, how much would the uncertainty across all of theta shrink? It picks the largest expected reduction.
- [229.7–243.7s] Then it simulates a hundred and twenty-eight new events there. It adds the network's prediction and the raw fraction, refits the Gaussian process, and repeats. The network itself is not retrained.
- [243.7–247.8s] Three picks: theta minus one, then 0.29, then minus 0.65.
- [247.8–257.8s] The first pick lies at the boundary. It was chosen for its expected uncertainty reduction, not because the true curve was known to be wrong.
- [257.8–268.6s] The saved predictive integrated variance fell from 0.0029 to 0.0022, about twenty-four percent. That's less uncertainty, not a proven gain in accuracy.
- [268.6–283.1s] The toolkit is general, and liquid argon is one application. In the real pilot that follows, only the data, event-model and validation parts run. There's no Gaussian process or active learning there yet.

## 283.9s — The question: What are we trying to predict?

- [284.4–292.6s] RESUM_FLEX helps build models from expensive simulations. Here we use it for a liquid-argon optical map.
- [292.6–300.7s] The question is simple. A photon starts somewhere in the argon. What's the chance any sensor sees it?
- [300.7–311.0s] In the simulation, each emitted photon is one event. Its outcome is one if at least one channel detected it, and zero if none did.
- [311.0–315.8s] A photon can leave several hit records. It still counts once.
- [315.8–322.1s] For one voxel, the observed rate is just k detected photons out of N simulated.
- [322.1–328.2s] That number carries Monte Carlo uncertainty. With few detections, it's noisy.

## 329.0s — The model: How the model turns photons into a rate

- [329.5–340.4s] Here's how the model works. Each photon goes in with three things: the voxel centre, where the photon starts relative to that centre, and its momentum components.
- [340.4–352.1s] A small neural network, a multilayer perceptron, maps those inputs to one number: the probability that this photon is detected. It learns from zeros and ones. Detected or not.
- [352.1–358.0s] Average that probability over a voxel's photons, and you get the voxel's predicted rate.
- [358.0–365.9s] Then compare it with counts. The scorer compares the observed count with a binomial count model at that averaged rate.
- [365.9–373.6s] Input scaling is fitted on the training voxels only. Validation and test photons do not contribute to that scaling.

## 374.4s — Real LAr pilot · data: Real LAr data: training and validation

- [374.9–382.9s] Now the real data. This is the actual request, translated into English: assign an agent to test performance on the real data.
- [382.9–397.0s] The first job is the split. The agent reconstructs the declared split from the application's manifests, using the declared algorithm and seed. The original saved split receipt isn't available, so this is a reconstruction.
- [397.0–402.2s] Positions assigned to the test set are excluded. Their files are never downloaded.
- [402.2–406.0s] From what's left, it picked a fixed, small development set.
- [406.0–414.6s] Sixty-four voxels for training, at fifteen hundred photons each. Ninety-six thousand photons, and a hundred twenty-three were detected.
- [414.6–418.5s] Sixteen more voxels decide which training checkpoint to keep.
- [418.5–423.4s] Eight voxels get predictions without labels, just to show the model's output.
- [423.4–433.3s] And thirty-two high-fidelity voxels, with five thousand photons each in this cohort, form a held-out development check, separate from checkpoint selection.

## 434.1s — Real LAr pilot · checks: Three different checks, kept apart

- [434.6–439.7s] There are three different checks here, and it's worth keeping them apart.
- [439.7–452.3s] Training runs its full thousand steps. Every hundred steps, the sixteen checkpoint voxels are scored, and the best stored step is kept. That's model selection, not an independent test.
- [452.3–456.9s] The thirty-two high-fidelity voxels provide the development score.
- [456.9–459.3s] The final test isn't opened at all.
- [459.3–470.0s] At prediction time, detection labels are never inputs. The trained model sees only photon features; the validation labels are used afterwards, for scoring.
- [470.0–474.9s] The eight input-only voxels are simply predicted from their own photons.
- [474.9–487.3s] The thirty-two scored voxels follow the application’s declared donor-scoring protocol. We follow that protocol here; we are not claiming it is superior to using own-photon inputs.
- [487.3–494.8s] Each target keeps its own voxel centre, but borrows the photon offsets and momenta from another scored voxel.
- [494.8–502.8s] That reuse only makes sense if photons are sampled the same way in every voxel. It's an assumption, and we state it.

## 503.6s — Real LAr pilot · result: Reading the result

- [504.1–514.9s] Here's the plot. Teal points are what the simulation observed in each validation voxel. On average, about 1.19 photons were detected per thousand.
- [514.9–531.2s] Purple bars show the model's 95-percent predictive range for an observed fraction, with a dot at its predictive mean. The grey dashed line is the simplest possible model: one constant rate, taken from the training data.
- [531.2–542.9s] The question is whether the network beats that line. It doesn't. The average error per voxel is 0.70 per thousand for the network, and 0.51 for the constant.
- [542.9–555.3s] The negative log probability of the observed counts is also lower for the constant. Lower is better, but its score leaves out uncertainty in the fitted constant rate.
- [555.3–563.6s] On the right, a good model would put points along the diagonal. These scatter. The correlation is close to zero.
- [563.6–575.4s] Keep the statistics in mind. There are only about six detected photons per voxel on average, so finite Monte Carlo statistics matter when you read each point.
- [575.4–580.7s] The network also predicted about twenty-six percent too high on average.

## 581.5s — Real LAr pilot · uncertainty: What the uncertainty does, and doesn't, cover

- [582.0–585.9s] The network's uncertainty comes from a Bayesian last layer.
- [585.9–602.7s] Only the final layer is treated as uncertain; the earlier layers stay fixed. A Gaussian approximation is centred on the trained final weights. Its width reflects how sharply the training photon labels constrain those weights, plus a fixed prior strength.
- [602.7–606.4s] Sampling these weights gives a spread of possible rates.
- [606.4–611.2s] Each possible rate then predicts a spread of counts, from binomial noise.
- [611.2–614.7s] Together, those make the plotted predictive intervals.
- [614.7–620.7s] They cover 27 of the 32 observed voxels. At ninety-five percent you'd expect about thirty.
- [620.7–631.6s] They leave out uncertainty in the earlier layers and the finite donor sample. They do not provide a full account of model mismatch, or sensitivity to the fixed prior.
- [631.6–635.7s] So read them as conditional intervals, not a full error budget.

## 636.5s — Checks and next steps: What the agent checks, and what you'd try next

- [637.0–640.6s] Before trusting any of this, the agent checks it.
- [640.6–656.2s] It recounted all hundred and twelve labeled files from the raw records. It recomputed the likelihood independently. Then it reran training and scoring from scratch, and every array matched exactly, on the same machine.
- [656.2–662.6s] What would you try next? Look at the residuals against position, and form one hypothesis.
- [662.6–666.8s] The real pilot doesn't do that loop yet. It's a fixed run.
- [666.8–669.9s] But you can see the loop on synthetic data.
- [669.9–681.1s] There, you ask the agent to propose one change, saved with its rationale. Here it's a network that sees smooth sine and cosine features of the voxel centre.
- [681.1–687.2s] You can ask for the proposal alone, or authorize the agent to run the next trial too.
- [687.2–692.7s] The trial runs in a new folder, and is checked on the same validation voxels.
- [692.7–700.2s] The average error moved from 0.311 to 0.290. Both still over-predicted everywhere. So there's no winner.
- [700.2–703.8s] And that doesn't say anything about the real data.

## 704.6s — Get started: Try it yourself

- [705.1–708.7s] To start, open the project in Codex or Claude Code.
- [708.7–715.4s] Run the toy example first. Then the synthetic liquid-argon examples. They need no data access.
- [715.4–720.3s] On the synthetic study you can propose a change, run it, and compare.
- [720.3–732.4s] If you have NERSC access to the real simulation, you can run the same real pilot yourself. It downloads only the development files, and every run goes into a new folder.
- [732.4–740.8s] Ask for the step you need, or a complete supported workflow. Check the counts and plots. Then decide what to try next.
