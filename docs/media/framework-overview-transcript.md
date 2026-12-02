# RESUM_FLEX framework overview — transcript

Authored by Claude Opus 5.5 (claude-opus-5-5); release-video revision: Claude Opus 5.5 (claude-opus-5-5), session 664798d2-3aab-4b9a-9e63-7300e1ea89a5. Narration: AI-generated voice (OpenAI gpt-4o-mini-tts-2025-03-20, voice sage), from cached clips. Scene lengths are measured; within-scene beat/caption times are estimated from text length in `framework-overview.mp4`.

## 0.0s — The question: What are we trying to predict?

- [0.5–8.8s] RESUM_FLEX helps build models from expensive simulations. Here we use it for a liquid-argon optical map.
- [8.8–16.8s] The question is simple. A photon starts somewhere in the argon. What's the chance any sensor sees it?
- [16.8–27.1s] In the simulation, each emitted photon is one event. Its outcome is one if at least one channel detected it, and zero if none did.
- [27.1–31.9s] A photon can leave several hit records. It still counts once.
- [31.9–38.2s] For one voxel, the observed rate is just k detected photons out of N simulated.
- [38.2–44.3s] That number carries Monte Carlo uncertainty. With few detections, it's noisy.

## 45.1s — The model: How the model turns photons into a rate

- [45.6–56.5s] Here's how the model works. Each photon goes in with three things: the voxel centre, where the photon starts relative to that centre, and its momentum components.
- [56.5–68.2s] A small neural network, a multilayer perceptron, maps those inputs to one number: the probability that this photon is detected. It learns from zeros and ones. Detected or not.
- [68.2–74.1s] Average that probability over a voxel's photons, and you get the voxel's predicted rate.
- [74.1–82.0s] Then compare it with counts. The scorer compares the observed count with a binomial count model at that averaged rate.
- [82.0–89.7s] Input scaling is fitted on the training voxels only. Validation and test photons do not contribute to that scaling.

## 90.5s — General toy · no detector: A quick warm-up without a detector

- [91.0–98.1s] First, a warm-up that needs no detector. It's an analytical toy where the true probability is known.
- [98.1–105.3s] You ask your coding agent, Codex or Claude Code, to run it. It runs one command and saves a notebook.
- [105.3–111.0s] The network recovers the known probability, with an average error of about 0.01.
- [111.0–125.5s] In this toy, a Gaussian process then turns those estimates into a rate with uncertainty, and picks where three new simulations would reduce that uncertainty most. The first lands at the edge of the range.
- [125.5–133.8s] Keep that in mind. The Gaussian process runs here, in the toy. It doesn't run in the LAr pilot that follows.

## 134.6s — Real LAr pilot · data: Real LAr data: training and validation

- [135.1–143.1s] Now the real data. This is the actual request, translated into English: assign an agent to test performance on the real data.
- [143.1–157.2s] The first job is the split. The agent reconstructs the declared split from the application's manifests, using the declared algorithm and seed. The original saved split receipt isn't available, so this is a reconstruction.
- [157.2–162.5s] Positions assigned to the test set are excluded. Their files are never downloaded.
- [162.5–166.2s] From what's left, it picked a fixed, small development set.
- [166.2–174.8s] Sixty-four voxels for training, at fifteen hundred photons each. Ninety-six thousand photons, and a hundred twenty-three were detected.
- [174.8–178.7s] Sixteen more voxels decide which training checkpoint to keep.
- [178.7–183.6s] Eight voxels get predictions without labels, just to show the model's output.
- [183.6–193.5s] And thirty-two high-fidelity voxels, with five thousand photons each in this cohort, form a held-out development check, separate from checkpoint selection.

## 194.3s — Real LAr pilot · checks: Three different checks, kept apart

- [194.8–199.9s] There are three different checks here, and it's worth keeping them apart.
- [199.9–212.6s] Training runs its full thousand steps. Every hundred steps, the sixteen checkpoint voxels are scored, and the best stored step is kept. That's model selection, not an independent test.
- [212.6–217.1s] The thirty-two high-fidelity voxels provide the development score.
- [217.1–219.5s] The final test isn't opened at all.
- [219.5–230.2s] At prediction time, detection labels are never inputs. The trained model sees only photon features; the validation labels are used afterwards, for scoring.
- [230.2–235.2s] The eight input-only voxels are simply predicted from their own photons.
- [235.2–247.5s] The thirty-two scored voxels follow the application’s declared donor-scoring protocol. We follow that protocol here; we are not claiming it is superior to using own-photon inputs.
- [247.5–255.0s] Each target keeps its own voxel centre, but borrows the photon offsets and momenta from another scored voxel.
- [255.0–263.0s] That reuse only makes sense if photons are sampled the same way in every voxel. It's an assumption, and we state it.

## 263.8s — Real LAr pilot · result: Reading the result

- [264.3–275.2s] Here's the plot. Teal points are what the simulation observed in each validation voxel. On average, about 1.19 photons were detected per thousand.
- [275.2–291.5s] Purple bars show the model's 95-percent predictive range for an observed fraction, with a dot at its predictive mean. The grey dashed line is the simplest possible model: one constant rate, taken from the training data.
- [291.5–303.2s] The question is whether the network beats that line. It doesn't. The average error per voxel is 0.70 per thousand for the network, and 0.51 for the constant.
- [303.2–315.5s] The negative log probability of the observed counts is also lower for the constant. Lower is better, but its score leaves out uncertainty in the fitted constant rate.
- [315.5–323.8s] On the right, a good model would put points along the diagonal. These scatter. The correlation is close to zero.
- [323.8–335.6s] Keep the statistics in mind. There are only about six detected photons per voxel on average, so finite Monte Carlo statistics matter when you read each point.
- [335.6–341.0s] The network also predicted about twenty-six percent too high on average.

## 341.8s — Real LAr pilot · uncertainty: What the uncertainty does, and doesn't, cover

- [342.3–346.1s] The network's uncertainty comes from a Bayesian last layer.
- [346.1–362.9s] Only the final layer is treated as uncertain; the earlier layers stay fixed. A Gaussian approximation is centred on the trained final weights. Its width reflects how sharply the training photon labels constrain those weights, plus a fixed prior strength.
- [362.9–366.6s] Sampling these weights gives a spread of possible rates.
- [366.6–371.4s] Each possible rate then predicts a spread of counts, from binomial noise.
- [371.4–374.9s] Together, those make the plotted predictive intervals.
- [374.9–380.9s] They cover 27 of the 32 observed voxels. At ninety-five percent you'd expect about thirty.
- [380.9–391.8s] They leave out uncertainty in the earlier layers and the finite donor sample. They do not provide a full account of model mismatch, or sensitivity to the fixed prior.
- [391.8–396.0s] So read them as conditional intervals, not a full error budget.

## 396.8s — Checks and next steps: What the agent checks, and what you'd try next

- [397.3–400.8s] Before trusting any of this, the agent checks it.
- [400.8–416.4s] It recounted all hundred and twelve labeled files from the raw records. It recomputed the likelihood independently. Then it reran training and scoring from scratch, and every array matched exactly, on the same machine.
- [416.4–422.8s] What would you try next? Look at the residuals against position, and form one hypothesis.
- [422.8–427.0s] The real pilot doesn't do that loop yet. It's a fixed run.
- [427.0–430.1s] But you can see the loop on synthetic data.
- [430.1–441.3s] There, you ask the agent to propose one change, saved with its rationale. Here it's a network that sees smooth sine and cosine features of the voxel centre.
- [441.3–447.4s] You can ask for the proposal alone, or authorize the agent to run the next trial too.
- [447.4–452.9s] The trial runs in a new folder, and is checked on the same validation voxels.
- [452.9–460.4s] The average error moved from 0.311 to 0.290. Both still over-predicted everywhere. So there's no winner.
- [460.4–464.0s] And that doesn't say anything about the real data.

## 464.8s — Get started: Try it yourself

- [465.3–468.9s] To start, open the project in Codex or Claude Code.
- [468.9–475.6s] Run the toy example first. Then the synthetic liquid-argon examples. They need no data access.
- [475.6–480.6s] On the synthetic study you can propose a change, run it, and compare.
- [480.6–492.6s] If you have NERSC access to the real simulation, you can run the same real pilot yourself. It downloads only the development files, and every run goes into a new folder.
- [492.6–501.1s] Ask for the step you need, or a complete supported workflow. Check the counts and plots. Then decide what to try next.
