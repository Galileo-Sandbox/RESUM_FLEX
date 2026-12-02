# Opus source handoff

Local paths normalized for publication. The primary rendered the handed-off code after the author’s CLI tool allowlist denied its compound local test command.

The five-scene handoff is written to `the scene-source handoff`. I have not compiled or rendered it: running Python needed approval, and you asked me not to loop on permission. Primary's stills-only run will be the first layout and overflow check.

**Scenes** (42 beats in total):

| Scene | Beats | Visuals |
|---|---|---|
| Cover + agenda | 6 | The first frame already shows the large RESUM_FLEX and "From simulation events to the next run", with a three-box flow (events → rates with uncertainty → next run). From beat 3, the cover is replaced by "Three parts" and three chapter cards, each a connected mini-flow: events → CNP → MFGP → next θ; photons → model → validation; you ask → agent runs → read results. |
| A known problem: events and rates | 7 | θ and φ definition boxes, then the truth-and-rate plot. Three cards fill in below it: the Bernoulli outcome, the left panel (event probability), and the right panel (average over uniform φ). The last card turns teal for "what a design decision needs". |
| Learning event probabilities: the CNP | 8 | "CNP · conditional neural process", then context (θ, φ, X) → encoder → mean pool → trial summary, and target φ → decoder → p(θ, φ). A "θ from the trial" label sits beside the summary-to-decoder arrow. Badges follow for the training settings, "true probability not used", and "context outcomes are inputs, real LAr network has no context". Then the reconstruction plot and a 0.0105 card. |
| Three levels, one rate curve: MFGP | 8 | The MFGP box, then three lanes: 80 settings 32+32 network mean, 8 settings 64+64 network mean, same 8 settings raw m/64. Arrows end on the box edge, followed by a "three views of one simulator" card. Then the initial-GP plot with legend cards and the ±1σ band note. |
| Choosing the next simulation: IVR | 7 | A five-step loop: score θ by expected latent variance cut → pick → simulate 128 (64+64) → add mean + raw fraction → refit. A ×3 return arrow and a "CNP weights fixed" tag. Then the IVR plot, the picks −1, 0.29, −0.65, a boundary-pick note, and "0.00289 → 0.00220, saved predictive variance −23.9% · picks used latent criterion". The bridge closes the scene: toy pipeline CNP → MFGP → IVR versus real LAr photon data → event model → validation, with "MFGP / IVR: not run yet" dashed. |

**Spoken text:** taken from the approved draft as it stands now, including two sentences the draft changed while I was writing:
- CNP: the target uses φ, and θ comes in through the shared context summary.
- MFGP: the ±1σ band covers new noisy high-fidelity fractions, including fitted noise.

The only pronunciation override is RESUM_FLEX → "RESUM FLEX". The diagram labels follow both changes.

**Layout:**
- **Bounds:** all content sits at y ≤ 875.
- **Fonts and titles:** labels are 24 px or larger, and on-screen titles are shortened to fit 1680 px.
- **Plots and arrows:** plots have no on-frame caption, with provenance in each scene's evidence list. Arrows end on box edges.

**For primary:**
- **Import header:** the file starts with an import block from `render_framework_overview`. Remove it if you paste the code in, or keep it and import `NEW_SCENES`.
- **Tightest spots to check:**
  - the four-line band note in the MFGP scene
  - the CNP training-settings badge
  - the 2-line agenda card titles
  - the 3-line loop boxes in the IVR scene
