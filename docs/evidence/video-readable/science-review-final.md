## PASS

I'm Claude Opus 5.5 (`claude-opus-5-5`); the host tracks this session as `5b13ba46-77e0-4340-b3a2-77122a4f87a4`. I re-read the revised `docs/evidence/video-readable/new-segments-draft.md`, `docs/general-minimal-example.md` and the `core/surrogate_cnp.py` diff. I used no sources outside the verified public files, and made no edits or speech-synthesis calls.

All three fixes now match the public source:

1. **What the decoder sees.**
   - The draft's S1-2 visual step 3 now shows the target as φ only (line 111). The narration (lines 122–123) and the tutorial (lines 35–37) say the decoder combines the trial summary with the target's φ, and θ enters through the context summary because every event in a trial shares it.
   - This matches `surrogate_cnp.py`: the decoder takes `(r_trial, z_φ_target)`, and `forward` drops the target's θ.
2. **The shaded band.** S1-3 (lines 175–176) and the tutorial (lines 49–51) now say the one-sigma band describes new noisy high-fidelity fractions, including fitted observation noise, not just uncertainty in the mean rate. That matches `MultiFidelityGP.predict`, which includes the learned noise, and the notebook's own wording.
3. **Grid error vs GP inputs.** The draft (lines 138, 142–143) and the tutorial (lines 59–61) now say both use the same per-event mean from `resum_binary_moments`, averaged over different context/target samples, so the grid error is not the GP rate error.
   - The `surrogate_cnp.py` diff changes only the docstrings of `CnpOutput` and `predict_beta`, with no code lines touched.
   - The two-line `predict_beta` docstring now says the same thing twice. That's harmless and not a blocker.

**Also confirmed:**
- CNP and MFGP are spelled out at first use (lines 119 and 165).
- S1-1 now says the rate averages over uniformly sampled event conditions (line 88), matching the generator's uniform φ.
- The tutorial correctly says the IVR loop appends the network mean and the observed fraction to the two higher GP levels, keeps the CNP weights fixed, and that the 23.9% is not an accuracy gain.
