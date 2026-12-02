## PASS

Both repaired images are correct, and nothing in them blocks release.

- **`preview_04_02.png`:**
  - The first loop box now reads "expected integrated latent variance reduction". That matches the acquisition criterion in `core/optimizer.py`, and the misleading "cut" wording is gone.
  - The four lines fit inside the box without clipping. The padding is tight, about 20 px top and bottom, but not touching.
  - The arrows still meet the box edges.
- **`preview_04_05.png`:**
  - The card now reads "0.00289 → 0.00220 · integrated predictive variance −23.9% · latent acquisition". That correctly names the saved quantity, the predictive variance integrated over θ.
  - It also keeps it separate from the latent criterion used to choose the picks, and it no longer conflicts with the per-θ standard deviation in the right-hand panel.
  - Nothing overlaps, and the card ends at about y = 865, above the caption band.

My earlier scientific and visual checks still stand. I haven't heard the audio, so voice quality and the timing of captions and slide changes against the narration still need the playback check.
