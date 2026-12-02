## PASS: no new layout or false-claim blocker in the actual player

**What I checked:** `domain-verification.json`, `domain-browser/browser-evidence.json` and three final-player screenshots, at 0:39, 4:17 and 6:33. I made no edits, API calls or renders.

- **Playback record:**
  - The final video is 501.852 s long, at 1920×1080.
  - At every recorded point the player had loaded the video, was playing, and reported no error.
  - The caption track was showing, with 144 cues and one active cue.
  - The verification file lists 14 browser check points.
- **Screenshots:**
  - The captions sit in the band below the slide content in all three. They clear the bottom-most content: the "Schematic voxels…" note, the "Assumes photons are sampled…" box, and the "Prior strength fixed at 1…" note.
  - No clipping, box-padding failures or arrow-label collisions.
  - Each caption matches its scene: the Monte Carlo statement, the donor-sampling assumption, and "read them as conditional".
- **Claims on screen and on the page:**
  - The scientific statements are unchanged from the stills that passed review.
  - The page text keeps the negative result ("did not beat its constant baseline") and the scope limit ("does not reproduce the original study").
  - The best checkpoint at step 1,000 agrees with `domain-input-facts.json` (`model/checkpoints/best/model.json` metadata) and with `acceptance.json`.

**Limits of this confirmation:**
- I have not heard the audio. The browser check ran muted, and I make no judgement of voice quality, pronunciation or pacing.
- Timing within each scene (beats and caption cues) is estimated from each sentence's share of the characters. It is not aligned to the spoken words. Only the per-scene audio lengths are measured.
- No speech-recognition or forced word-alignment check was done. `domain-verification.json` records both of these claims as false.
- The full-file decode, hash consistency and byte-identical audio reassembly are taken from the recorded evidence. I didn't re-run them.
