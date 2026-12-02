I fixed both caption overlaps in the renderer source and have not rerendered. A stills-only pass still measures **290.09 s**, and ruff passes. The MP4, VTT, transcript and storyboard on disk are still from your previous render.

## Changes in `scripts/render_framework_overview.py`
- **Scene 08 (model choice):**
  - The field diagnostics picture box is 360 px tall instead of 400.
  - The bottom note ("winner: null · one seed · validation-guided fixture · exploratory, not proof of superiority") now sits at y=850, h=64 instead of y=920, h=80. Nothing on that slide goes below about y=915.
  - Its cues are capped at 60 characters, so each one fits on a single line and stays in the free bottom band.
- **Scene 12 (recap):**
  - The bullets start at y=540 instead of 600, and the authorship footnote at y=800 instead of 880. The fourth documentation link now ends at about y=750 and the footnote at about y=860.
  - Closing cues are placed at `line:82%` (top edge at about y=886) instead of `line:74%`. That puts them below the footnote and above the slide footer.
- **Mechanism:** a new set, `SHORT_CUES = {"08-lar-model-choice", "12-close"}`, names the scenes whose cues are capped at 60 characters. Every other scene keeps 96 characters and the default caption position.

No narration, caption wording, caveat, colour or asset changed. I checked the new beat-6 still of scene 08 and the final still of scene 12: the layout is intact, and both slides now leave the bottom band empty.

## Remaining issues
- **Placement is estimated, not measured.** I worked out where the cue lands from your 285 s screenshot (`line:74%` put the cue top at about y=800 in the frame). Firefox may lift bottom cues when the player controls are showing. Please recheck scene 08 beat 6 and the closing cue in real playback.
- **Other scenes may have the same problem.** Default two-line cues may still cover low elements I haven't checked:
  - scene 02, the "Boundary" label at about y=925;
  - scene 07, the run note and the last stat box, which reach about y=995;
  - scene 10, the bold summary line at about y=900–935.

  If playback shows overlap there, adding those scene IDs to `SHORT_CUES` is the minimal fix.

## Authorship
Claude Opus 5.5 (`claude-opus-5-5`), in the same video-author session; the primary supplied no wording or layout.

## Render command
```bash
cd /tmp/resum-flex-04c && FRAMEWORK_FFMPEG_DIR=/home/yuema137/.cache/rattler/cache/cached-envs-v0/ffmpeg-6f7aba847560f762/bin outputs/lar-runtime/environment-integrated/bin/python scripts/render_framework_overview.py
```
