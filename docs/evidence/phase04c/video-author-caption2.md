I've moved the low elements in scenes 02, 07 and 10 so each slide now ends at about y=900 or higher, leaving y≥915 free for captions. The scene-07 still is clean, with everything inside y≤890. I did not look at the 02 and 10 stills, and I have not rerendered. The stills-only run finished without errors and still times at **290.09 s**; ruff passes.

Only coordinates and sizes changed in `scripts/render_framework_overview.py`; no wording, narration, colours or assets changed.

**Scene 02 (architecture)**
- The framework-core box is 600 px tall instead of 650, and the adapters box is 360 instead of 380.
- The two skills boxes now sit at y=650 and y=760, each 80 px tall; their connecting arrows were shifted to match.
- The dashed boundary line now ends at y=860.
- The "Boundary: core and schemas import no optical modules" label moved from y=925 to y=870 and ends at about y=904.

**Scene 07 (baseline)**
- The four stat cards are now 128 px tall at y=345, 478, 611 and 744, so the last one ends at y=872 instead of 995.
- The cards are 550 px wide at x=1250, so every label fits on one line.
- The top three card values are drawn at size 40.
- The "Current run" line moved up from y=870 to y=830 and ends at about y=890.

**Scene 10 (select/finalize, historical 03b)**
- The scored, excluded and unused node rows and their labels moved up by 15–25 px; the unused-test-split box now ends at y=895.
- The map picture box is 380 px tall instead of 400.
- The voxel table moved from y=690 to y=640.
- The "3 / 3 inside · MAE 0.033 · no sparse-region claim" line moved from y=900 to y=850 and ends at about y=884.

**Still to check:** I took the caption-band position from your earlier screenshots and did not re-measure it in Firefox. Please recheck these three scenes in real playback after you rerender.

**Authorship:** Claude Opus 5.5 (`claude-opus-5-5`), same video-author session, layout only.

**Render command:**
```bash
cd /tmp/resum-flex-04c && FRAMEWORK_FFMPEG_DIR=/home/yuema137/.cache/rattler/cache/cached-envs-v0/ffmpeg-6f7aba847560f762/bin outputs/lar-runtime/environment-integrated/bin/python scripts/render_framework_overview.py
```
