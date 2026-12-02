# Final video authorship handoff

Claude Opus 5.5 (`claude-opus-5-5`) authored the narration, seven-scene storyboard,
flow diagrams and initial offline renderer in session
`664798d2-3aab-4b9a-9e63-7300e1ea89a5`. The same author revised the script in response
to the user's plain-language and diagram requirements. Integration applied reviewed
accuracy/label fixes, unit-consistent plots, explicit cached synthesis and playback fixes.

The current source is `SCENES` in `scripts/render_framework_overview.py`.
The [generated storyboard](../../media/framework-overview-storyboard.md) and
[spoken transcript](../../media/framework-overview-transcript.md) describe the final movie.
The [authorship record](authorship.json) separates authorship from integration work.

The independent reviewer used a separate exact Opus session,
`5b13ba46-77e0-4340-b3a2-77122a4f87a4`. See [review](review-pre-render.md).
The renderer measures the cached speech; no fixed duration target or speed adjustment is used.
