# Natural-voice video delivery evidence

The current overview is 306.592 seconds with seven scenes, 43 cached speech clips and
81 caption cues. [Verification](verification.json) ties the source, cache and media to
file hashes. It also records the full-file decode and cross-artifact consistency checks.

- [Authorship](authorship.json) and [final handoff](author-storyboard.md)
- [Reviewed narration](authored-narration.md)
- [Pre-render review](review-pre-render.md) and [final release review](review-release.md)
- [Actual movie frames](frames.json), [real-data frame](frames/real-results.png)
- [Browser playback](browser.json), [real page](browser-real-results.png), [closing](browser-start.png)
- [Audio-cache checks](audio-cache-validation.json) and [reference voice](voice-reference.json)

The same independent Opus reviewer assessed final decoded frames, transcript and browser
proof. It did not subjectively listen to the narration. The browser playback check uses a
muted player and establishes decoding, seeking, loaded/active captions and progress.
The 17-second sage preview was provided to the user before full synthesis.

Only configuration summaries, aggregate metrics and derived plots from the real pilot
were shared for external review and narration; source arrays and raw event files remain local.
No additional scientific training/evaluation was run for this video.
