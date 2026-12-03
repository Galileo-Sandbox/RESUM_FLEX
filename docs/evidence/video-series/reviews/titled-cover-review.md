# Full opening slides and descriptive filenames

Scope: the two requested delivery corrections after PR #30. Claude Opus 5.5 authored
and exported the cover change; Codex independently inspected its actual first-frame
images and checked the final media files. The narration and scientific examples were
not regenerated.

## Results

- The decoded frame at **0.000 seconds** contains the complete first slide in every
  episode: title, episode contents and illustration. Codex viewed all four PNGs that
  the actual Opus producer extracted from the final MP4s. No opening slide is blank.
- Every canonical filename includes the episode number and explicit title, matching
  the [series index](../../../media/series/README.md) and render receipt.
- A separate read-only Codex check fully decoded all four files and verified file
  hashes, unchanged chapter metadata and episode lengths, and **identical AAC packet
  hashes** against the previous delivery. See [machine evidence](titled-cover-media-check.json).
- The Opus producer's [comparison](../../../media/series/first-frame-fix.json) also
  verifies identical decoded audio and preserved later scenes. Episode 4's scene HTML
  contains different checkout paths; its decoded video after the cover is identical
  (infinite PSNR), so that path difference does not change the content.
- Prior cross-surface scientific and tutorial reviews remain available for the
  preserved content. Their original media receipts are retained in
  [the historical archive](../../../media/series/history/before-titled-covers/).

These checks establish the cover and filename changes and preservation of the existing
content. They do not add a new listening assessment or a new scientific measurement.

## Code and publication checks

- Repo-wide Ruff: PASS.
- Video regression suite: 62 cases PASS, including named delivery and rejected mismatched,
  unfinished or failed audio-copy receipts. Scratch-writing audio tests were run with the
  normal filesystem approval after the restricted sandbox rejected that cache write.
- Framework smoke: all stages PASS (10.7 s).
- The new render and audio receipts agree on each current file and hash. Audio-copy receipts
  explicitly retain the original measurement provenance, and the copy check verifies that
  source and output AAC packets are identical. No new TTS request was made.
- Public tutorial and overview links still resolve to the series index; its filenames,
  hash table and explicit four-file SCP template match the current render receipts.

## Playback of the corrected delivery

The actual Opus producer ran the existing local HTML5 check on all four titled files
and inspected the resulting player screenshots. Firefox 161 loaded, played and sought
each file with an audio track and visible burned-in captions, without a media error.
Codex independently checked that every file and SHA in
[browser-playback.json](../../../media/series/browser-playback.json) matches the current
render receipt and that the aggregate result passes. Playback was muted; the known
Chromium build without H.264/AAC support is recorded separately and not counted.
