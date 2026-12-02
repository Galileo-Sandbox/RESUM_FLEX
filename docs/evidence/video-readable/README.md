# Complete pipeline and readable-video revision

This revision responds to three viewing problems: the movie lacked a cover and contents,
downloaded MP4 copies did not show subtitles, and the minimal example did not explain the
complete CNP → MFGP → IVR workflow. The earlier LAr-focused movie remains a
[historical draft](../../media/archive/domain-draft/README.md).

The current movie introduces the complete analytical S1 example before the real LAr pilot.
The S1 neural model learns from binary outcomes, not the known probability. Its target
encoder uses event condition φ; design θ enters through the context summary. Three GP
levels combine two network estimates and a raw fraction at the same richer settings.
The plotted band is predictive, including observation noise. IVR selects by expected latent
integrated variance reduction; the saved predictive-variance reduction is not an accuracy claim.
The real LAr pilot remains an event-model validation exercise, without a GP or IVR stage.

## Review and provenance

- [Approved draft](new-segments-draft.md) and [Opus source handoff](author-handoff.md).
- [Exact author and reviewer identity](authorship.json).
- [Public source verification](public-source-check.json).
- [Initial scientific review](science-review-initial.md) and [corrected PASS](science-review-final.md).
- [Initial visual review](visual-review-initial.md) and [corrected PASS](visual-review-final.md).
- [Audio and executable-code integrity](audio-validation.json).
- [Final delivery checks](verification.json) and [actual encoded caption frames](caption-pixel-check.json).

The scientific review caught an inaccurate legacy `predict_beta` docstring and confirmed
its actual predictive transform. The tutorial and docstrings were corrected; executable
code and the recorded experiments are unchanged. The visual review replaced ambiguous
“variance cut” and explicitly labeled the integrated predictive variance.

English captions are painted into MP4 pixels at 40 px in a reserved bottom band, at most
two lines. The separate VTT is optional and disabled by default. Audio timing is measured;
within-scene captions and progressive reveals use character-based estimates, not forced
word alignment. Review of stills and muted browser playback does not establish subjective
voice quality or word-level synchronization.

Thirteen exact narration clips are cached: five new and eight unchanged. The cumulative
conservative API request reservation is $13.40 within the user’s $20 authorization; this
includes earlier failures and is not an actual provider bill. No new scientific run or Ann
benchmark reproduction was performed for this video revision.
