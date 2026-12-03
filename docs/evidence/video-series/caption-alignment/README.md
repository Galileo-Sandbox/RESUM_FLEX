# Speech alignment and missing-caption correction

The previous release had two independent problems. Caption boundaries were estimated
from character counts and detected pauses, and the sparse video sampler rounded a
caption boundary to a frame that could precede its start. The latter could hold a
frame without the new caption until that caption had already ended. Replaying the
published HTML and sample schedule found four entirely omitted cards; their exact
text and scene times are in `previous-missing-cues.json`.

The replacement uses the actual 27 narration recordings. A local, fixed-revision
Wav2Vec2 CTC acoustic model locates 2,778 normalized spoken words at 20 ms resolution.
The known transcript is aligned through the complete CTC graph, including blank
states between repeated letters. Unconstrained greedy recognition is retained for
every clip so the forced transcript is not mistaken for independent transcription.
The local Whisper check receives audio only, without the expected transcript. It
checks four complete clips and the low-confidence word windows in the others; scenes
without flagged words have no extra Whisper windows. It is not a claim that a human
listened to the entire series. See `independent-asr-observations.json` for the exact
coverage of each scene.

Inspection of the unconstrained transcripts and the additional recognition found
scientific spellings and pronunciation variants (theta, phi, voxel, acronyms), not
missing whole sentences. The spoken decimal tails in 0.70 and 0.51 are “seventy”
and “fifty one”; the numerical captions remain unchanged. One audible article differs
from the synthesis request: “takes **the** saved S1 run.” Both recognizers supported
that article. The explicit correction is in
`../../../media/series/transcription-corrections.json`; the original TTS manifest and
MP3 are preserved. Re-aligning the observed THE changes the acoustic score from
0.00156 for the forced A to 0.90173 (0.98785 in the accelerated recording).

Each displayed card covers a contiguous sequence of these measured words. There are
178 cards, all at most two lines in the production font. At the requested 1.1x speed,
the highest reading rate is 20.58 characters per second. Appearance/disappearance
times include small margins around the measured spoken words; no character-count
timing is used for a final release. The loader refuses missing, stale or unreviewed
alignment artifacts and checks that every normalized spoken word belongs to exactly
one card.

The actual Opus-produced 1.1x WAVs were separately passed through the acoustic model,
rather than treating a time division as proof. `accelerated-word-measurements.json`
contains those observations. Every corresponding word is covered by its new caption
window. The 95th percentile boundary difference from original time / 1.1 is about
22 ms, and the maximum is about 98 ms; both remain inside the card margins. These
are model-derived acoustic estimates, not sample-exact phoneme ground truth.

`verification.json` binds the acoustic artifacts and checks every source hash,
accelerated waveform hash, word sequence, card interval, line count and reading
speed. Regression tests include the previously missing static-cover sentence and
check the subtitle shown on every output frame, not merely that boundary frames
appear in a capture list. Negative tests reject early subtitle removal, late display,
stale audio, omitted words and shifted accelerated speech.

Final MP4 assembly and browser checks are a separate producer step. They must bind
the actual audio placement offsets and show the four previously missing cards in
decoded final frames. This document alone does not claim that rendering step passed.

## Reproducing the measurements

The optional tooling is isolated from the research environment. Models and emissions
are stored under the machine-local scratch cache; no audio is sent to a speech API.

- Acoustic model: `facebook/wav2vec2-base-960h`, revision
  `22aad52d435eb6dbaf354bdad9b0da84ce7d6156`, safe tensor weights; Transformers 4.57.3.
- Independent recognizer: `Systran/faster-whisper-small.en`, revision
  `d1d751a5f8271d482d14ca55d9e2deeebbae577f`; faster-whisper 1.2.1, CPU int8.
- `align_narration.py`: known-transcript CTC locations and unconstrained recognition.
- `check_narration_asr.py`: audio-only independent recognition, full clips or flagged windows.
- `build_caption_alignment.py`: maps measured words to the existing two-line captions.
- `verify_caption_alignment.py`: independently checks original and accelerated measurements.

The method follows the [PyTorch CTC alignment description](https://docs.pytorch.org/audio/stable/tutorials/forced_alignment_tutorial.html)
and the model's [16 kHz input specification](https://huggingface.co/facebook/wav2vec2-base-960h).
The deprecated TorchAudio alignment API is not used; the saved code contains its
own explicit CTC dynamic program.
