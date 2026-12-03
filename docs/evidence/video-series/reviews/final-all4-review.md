# Final four-episode cross-surface review

**PASS within the scope below.** No unresolved code/tutorial/document/video content discrepancy
was found in the final check. Worktree: `<checkout>`, HEAD
`7632ac0b6aa88345c7dcb5d11cf75900f99352db`. The author produced all visual assets and exports.

## Actual final exports

| Episode | Duration | SHA-256 | Independently measured LUFS / dBTP |
|---|---:|---|---|
| 1 | 351.200 s | 2ab6e43e03fdf7db7b8df1b44ef0c8cfd8fa80ac3b8c5cab927ea84295ed44b1 | -20.1 / -1.7 |
| 2 | 534.233 s | 5c2281cd170435edd3a77e63e6ba0d82295fafe817b03a79452e9f646843f669 | -20.1 / -1.8 |
| 3 | 175.567 s | b737c9674c045b639c40acb8647a613441632ea2cd9219e7151d93527b2e17bf | -20.1 / -2.0 |
| 4 | 304.300 s | 538ac06efd574069b85dfbffadea9d6c58e75db06b65573998dc00ad9dc5bb80 | -20.1 / -1.8 |

All four were fully decoded to null without errors and independently measured from the final
encoded audio. Chapter titles/times, durations, video/audio streams, media hashes and receipt
identities agree. These are canonical `episode-N.mp4` files, with no PREVIEW or `.part` suffix.
The total is 1365.3 seconds (22:45.3).

## Consistency checks completed

- Full caption text from all 27 rendered scene HTML files matches the frozen authoritative
  narration manifest. Speech-text assembly matches its caption/pronunciation beats. All
  caption cards are at most two lines, with valid, nonoverlapping time intervals. Final scene
  HTML hashes match render receipts and contain no pending-preview badge.
- All 27 calm Sage audio files are present and their actual bytes match the cache and audio
  receipts, with separate request and content hashes. The approved request manifest remains
  frozen at `785f0cd6…`; its old missing-status snapshot was not confused with current cache
  completion. The cache records 28 attempts, 27 successful clips, $19.00 reserved within $20.
- Read the current general tutorial, general comparison tutorial, synthetic LAr preparation,
  training and complete-research tutorials, real-pilot guide, target audit, notebook source,
  public task definitions and capability contracts. Their distinct exposure, feature views,
  model support, scoring and finalization boundaries agree with the final captions.
  See `final-tutorial-matrix.md` for the separate tutorial/example rows.
- General S1 still means CNP -> three-level GP -> IVR inside one run command. Follow-ups change
  training sampling only. Synthetic LAr permits bounded MLP/field changes. Real LAr remains a
  fixed development pilot. The real count target is detected photons, not hit-record
  multiplicity, with the documented averaged-probability binomial approximation.
- Viewed existing author-decoded final frames from each episode. Final E1 CNP and IVR frames
  show the correct context/target mechanism and integrated predictive trace; E2 count and
  interval frames match the target/model/negative result; E3 comparison uses shared residual
  scale and higher error; E4 replay and capability frames preserve the actual tool calls and
  application support boundaries. The sampled captions are readable and in-frame.
- Current root README, docs index and general/complete-synthetic tutorial links point to the
  series. The release-verification guide marks the previous combined movie historical. The
  series README's final filenames, durations, chapters and audio/source caveats match evidence.

## Audio review binding and explicit exception

The independent actual Opus review approved the audio checking contract whose
`audio_master.py` hash is `45079e240d589c5ec5b4895247be26ab417f3747f69949132168bd476cce8065`,
bound to commit `7f9642a`. E1's producing receipt uses that source; E2–E4 retain their original
producing hashes and record re-verification with the reviewed source without changing media.
This audit verifies those bindings, constants and final receipts rather than pretending every
file was produced by today's checkout.

E1 deliberately retains `raw_pauses_within_50ms: false`: one low-energy AAC threshold crossing
moved 110 ms. The actual speech edge is 25.79 s in both WAV and AAC, alignment lag is zero,
pause counts and complete speech are preserved, and the sole switched frame sits within the
reviewed gate margin (+0.02 / -0.07 dB). The independent predicate review included deletion,
shift, attenuation and inserted/removed-pause negative controls. The final receipt contains
the accepted marginal-energy evidence; this is not reported as a 110 ms speech displacement.
PCM retains its strict 20 ms test. The other episodes have no accepted marginal moves.

## Scope and limits

Machine checks, source/tutorial consistency and sampled final decoded frames PASS. This
reviewer did not continuously listen to all four videos, use speech recognition, or certify
subjective voice quality. Sentence placement uses audio pauses and text proportions rather
than word-level alignment. The documentation explicitly avoids a listening-test claim.
No new science experiment, held-out test evaluation or raw collaborator-array read occurred.

The machine results are in `final-all4-check.json`; exact tutorial/source hashes are in
`final-document-source-hashes.json`; the verified transfer list is `download-files.json`.

Public retrieval instructions are in `../../../media/series/README.md`; machine-specific transfer commands remain in the local audit.
