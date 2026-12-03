<!-- Local checkout path normalized for publication; original audit receipt retained locally. -->

# Cross-surface consistency: closing review

Checked 2026-12-03 00:10 UTC (2026-12-02 local). Reviewed worktree:
the isolated video worktree, based on commit
`69857d41946cb35073b6ac59950d9f35f003828f`, with uncommitted series and documentation changes.
The main checkout remains at that commit; the documentation fixes below are present in the
video worktree, not yet merged into main.

**Verdict: earlier text/source/documentation findings CLOSED in the production candidate.
Final audio and audiovisual release acceptance remain PENDING.**

Current narration manifest SHA-256:
`9ed0bad33cfe5d17d1e642643395636a3a1a2f2480555c82e9ece77ffbdea5cc`.
Full checked file hashes are in the retained local `closing-source-hashes.json` receipt; preview checks are in
the retained local `preview-file-check.json` receipt. This review introduces no new wording requests.

## Closed findings

| Previous issue | Current evidence | Disposition |
|---|---|---|
| E4 predictive trace was described as model uncertainty | `e4-inspect` now says “saved integrated predictive-variance trace” and “does not establish better accuracy” | Closed |
| Integrated trace needs its domain/quantity specified | `e1-ivr` says “predictive variance integrated over theta”, includes noise and refitting; viewed `e1-e1-ivr-mid.png` labels “saved integrated predictive variance”, “over θ; includes observation noise; not the criterion” | Closed; values and 24% interpretation unchanged |
| First MLP abbreviation and field-model meaning | `e2-model` binds multilayer perceptron to M L P. `e4-capabilities` explains sine/cosine voxel-coordinate features; viewed capability still displays the same explanation | Closed; matches bounded theta Fourier encoding |
| Main tutorial omitted the count approximation boundary | Worktree `docs/lar-real-pilot.md:133` explains per-draw photon-probability averaging, binomial approximation for heterogeneous probabilities, and fixed earlier layers | Closed in worktree; include this change in publication/merge |
| Demo could imply a nonexistent compare Skill invocation | `e4-authorize` narration describes run and compare without an invented call. Viewed `e4-e4-authorize.png`: execute-study-trial -> run command -> compare command, explicitly “no separate skill” | Closed; matches recorded turn 04 |
| Support scope and contracts | Current narration and viewed capability still distinguish S1 sampling-seed repeats, bounded synthetic MLP/field choices, fixed real-pilot/read. Documentation still distinguishes command checks from descriptive contracts | Closed; binding checker PASS |
| LAr scatter panel had an interval key | Viewed `e2-e2-result.png` shows observed x/predicted y per 1,000, diagonal as perfect prediction, explicitly no intervals on this panel | Closed; source/still independent Opus close-out agrees |
| Ann benchmark caveat needed settings difference as well as unavailable outputs | `e2-close` says reference outputs unavailable and pilot settings differ | Closed; matches real-pilot tutorial |
| Public/local storage paths | Public scientific commands remain `pixi run demo` and application tasks. Series production docs explain local configured scratch roots separately | Closed; no private scratch path required by the public scientific tutorial |

The necessary definitions remain in their accepted first-occurrence positions. Later scenes
reuse the terms; no additional glossary or repeated mechanism explanation was introduced.

## Checks actually performed in this closing pass

- Read the corrected manifest, scene-source changes, worktree tutorial paragraph, current
  production notes and independent exact-Opus close-out reports.
- Verified all 27 clip texts equal the ordered speech/caption beats joined by spaces.
- Ran `python3 scripts/build_study_capability_reference.py --check` in the video worktree:
  PASS.
- Viewed four existing author-rendered stills: `e1-e1-ivr-mid.png`, `e2-e2-result.png`,
  `e4-e4-authorize.png`, `e4-e4-capabilities.png`. Relevant data labels, captions and operation
  scope agree; captions are inside the reserved band and no text is clipped in these samples.
- Hashed all four stable preview MP4s; each matches its `episode-N.render.json` receipt.
- Episode 4 has complete producing-source hashes and the manifest hash. All listed source
  files matched at the check time. Episodes 1–3 have older-format receipts without those fields;
  no retrospective source identity was invented.
- No image was authored, changed, decoded into a new visual artifact or rendered by this
  reviewer. No training, scoring, private raw-array read or new test-outcome access occurred.

## Existing media, and the limits of this review

| Episode | Preview length | Media SHA-256 prefix | Evidence |
|---|---:|---|---|
| 1 | 310.800 s | dce2e0e1b166 | Existing preview; older receipt format |
| 2 | 496.200 s | 4cb780159655 | Existing preview; older receipt format |
| 3 | 155.967 s | 242ee4d921c51 | Existing preview; older receipt format |
| 4 | 277.033 s | c8a1534aad66 | Current source/manifest hashes verified against receipt |

All are explicitly PREVIEW. Twenty-one narration clips are still missing; their scenes are
silent with estimated timing. Independent Opus scientific reviews cover candidate text and
stills, not completed speech or continuous final playback. This reviewer sampled existing
stills and checked preview file identities, not continuous audio/video delivery.

## Final release gate still pending

1. Complete the approved narration through an approved transport; record the final clip
   manifest, voice identity and budget evidence.
2. Have the actual Opus author re-export **all four** episodes with the complete audio and
   measured scene timings; every final export must have a full source/manifest/media receipt.
3. Check final speech against captions, pronunciation, caption-to-audio timing, scene changes,
   visible numbers and axes, diagram focus and complete sequential playback. No preview
   acceptance substitutes for this step.
4. Publish consistent episode links, README/status, chapter durations, source receipts and the
   real-pilot tutorial change together. Keep the old combined release clearly historical.

The transport approval and billing state are owned by the root/production coordinator; this
content review does not grant or revoke them.
