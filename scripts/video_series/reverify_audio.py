#!/usr/bin/env python3
"""Re-verify an already exported episode's audio under the current checks, without re-exporting.

The MP4 and its render receipt are never written. Steps:
  1. the MP4's sha256 must equal the render receipt's (the accepted media is unchanged);
  2. the narration is re-mastered with the current audio_master into a scratch WAV, using the
     scene lengths of the render receipt and the target of the audio receipt; the WAV is compared
     byte for byte with the WAV the export muxed (cache_root/series-frames/eN-assembly);
  3. the AAC decoded from the unchanged MP4 is checked with verify_final_media (the same rule as
     new exports);
  4. the audio receipt is rewritten from these results. It keeps the ORIGINAL
     producing_source_sha256 and adds a `verification` block with the verifying source hashes.
     Nothing is written if a check fails.

usage: python scripts/video_series/reverify_audio.py N
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audio_master as AM  # noqa: E402
import episode  # noqa: E402
import timeline as TL  # noqa: E402
from storage import project_dir  # noqa: E402

SERIES = HERE.parents[1] / "docs/media/series"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    n = ap.parse_args().n
    rec = json.loads((SERIES / f"episode-{n}.render.json").read_text())
    old = json.loads((SERIES / f"episode-{n}.audio.json").read_text())
    mp4 = project_dir("media_root", "series") / Path(rec["file"]).name
    if sha(mp4) != rec["sha256"]:
        raise SystemExit(f"episode {n}: MP4 sha256 differs from its render receipt; refusing")
    tempo = rec.get("tempo", 1.0)
    frames = {s["id"]: s["output_frames"] for s in rec["scenes"]}
    spf = AM.SR // episode.FPS
    proofs = []
    if tempo == 1.0:
        ep = TL.episode(n)
        parts = [(sc, frames[sc["id"]] / episode.FPS) for sc in ep["scenes"]]
        clips = [sc["audio"] for sc, _ in parts]
    else:  # the same layout and audio path as the export (episode.main)
        ep = TL.episode(n, aligned=True)
        F, G = episode.global_frames([sc["length"] for sc in ep["scenes"]], tempo)
        if [G[k + 1] - G[k] for k in range(len(ep["scenes"]))] != [
            frames[sc["id"]] for sc in ep["scenes"]
        ]:
            raise SystemExit(f"episode {n}: final frame layout differs from the render receipt")
        parts = []
        for k, sc in enumerate(ep["scenes"]):
            f = episode.retime("", None, sc, tempo, F[k], G[k], G[k + 1])[2]
            parts.append((f, (G[k + 1] - G[k]) / episode.FPS))
        clips = [AM.tempo_clip(sc["audio"], tempo) for sc in ep["scenes"]]
        import caption_alignment as CA

        proofs = [
            CA.validate_processed_audio(sc["id"], c, TL.MANIFEST)
            for sc, c in zip(ep["scenes"], clips, strict=True)
        ]
    scene_samples = [frames[sc["id"]] * spf for sc in ep["scenes"]]
    target = old["mastering"]["target_LUFS"]
    wav = project_dir("cache_root", "series-audio-verify") / f"reverify-e{n}.wav"
    rep = AM.master(
        clips,
        [sc["lead"] for sc, _ in parts],
        [0.0] * len(parts),
        wav,
        target,
        scene_samples=scene_samples,
    )
    exported_wav = (
        project_dir("cache_root", "series-frames") / f"e{n}-assembly" / "narration-mastered.wav"
    )
    same_wav = exported_wav.is_file() and sha(exported_wav) == sha(wav)
    final = AM.verify_final_media(mp4, rep, target, wav)
    failed = [k for k, v in (rep["checks"] | final["checks"]).items() if v is False]
    if failed or not same_wav:
        raise SystemExit(
            f"episode {n}: re-verification failed {failed}, mastered WAV identical: {same_wav}; "
            "receipt unchanged"
        )
    args = SimpleNamespace(
        n=n,
        target=target,
        target_justification=old["mastering"]["target_justification"],
        tempo=tempo,
    )
    audio = episode.audio_receipt(args, ep, parts, rep, final, rec)
    if proofs:
        audio["processed_audio_proofs"] = proofs
        audio["processed_audio_proof_stage"] = (
            "caption_alignment.validate_processed_audio, re-run at this verification"
        )
    src = {f.name: sha(f) for f in sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.mjs"))}
    audio["verification"] = {
        "kind": "re-verification of the accepted MP4 under the current checks; no re-export "
        "(the mastering is reproduced in scratch only to rebuild its report and must be "
        "byte-identical to the WAV the export muxed)",
        "media_sha256_unchanged": True,
        "mastered_wav_bit_identical_to_export": same_wav,
        "mastered_wav_sha256": sha(wav),
        "producing_source_sha256": "unchanged: see producing_source_sha256 (the export's source)",
        "verifying_source_sha256": src,
        "previous_audio_receipt_sha256": sha(SERIES / f"episode-{n}.audio.json"),
    }
    if "narration_provenance" in old and old["narration_provenance"].get("annotated_after_export"):
        audio["narration_provenance"] |= {
            "annotated_after_export": True,
            "annotation_note": (
                "added after export; the media, its sha256 and every check are unchanged"
            ),
        }
    (SERIES / f"episode-{n}.audio.json").write_text(json.dumps(audio, indent=1) + "\n")
    print(
        json.dumps(
            {
                "episode": n,
                "final": audio["final"],
                "wav_identical": same_wav,
                "accepted_gate_marginal_moves": final["accepted_gate_marginal_moves"],
                "deadband": rep["limiter_deadband_dB"],
                "checks": final["checks"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
