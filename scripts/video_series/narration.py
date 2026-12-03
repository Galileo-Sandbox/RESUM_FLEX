#!/usr/bin/env python3
"""Authoritative ordered narration for the four-episode RESUM_FLEX series.

Writes docs/media/series/narration-manifest.json (small, tracked). Each scene is ONE whole
audio clip: its spoken text is the beats' `say` (or `caption`) joined with single spaces,
exactly as scripts/render_framework_overview.py:scene_narration did. A clip is reused only
when its full request (model, voice, instructions, input, format) hashes to an existing
content-addressed file; any changed text needs a complete new clip. Nothing is cut at an
estimated word boundary.

Sources (see `source` on each scene):
  old:<sid>   accepted beats from scripts/render_framework_overview.py SCENES, unchanged
  edit:<sid>  those beats with the minimal corrections of the series consistency audit
  e34:<sec>   docs/evidence/video-series/episodes-3-4-narration.md, with audit corrections
  new         short new cover / transition lines
Superseded and NOT used: author-storyboard.md opening, its "counts simulation hits, not
electronics or photoelectrons" line, its estimated audio trimming and "demo pending" notes;
the old single-movie opening; the synthetic-LAr 0.311 -> 0.290 model-change beats.

usage: python scripts/video_series/narration.py [--check-only]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(HERE))
from render_framework_overview import SCENES  # noqa: E402

OLD = {s.sid: s for s in SCENES}
OLD_CACHE = REPO / "docs" / "media" / "framework-audio"  # tracked historical clips (reuse source)
MANIFEST = REPO / "docs" / "media" / "series" / "narration-manifest.json"


def B(caption, say=None):
    return {"caption": caption, "say": say}


def old(sid):
    return [B(b.caption, b.say) for b in OLD[sid].beats]


def edit(sid, replace=None, drop=(), append=()):
    """Old beats with explicit replacements {index: beat}, dropped indices and appended beats."""
    beats = []
    for i, b in enumerate(old(sid)):
        if i in drop:
            continue
        beats.append((replace or {}).get(i, b))
    return beats + list(append)


def show(sid, i):
    return OLD[sid].beats[i].caption


# ----------------------------------------------------------------------------- episode 1
E1 = {
    "n": 1,
    "title": "Surrogate Modelling and Optimization",
    "subtitle": "CNP → MFGP → Active Learning",
    "scenes": [
        {
            "id": "e1-cover",
            "title": "RESUM_FLEX: Surrogate Modelling and Optimization",
            "source": "new (audit opening)",
            "beats": [
                B(
                    "This is RESUM_FLEX: surrogate modelling and optimization.",
                    "This is RESUM FLEX: surrogate modelling and optimization.",
                ),
                B("Rare outcomes need many expensive simulations."),
                B("A surrogate learns from simulated outcomes to predict probabilities or rates."),
                B(
                    "In this first episode, we follow the small example all the way through: event probabilities, "  # noqa: E501
                    "a rate curve with uncertainty, and the next simulation to run."  # noqa: E501
                ),
                B("Here, we choose that next simulation to reduce uncertainty."),
            ],
        },
        {
            "id": "e1-events",
            "title": "A known problem: events and rates",
            "source": "old:s1-question",
            "beats": old("s1-question"),
        },
        {
            "id": "e1-cnp",
            "title": "Learning event probabilities: the CNP",
            "source": "edit:s1-cnp",
            # audit: define grid error (absolute) and residual (signed) at first use
            "beats": edit(
                "s1-cnp",
                replace={
                    0: B(
                        "The first model is a conditional neural process, or CNP.",
                        "The first model is a conditional neural process, or C N P.",
                    )
                },
                drop=(7,),
                append=[
                    B("Because the truth is known, we can check the result."),
                    B(
                        "The grid error, the average absolute difference between predicted and known event probability, is 0.0105."  # noqa: E501
                    ),
                    B("The residual is prediction minus truth."),
                ],
            ),
        },
        {
            "id": "e1-mfgp",
            "title": "Three levels, one rate curve: MFGP",
            "source": "old:s1-mfgp",
            "beats": old("s1-mfgp"),
        },
        {
            "id": "e1-ivr",
            "title": "Choosing the next simulation: active learning with IVR",
            "source": "edit:s1-ivr",
            # audit: introduce active learning + IVR together; criterion = mean-rate uncertainty;
            # saved trace = predictive variance incl. observation noise and refitting.
            "beats": [
                B(show("s1-ivr", 0)),
                B("This is active learning: the current model chooses what to simulate next."),
                B(
                    "Here the criterion is integrated variance reduction, or IVR.",
                    "Here the criterion is integrated variance reduction, or I V R.",
                ),
                B(
                    "For each candidate theta, it asks: if we simulated here, how much would the uncertainty "  # noqa: E501
                    "in the mean rate, across all of theta, shrink? It picks the largest expected reduction."  # noqa: E501
                ),
                B(show("s1-ivr", 2)),
                B(show("s1-ivr", 3)),
                B(show("s1-ivr", 4)),
                B(
                    "The saved trace tracks a related but different quantity: the predictive variance integrated over "  # noqa: E501
                    "theta, which also includes fitted observation noise and changes as the model is refit."  # noqa: E501
                ),
                B(
                    "It fell from 0.0029 to 0.0022, about twenty-four percent. That's less uncertainty, "  # noqa: E501
                    "not a proven gain in accuracy."  # noqa: E501
                ),
                B(show("s1-ivr", 6)),
            ],
        },
    ],
}

# ----------------------------------------------------------------------------- episode 2
E2 = {
    "n": 2,
    "title": "The Liquid-Argon Optical Map",
    "subtitle": "Photons → detection labels → a checked pilot",
    "scenes": [
        {
            "id": "e2-cover",
            "title": "Episode 2: the liquid-argon optical map",
            "source": "new",
            "beats": [
                B("Episode two: the liquid-argon optical map."),
                B(
                    "We follow one fixed development pilot on real simulation data: from photons to detection labels, "  # noqa: E501
                    "a small network, and how its predictions score."  # noqa: E501
                ),
            ],
        },
        {
            "id": "e2-question",
            "title": "What are we trying to predict?",
            "source": "old:01-question",
            "beats": old("01-question"),
        },
        {
            "id": "e2-count",
            "title": "Hit records versus detected photons",
            "source": "e34:episode-2 count insert",
            # authoritative replacement of the superseded "counts simulation hits, not electronics" line  # noqa: E501
            "beats": [
                B("Here's a small illustration."),
                B("Three simulated photons leave two, zero and one optical-hit records."),
                B("That's three records, but two detected photons. The labels are one, zero, one."),
                B("So k is two, N is three, and the observed fraction is two thirds."),
                B(
                    "In the pinned application, a label records whether a photon has any optical-hit record."  # noqa: E501
                ),
                B("Building that label adds no photoelectron or electronics model."),
                B(
                    "Which detector effects the upstream simulation already includes depends on its campaign configuration."  # noqa: E501
                ),
                B(
                    "A separate, newer test tool in the upstream application also counts successes, k out of R, "  # noqa: E501
                    "for repeated runs of one fixed photon. It is not part of this pilot."  # noqa: E501
                ),
            ],
        },
        {
            "id": "e2-model",
            "title": "How the model turns photons into a rate",
            "source": "edit:02-model",
            # audit: state the binomial approximation once; ledger: MLP has no labelled context at prediction  # noqa: E501
            "beats": edit(
                "02-model",
                replace={
                    1: B(
                        show("02-model", 1).replace(
                            "a multilayer perceptron,", "a multilayer perceptron, or MLP,"
                        )
                        + " Unlike the CNP in episode one, it gets no labelled examples when it predicts.",  # noqa: E501
                        show("02-model", 1).replace(
                            "a multilayer perceptron,", "a multilayer perceptron, or M L P,"
                        )
                        + " Unlike the C N P in episode one, it gets no labelled examples when it predicts.",  # noqa: E501
                    ),
                    3: B(
                        "Then compare it with counts. For scoring, we approximate the count distribution with a "  # noqa: E501
                        "binomial model at that averaged probability."  # noqa: E501
                    ),
                },
            ),
        },
        {
            "id": "e2-data",
            "title": "Real LAr data: training and validation",
            "source": "old:04-split",
            "beats": old("04-split"),
        },
        {
            "id": "e2-checks",
            "title": "Three different checks, kept apart",
            "source": "old:05-checks",
            "beats": old("05-checks"),
        },
        {
            "id": "e2-result",
            "title": "Reading the result",
            "source": "edit:06-result",
            # audit: speak "about 95 percent"; the figure shows the exact 95.45% level
            "beats": edit(
                "06-result",
                replace={
                    1: B(
                        show("06-result", 1).replace(
                            "the model's 95-percent predictive range",
                            "the model's predictive range, about 95 percent,",
                        )
                    )
                },
            ),
        },
        {
            "id": "e2-uncertainty",
            "title": "What the uncertainty does, and doesn't, cover",
            "source": "edit:07-uncertainty",
            "beats": edit(
                "07-uncertainty",
                replace={
                    3: B(
                        "Each possible rate then predicts a spread of counts, from that binomial approximation."  # noqa: E501
                    ),
                    5: B(
                        "They cover 27 of the 32 observed voxels. At about ninety-five percent, you'd expect about thirty."  # noqa: E501
                    ),
                },
            ),
        },
        {
            "id": "e2-close",
            "title": "What the agent checked, and what this is not",
            "source": "edit:08-next",
            # first four accepted beats only (the synthetic 0.311 -> 0.290 beats are not selected) + audit sentence  # noqa: E501
            "beats": old("08-next")[:4]
            + [
                B("This checks our fixed development pilot."),
                B(
                    "Ann's completed benchmark outputs were not available, and our pilot settings also differ, so this is not "  # noqa: E501
                    "a reproduction of her full benchmark."  # noqa: E501
                ),
                B(
                    "Next, in episode three, we go back to the small example and read its saved results."  # noqa: E501
                ),
            ],
        },
    ],
}

# ----------------------------------------------------------------------------- episode 3
E3 = {
    "n": 3,
    "title": "Read the Results, Decide What to Try Next",
    "subtitle": "One saved run → one change → a fair comparison",
    "scenes": [
        {
            "id": "e3-cover",
            "title": "Episode 3: read the results, decide what to try next",
            "source": "new",
            "beats": [
                B("Episode three: read the results, and decide what to try next."),
                B("We inspect one saved run, change one thing, and compare fairly."),
            ],
        },
        {
            "id": "e3-baseline",
            "title": "What the baseline shows",
            "source": "e34:3.1 + audit",
            "beats": [
                B(
                    "Start from a saved run of the small example from episode one, where the true probability is known."  # noqa: E501
                ),
                B(
                    "The left panel is the truth. The middle panel is the network's estimate. "
                    "The right panel is their difference, the residual."
                ),
                B("Its grid error is 0.0105."),
                B("But the error has structure. Blue means the estimate is too low."),
                B(
                    "The strongest underestimates sit at negative theta, around minus 0.3. "
                    "At large theta and negative phi, it runs slightly high."
                ),
            ],
        },
        {
            "id": "e3-one-change",
            "title": "One question, one change",
            "source": "e34:3.2 + audit",
            "beats": [
                B(
                    "Is that pattern a property of the model, or of which training events it happened to see?"  # noqa: E501
                ),
                B(
                    "To ask that, change one thing only: the training sampling seed, which controls which "  # noqa: E501
                    "simulation trials and events training sees."  # noqa: E501
                ),
                B(
                    "Initialization, the evaluation grid, the Gaussian-process data sampling seed and the "  # noqa: E501
                    "next-point selection seed stay fixed."  # noqa: E501
                ),
                B(
                    "The fitted Gaussian process and its chosen points may still change, because the trained network changed."  # noqa: E501
                ),
                B(
                    "The proposal is saved as a file, with that one-line change and its reason. It runs nothing by itself."  # noqa: E501
                ),
            ],
        },
        {
            "id": "e3-trial",
            "title": "The follow-up run and a fair comparison",
            "source": "e34:3.3 + ledger",
            "beats": [
                B("The follow-up run trains again in a fresh folder. The baseline is untouched."),
                B(
                    "Before comparing, the tool checks that both runs share the same grid, configuration and source, "  # noqa: E501
                    "apart from the declared seed. Here they do."  # noqa: E501
                ),
            ],
        },
        {
            "id": "e3-outcome",
            "title": "What changed, and what it means",
            "source": "e34:3.4 + audit",
            "beats": [
                B("With seed one, the grid error is 0.0138, higher than 0.0105."),
                B(
                    "The residual map changes too. The follow-up run underestimates in two places, including near the peak."  # noqa: E501
                ),
                B("So training sampling alone moves this error noticeably."),
                B(
                    "This repeat has higher grid error. One seed pair cannot establish which approach is reliably better."  # noqa: E501
                ),
                B(
                    "It checks sensitivity to training sampling; it does not select a better architecture."  # noqa: E501
                ),
                B(
                    "Estimating typical seed-to-seed variation would need more seeds, declared in advance."  # noqa: E501
                ),
                B(
                    "This is synthetic, exploratory evidence on a known-truth grid. It's not a detector test."  # noqa: E501
                ),
                B("Next, in episode four: how you ask the agent for each of these steps."),
            ],
        },
    ],
}

# ----------------------------------------------------------------------------- episode 4
E4 = {
    "n": 4,
    "title": "Work with the Research Agent",
    "subtitle": "Recorded requests → supported skills → saved files",
    "scenes": [
        {
            "id": "e4-cover",
            "title": "Episode 4: work with the research agent",
            "source": "new",
            "beats": [
                B("Episode four: work with the research agent."),
                B(
                    "We replay a recorded session, then map what you can ask for, and who decides what."  # noqa: E501
                ),
            ],
        },
        {
            "id": "e4-ask",
            "title": "Open the project and ask",
            "source": "e34:4.1 + audit",
            "beats": [
                B(
                    "This episode shows a recorded session. The prompts were written for this demonstration, "  # noqa: E501
                    "and we show edited excerpts."  # noqa: E501
                ),
                B(
                    "We open the project in Claude Code and ask for the small example, with default settings and a fresh output folder."  # noqa: E501
                ),
                B("The agent follows run-study, the project's instructions for this operation."),
                B(
                    "It resolves the S1 default configuration and runs the project's own command. We don't have to remember flags.",  # noqa: E501
                    "It resolves the S one default configuration and runs the project's own command. We don't have to remember flags.",  # noqa: E501
                ),
                B("It saves an executed notebook and its plots, and points us to them."),
            ],
        },
        {
            "id": "e4-inspect",
            "title": "Inspect only",
            "source": "e34:4.2 + audit",
            "beats": [
                B("Next we ask only to inspect that run."),
                B(
                    "The agent uses the diagnose-study skill, which reads the saved result and launches nothing."  # noqa: E501
                ),
                B(
                    "It explains the grid error and the saved integrated predictive-variance trace from episode one."  # noqa: E501
                ),
                B(
                    "The saved integrated predictive variance fell; that does not establish better accuracy."  # noqa: E501
                ),
            ],
        },
        {
            "id": "e4-propose",
            "title": "Propose, but don't run",
            "source": "e34:4.3 + audit",
            "beats": [
                B("Then we ask for one proposal, without running it."),
                B(
                    "The agent quotes the residual pattern as its reason, and saves the proposal file."  # noqa: E501
                ),
                B(
                    "It records a fingerprint identifying the baseline file, the single change of training "  # noqa: E501
                    "sampling seed from zero to one, and why."  # noqa: E501
                ),
                B("Nothing has run yet."),
            ],
        },
        # turn 04 actually invoked execute-study-trial, then ran the compare command (s1_studies.py compare);  # noqa: E501
        # no separate compare-study-runs skill call occurred, so visuals must not depict one.
        {
            "id": "e4-authorize",
            "title": "One request, two steps",
            "source": "e34:4.4 + audit",
            "beats": [
                B("Finally, one request authorizes both the follow-up run and the comparison."),
                B(
                    "The agent runs the proposal in a new folder, then compares. It doesn't stop to ask again "  # noqa: E501
                    "between stages, because that one request already covered both."  # noqa: E501
                ),
                B(
                    "The result is the same higher-error repeat from episode three: compatible runs, and no claim "  # noqa: E501
                    "that either setting is reliably better."  # noqa: E501
                ),
            ],
        },
        {
            "id": "e4-capabilities",
            "title": "What you can ask the agent to do",
            "source": "e34:4.5 + audit",
            "beats": [
                B("Each skill is a set of instructions for one supported study operation."),
                B("They are independent: you can start at any one whose inputs exist."),
                B(
                    "Inspection reads existing results; execution writes new results to files you can open."  # noqa: E501
                ),
                B(
                    "In S1, one run command contains the whole CNP, Gaussian-process and IVR example; they are not separate skills.",  # noqa: E501
                    "In S one, one run command contains the whole C N P, Gaussian-process and I V R example; they are not separate skills.",  # noqa: E501
                ),
                B(
                    "For example, the proposal skill takes a saved S1 run, a seed and a reason, and returns a proposal "  # noqa: E501
                    "file with the baseline's fingerprint and the exact configuration change.",  # noqa: E501
                    "For example, the proposal skill takes a saved S one run, a seed and a reason, and returns a proposal "  # noqa: E501
                    "file with the baseline's fingerprint and the exact configuration change.",  # noqa: E501
                ),
                B("These are documented inputs and outputs; each command performs its own checks."),
                B(
                    "The operations are shared, but support depends on the application. Each application supplies "  # noqa: E501
                    "its defaults, commands and result readers."  # noqa: E501
                ),
                B(
                    "For S1, follow-ups change the training sampling seed.",
                    "For S one, follow-ups change the training sampling seed.",
                ),
                B(
                    "The synthetic liquid-argon study supports the documented MLP or a field model, which first turns the "  # noqa: E501
                    "voxel coordinates into sine and cosine features, plus bounded settings.",  # noqa: E501
                    "The synthetic liquid-argon study supports the documented M L P or a field model, which first turns the "  # noqa: E501
                    "voxel coordinates into sine and cosine features, plus bounded settings.",  # noqa: E501
                ),
                B("The real-data integration runs its fixed pilot or reads saved results."),
                B("The documentation lists the input and output fields for each skill."),
            ],
        },
        {
            "id": "e4-roles",
            "title": "Who decides what",
            "source": "e34:4.6",
            "beats": [
                B("So who decides what?"),
                B(
                    "You choose the physics question, the target, the data split, the resources, and what counts as a fair evaluation."  # noqa: E501
                ),
                B(
                    "The agent finds the supported command, runs it within the scope you set, checks the evidence, "  # noqa: E501
                    "and proposes a change with a reason."  # noqa: E501
                ),
                B(
                    "Whether that change is scientifically worth it is still your call. A command that succeeds is "  # noqa: E501
                    "not proof that the model is right."  # noqa: E501
                ),
            ],
        },
        {
            "id": "e4-start",
            "title": "Try it yourself",
            "source": "old:09-start",
            "beats": old("09-start"),
        },
    ],
}

EPISODES = [E1, E2, E3, E4]


from series_voice import profile_identity, request_key  # noqa: E402  (adopted calm profile)


def duration(path):
    import glob
    import os
    import shutil

    ffprobe = (
        shutil.which("ffprobe")
        or sorted(
            glob.glob(
                os.path.expanduser("~/.cache/rattler/cache/cached-envs-v0/ffmpeg-*/bin/ffprobe")
            )
        )[-1]
    )
    out = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return round(float(out), 3)


def build():
    from storage import project_dir

    new_cache = project_dir("media_root", "series-audio")  # new clips: scratch, never git
    seen, total_new_chars = {}, 0
    for ep in EPISODES:
        for sc in ep["scenes"]:
            text = " ".join(b["say"] or b["caption"] for b in sc["beats"])
            assert "  " not in text and text == text.strip()
            key = request_key(text)
            sc["clip"] = {
                "text": text,
                "characters": len(text),
                "request_sha256": key,
                "file": f"{key}.mp3",
            }
            if (OLD_CACHE / f"{key}.mp3").is_file():  # cannot happen under the calm profile
                raise SystemExit(f"{sc['id']}: unexpected historical clip for a series request")
            if (new_cache / f"{key}.mp3").is_file():
                sc["clip"].update(
                    status="cached",
                    location="media_root:series-audio",
                    duration_s=duration(new_cache / f"{key}.mp3"),
                )
            else:
                sc["clip"].update(status="missing", location="media_root:series-audio")
                if key not in seen:
                    total_new_chars += len(text)
            seen[key] = sc["id"]
    return total_new_chars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    new_chars = build()
    missing = {
        sc["clip"]["request_sha256"]: sc["id"]
        for ep in EPISODES
        for sc in ep["scenes"]
        if sc["clip"]["status"] == "missing"
    }
    from budget import reserved_usd
    from storage import project_dir

    historical = json.loads((OLD_CACHE / "cost-ledger.json").read_text())
    series_ledger = project_dir("media_root", "series-audio") / "cost-ledger.json"
    series = json.loads(series_ledger.read_text()) if series_ledger.is_file() else None
    reserved = reserved_usd(historical, series)
    budget = {
        "voice": profile_identity(),
        "series_ledger_attempts": len(series["attempts"]) if series else 0,
        "reserved_before_usd": round(reserved, 2),
        "new_requests": len(missing),
        "new_characters": new_chars,
        "reservation_per_request_usd": 0.20,
        "projected_reserved_usd": round(reserved + 0.20 * len(missing), 2),
        "authorized_total_usd": 20.0,
        "headroom_after_usd": round(20.0 - reserved - 0.20 * len(missing), 2),
        "note": "Dry run only; no request has been sent. Conservative reservations, not provider billing.",  # noqa: E501
    }
    doc = {
        "format": 1,
        "series": "RESUM_FLEX",
        "authored_by": "Claude Opus 5.5 (claude-opus-5-5), session 96fce23f-1de9-44f5-ade9-c40cfeb1428a",  # noqa: E501
        "rule": "One whole clip per scene; clip text = beats' say (or caption) joined by single spaces. "  # noqa: E501
        "Requests use the adopted calm series profile (all 27 clips new; the old brisk clips have a "  # noqa: E501
        "different request identity and are not reused); no estimated mid-clip cuts.",  # noqa: E501
        "voice_profile": profile_identity(),
        "budget": budget,
        "episodes": EPISODES,
    }
    # the scientific narration must be byte-identical to the previous manifest: only voice identity changes  # noqa: E501
    if MANIFEST.is_file():
        prev = json.loads(MANIFEST.read_text())
        pt = [
            (sc["id"], sc["clip"]["text"], [(b["caption"], b["say"]) for b in sc["beats"]])
            for ep in prev["episodes"]
            for sc in ep["scenes"]
        ]
        nt = [
            (sc["id"], sc["clip"]["text"], [(b["caption"], b["say"]) for b in sc["beats"]])
            for ep in EPISODES
            for sc in ep["scenes"]
        ]
        assert pt == nt, "narration text, captions or spoken variants changed"
        print(
            "narration texts, captions and spoken variants: byte-identical to the previous manifest"
        )
    if not args.check_only:
        MANIFEST.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        print("wrote", MANIFEST.relative_to(REPO))
    for ep in EPISODES:
        for sc in ep["scenes"]:
            c = sc["clip"]
            print(
                f"E{ep['n']} {sc['id']:18s} {c['status']:8s} {c['characters']:5d} ch  {c.get('duration_s', '')}"  # noqa: E501
            )
    print(json.dumps(budget, indent=1))


if __name__ == "__main__":
    main()
