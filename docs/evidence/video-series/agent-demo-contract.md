# Actual agent demonstration contract

## Claim boundary

The final episode must distinguish a recorded user/agent interaction from an illustrative
prompt. A fabricated chat transcript, composited terminal output or an unexecuted command
cannot be described as an actual host run. Editorial shortening is allowed only with a clear
label and preservation of the source transcript and command/result mapping.

The demonstration will use the public general or synthetic example. Collaborator raw data,
credentials and private filesystem paths are unnecessary and must not appear in the video.
The exact runnable example is still to be selected by the coordinating agent.

## Capture sequence

1. Open the actual project checkout in the selected coding-agent host. Record its identity,
   model, source revision and the relevant existing user authorization.
2. Send a real user request for the supported example and its plots. Record the exact prompt.
3. Capture the host's actual skill/config selection and public command, without inventing
   invisible reasoning. The agent may use the project's defaults rather than ask the user
   to remember environment flags.
4. Run the command in a fresh output directory. Save exit status, output paths, summary and
   plots. The movie should show the meaningful action/result, not a wall of terminal text.
5. Ask a real follow-up that explicitly requests inspection only. Record the response and
   verify that no training or missing measurement was launched to answer it.
6. Inspect the plot and explain the measured result and its limitations. Missing evidence
   remains missing; do not manufacture a diagnosis from an attractive residual pattern.
7. Demonstrate either a proposal-only request or an authorized execution using the applicable
   saved proposal. Use actual supported commands and show the resulting artifact. If this
   step is not run, present it as an example request rather than an actual result.

## Human and agent responsibilities

| Human scientific decisions | Agent work within the authorized request |
| --- | --- |
| Define the physics question and useful prediction target | Resolve the supported example, config and commands |
| Decide what validation, data separation and exposure are appropriate | Check and preserve the declared split, scoring and recorded provenance |
| Set practical resource limits and scope | Execute bounded work, diagnose failures and report missing evidence |
| Judge whether a model or proposed change is scientifically useful | Summarize plots, compare compatible runs and propose a concrete change with rationale |
| Authorize the desired level of work, from one operation to a complete supported loop | Follow that scope without inventing a fresh approval requirement at every stage |

Suggestions are not a guarantee of scientific validity. A successful command is not evidence
that the model is accurate. The user can ask for an inspection, a proposal, one trial, or a
supported multi-step workflow; the video must not imply mandatory manual confirmation after
every operation when the user already authorized the whole sequence.

## Required saved evidence

- Exact user prompts and actual host responses, with a clearly marked shortened transcript.
- Actual tool/command trace, exit codes, source revision and output-relative artifact paths.
- The selected config and applicable skill identifiers.
- Real plots and numeric summaries; no substituted or favorable-only result.
- A record that the inspection-only follow-up launched no new scientific run.
- Narrative mapping: each on-screen action/result points to its real captured evidence.

## Proposed bounded recording session

Use a fresh isolated checkout of the reviewed source and fresh outputs. Use the actual
Claude Code CLI with `claude-opus-5-5`, a new session ID, JSON tool/response recording and
only the required local Read/Bash capabilities. Reuse that host session across four real
requests so the recording shows cooperation rather than unrelated canned examples.
This is a demonstration user, not a claim that the project's owner typed these prompts.
All demonstration source and generated synthetic evidence are public/non-collaborator data.
Do not transmit credentials, unrelated files, raw collaborator arrays or private logs.

### Turn 1 — run

Actual proposed prompt:

> Run the complete general minimal example in this checkout, using the default configuration
> and a fresh output directory `outputs/video-demo/baseline`. Explain what the CNP, MFGP and
> IVR stages produced, and point me to the plots. Do not change source code or launch any
> additional scientific run.

Expected supported command (the host must actually resolve and call it):

```bash
pixi run demo --output-dir outputs/video-demo/baseline
```

### Turn 2 — inspect without running

> Inspect that saved run only. Explain the analytical-grid reconstruction error and what
> the IVR uncertainty trace does and does not establish. Do not train, acquire new points,
> install packages, or fill in missing measurements.

Supported read-only operation:

```bash
python3 scripts/s1_studies.py diagnose outputs/video-demo/baseline
```

Record actual tool calls and verify no `pixi run demo`, fitting or acquisition command
appears in this turn. The full default notebook may include its own coverage diagnostic;
that diagnostic must not be used to select the following proposal.

### Turn 3 — proposal only

> Propose one CNP training sampling-seed repeat using the saved analytical-grid evidence.
> Keep the grid, GP data and IVR settings fixed. Save the proposal, but do not execute it.
> Do not use final-test coverage to choose the follow-up.

Supported proposal shape (the agent supplies its actual rationale and seed):

```bash
python3 scripts/s1_studies.py propose outputs/video-demo/baseline --seed 1 \
  --rationale 'Check sensitivity of analytical-grid error to CNP training sampling; one repeat cannot establish robustness.' \
  --output outputs/video-demo/sampling-seed-proposal.json
```

The quoted rationale is a planned example, not the future agent's recorded answer. The final
movie must use whatever valid proposal was actually saved, including its exact config diff.

### Turn 4 — execute and compare

> Run the saved proposal in `outputs/video-demo/trial`, then compare it with the baseline.
> Explain the measured difference and the limits of this one repeat. You may carry out both
> execution and comparison without asking me to approve each internal stage.

Supported commands:

```bash
pixi run demo --proposal outputs/video-demo/sampling-seed-proposal.json \
  --output-dir outputs/video-demo/trial
python3 scripts/s1_studies.py compare outputs/video-demo/baseline outputs/video-demo/trial
```

The analytical-grid comparison reports a difference with no scientific winner. The seed
repeat changes CNP training sampling, not initialization or simulation-design acquisition.
Capture the actual result even if it is worse or nearly unchanged. Keep training output and
comparison evidence; do not substitute a historical better result.
