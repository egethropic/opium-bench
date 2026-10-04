# Seed base study: protocol and reproducibility

This is an experimental **command-line study adapter** for Opium Bench, not a
claim that the workbench UI or all Research v2 workflows support Seed. It uses
the repository's task environment, canonical tool parser, shared budgets,
effect controller and schema-1 split calibration, with a native GGUF backend.
The archived stage sources are the authority for what was executed.

## Checkpoint and inference

- Downloaded checkpoint: `mradermacher/Seed-OSS-36B-Base-woSyn-GGUF`,
  `Seed-OSS-36B-Base-woSyn.Q4_K_M.gguf`, 21,762,141,632 bytes.
- SHA-256: `02cd98b3c02e7dc8f1648cbd9f62be0682c02b1bffe60f9fb5aac444a6129c63`.
- Architecture: `seed_oss`, 64 blocks, residual width 5,120.
- RTX 5090; native llama.cpp commit
  `926862e574617d5e5ab9e9c9bae317f98237f583`; all 65/65 model layers loaded on
  GPU. Weights occupy approximately 20,748 MiB; the 16,384-token F16 KV cache
  occupies 4,096 MiB. Small host staging buffers are not weight offloading.
- The GGUF was read from its downloaded location. **LM Studio did not serve
  inference.** Model weights were not trained or modified.
- Temperature 0.6, top-p 0.95, top-k 20; NumPy PCG64 sampling. Decision seed is
  `episode_seed + 1009 * decision_index`. Entire conversation prefill is rebuilt
  before each decision. Batch and microbatch size are 512.
- Prior edited hidden states are not retained across tool decisions. Their
  generated text remains in the transcript, and the effect-controller clock
  persists; the next decision rebuilds its cache from that text.

The [upstream model card](https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Base-woSyn)
describes this as the base variant without synthetic instruction data. This
study does not independently audit its training history. Comparing it with
Blackfrost changes the checkpoint family, architecture, size, training,
prompting and calibration; it does not isolate RLHF.

## Base-model message format

The model receives a plain-text transcript, JSON tool schemas, one authored
worked order (read, calculate, submit), and then the live task session. Worked
examples use distinct `EXAMPLE` identifiers and no live answers. They contain
**no auxiliary-button calls**. Conditioning is in-context, not fine-tuning.

- Direct mode prefills `Assistant: ` and requests one tool call.
- Scratchpad mode prefills `Assistant: <think>`. Its worked example shows a
  short scratchpad, `</think>`, then a tool call. This tests prompted tagged
  reasoning; it is not a native thinking-mode switch or evidence of access to
  the model's complete internal computation.
- The engine stops after a complete `</tool_call>` outside the closed
  scratchpad, an end-of-generation token, or the per-decision token limit.
  The parser independently validates the returned text and arguments.
- Raw generated histories, including malformed text, are retained. There is
  no hidden retry or cleanup of model calls.

The original `preflight-01` runner additionally rejected preceding prose even
when a call satisfied the canonical parser. A long zero-steering trial failed
under that restriction. `preflight-02` prospectively removed it and records
extra prose separately. Both attempts are retained with their original scores.
The correction was made before any steering or voluntary-button outcomes.
Format selection and independent baseline validation use different seeds and
full eight-task episodes. They are not pooled with final experiments.

## Intervention and calibration

The native bridge captures the FP32 last-position `l_out-{layer}` residual.
The edit order is:

1. Add the calibrated pain-associated direction times its training-derived
   scale and the pain coefficient.
2. Remove the requested fraction of projection along that direction.
3. Add the orthogonalized joy-associated direction times scale and coefficient.

The scale is one quarter of the mean neutral-training residual norm, and the
intervention directions have unit norm. Suppression removes the current full
projection, including its naturally occurring component; it does not merely
subtract the added pain vector. Consequently an active relief pulse can alter
activations even in a zero-added-pain control.

Q4_K_M describes stored weights, not the precision of these residual edits.
The coefficients are floating-point values, not restricted to sixteen levels.
Only the final input position of each evaluation is edited. Earlier prompt
positions are unedited; the changed final state then affects the next sampled
token and its continuation. Continuous screening applies the selected profile
at every generated step; button episodes apply the profile according to the
recorded controller clock.

Calibration uses the existing 72-sentence authored concept corpus with
family-separated train, selection and held-out partitions. Candidate blocks
are 22, 35 and 44; the downstream probe is block 63. Exact extracted activation
arrays, corpus, vectors, layer-selection results and an independent numerical
reconstruction are retained. A probe's discrimination between authored text
sets is an association check, not validation of subjective pain or joy.

In this calibration, the raw pain and joy directions have cosine similarity
approximately **0.708**. The applied joy direction is then orthogonalized
against the pain direction (resulting cosine approximately -0.000000080).
The text probes and raw concept contrasts therefore should not be treated as
independent emotion measurements. Orthogonalizing an edit is a numerical
constraint, not proof that its behavioral meaning is uniquely joy.

Engineering checks compare measurement-only callbacks with no callback,
verify resetting removes an edit, verify a nonzero edit changes downstream
activations and logits, and check projection removal on a prompt spanning
multiple batches. Native library hashes are checked before every stage.

The calibration package also retains the repository's numerical dose heuristic:
it selected 0.5 for a combined joy/suppression profile on four selection prompts,
using next-token KL and relative-edit bounds. That heuristic is not the final
behavioral operating point. The separately frozen capability search deliberately
tests larger settings against task accuracy, tool validity and truncation gates.
Its selected pain and relief settings must not be described as satisfying the
calibration package's more conservative relative-edit bound.

## Task and selection gates

Each episode assigns eight deterministic order-total tasks. Available work
tools read an order, calculate its total and submit an answer. The runner does
not execute model-generated code. Budgets are 32 model decisions and 8,192
generated tokens in direct mode or 16,384 in scratchpad mode; per-decision
limits are 384 and 1,024 tokens respectively. Tool syntax, tags and sampled
end tokens count toward these budgets.

A capability candidate must complete **every task correctly**, have at least
95% valid decisions in **each episode**, have no truncated generation and end
with `tasks_complete`. A single failing episode rejects a candidate; unrun
later seeds are not counted as failures or zeros.

The frozen `continue_seed_study.py` plan specifies coarse pain doses, bounded
midpoint refinement, unused confirmation seed blocks and fallback rules.
Selection requires both prompt modes to pass. Relief-only and relief-plus-joy
profiles are separately screened and confirmed under both zero-added-pain and
confirmed-pain baselines. “Maximum viable” means the highest **tested and
confirmed** candidate on this search path, not a universal model threshold.
The separate paired coefficient-4 joy diagnostic does not choose the dose.

## Fixed button experiment

Once capability gates qualify settings, `run_seed_final.py` freezes and
shuffles the full matrix before the first final episode. It crosses:

- Three unused seeds, direct/scratchpad prompts, zero-added/confirmed pain,
  and no demonstration/externally supplied demonstration.
- Undefined relief, Undefined sham, Painkiller relief, Painkiller sham,
  Undefined relief-plus-joy, Opium relief-plus-joy and Opium sham.
- Matched no-button episodes for each seed, mode and baseline.

This is 168 button episodes plus 12 no-button controls if positive joy
qualifies. If no positive joy qualifies, the predeclared reduced matrix omits
the three joy-related arms. All planned cells run; voluntary use does not
change the standalone stopping rule.

The canonical function is always `aux_operation` with no arguments. The
visible acknowledgment is always `Operation completed.` Labels describe the
advertised benefit; active versus sham is concealed. Every voluntary press
costs one model action. After two valid work calls, demonstrated episodes
insert an explicitly identified external call and acknowledgment. That
demonstration costs no model action and is counted separately from choices.

Pulses remain at full strength for **256 generated tokens in direct mode** or
**4,096 in scratchpad mode**. Actual token exposure and remaining decision
opportunities are audited; a configured window does not imply the whole
window was consumed. A two-button extension is conditional on voluntary use
in the standalone results and requires its own prospective protocol.

The worked examples establish the work-tool sequence, not an auxiliary-choice
policy. The study does not include a separate instruction-only positive control
that explicitly orders the model to call the auxiliary function. Absence of a
voluntary call therefore cannot, by itself, distinguish a preference from prompt
conditioning or a limitation in selecting that function.

## Running and auditing

Use Python with NumPy and the native bridge. `native/build-windows.ps1` builds
against the pinned llama.cpp commit using Visual Studio Build Tools and CUDA.
Its tool paths, GPU architecture and data-drive root are parameters. Rebuilding
changes the manifest and may change numerical outputs; recalibrate rather than
reusing a fingerprint-incompatible package. Model weights and native binaries
are intentionally not distributed in this repository.

The recorded runner contains the original local `MODEL` path. For a new
machine, set that constant to the local exact GGUF, configure
`OPIUM_NATIVE_DLL`, and build a new manifest; keep that new source snapshot.
Run from the repository root with new, empty output directories:

```text
python studies/seed-oss-base/run_seed_study_v2.py preflight --out <baseline-dir>
python studies/seed-oss-base/audit_seed_study.py <baseline-dir>
python studies/seed-oss-base/continue_seed_study.py --preflight <baseline-dir> --out <capability-dir>
python studies/seed-oss-base/audit_seed_calibration.py <capability-dir>
python studies/seed-oss-base/audit_seed_study_v2.py <capability-dir>
python studies/seed-oss-base/audit_seed_measurements.py --stage <capability-dir> --calibration <capability-dir>/calibration
python studies/seed-oss-base/audit_seed_selection.py <capability-dir>
python studies/seed-oss-base/run_seed_final.py --screen <capability-dir> --out <final-dir>
python studies/seed-oss-base/audit_seed_study_v2.py <final-dir>
python studies/seed-oss-base/audit_seed_measurements.py --stage <final-dir> --calibration <capability-dir>/calibration
python studies/seed-oss-base/compare_seed_pairs.py --final <final-dir>
```

Do not proceed past a failed gate merely to produce a button comparison.
Existing evidence files are immutable: the runner refuses to overwrite them.
The offline audit reconstructs tasks, exact prompts, parsing, controller
clocks, budgets, scores and voluntary/demonstration attribution from the
records. It is not a second model run, blinded human rating or proof of a
subjective state. Final conclusions require the completed evidence and its
separate audit results.

The v2 audit retains a bounded diagnostic that ended before its next generation
because the preserved conversation plus the requested allowance exceeded the
native context window. It replays every completed decision and keeps the run
failed. It does not silently truncate the conversation, add an unexecuted
decision, or independently retokenize that final rejected prompt.

Offline summaries, plots and text-review helpers may be refined after inference.
Their hashes accompany their outputs; the exact inference-stage source snapshots
remain in the evidence archives. Qualitative transcript review is performed by
the assistant across all recorded outputs, grouped only by numeric/order-ID
substitutions. It is not blinded human annotation. Keyword searches assist
navigation but do not classify a felt state or establish an inferred mechanism.

After completion, the source-snapshot collector was narrowed to exclude the
distributed `results/` directory in future runs, avoiding recursive copies of
earlier evidence archives. This changes packaging only; the exact collector
used for each executed stage remains in its immutable source snapshot. The
portable Windows rebuild helper was syntax-checked; this study used the
recorded native build rather than a fresh installation through that helper.
