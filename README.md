# Attention-as-Light: Four-Arm Multi-Turn Context Ablation

Author: Greg Levi

## Thesis

When a conversation pivots, or fills up with unverified noise, does it help to throw away the raw transcript and pass forward only a curated state packet? Does it help to force a structured checkpoint schema with a code-level stopping gate?

This benchmark tests that question on 16 short multi-turn tasks. It compares a plain full-history control against three context-steering strategies: flushing the history, adding a structured barrier while keeping the history, and combining both.

In the recorded runs, the plain control won. It passed 16/16 and used the fewest tokens. None of the three steering arms beat it on accuracy or on tokens.

The Barrier-Heavy arm reported here is a strict-JSON rerun. In the original Barrier-Heavy run, 55 of 56 replies ignored the requested JSON schema. See the audit note below.

## The four arms

| Arm | History | Reply format | Carried state between turns | Stopping rule |
|---|---|---|---|---|
| `control` | Full accumulating history | Plain text | The transcript itself | Later turns are skipped only if the model emits `DONE` |
| `flush_heavy` | Raw history flushed | Plain text | Packet with the previous plain-text answer plus the current turn | Later turns are skipped only if the model emits `DONE` |
| `barrier_heavy` | Full accumulating history | JSON schema requested: `landing_point`, `sticky_facts`, `outgoing_vector`, `answer`, `status` | The transcript itself | Deterministic absorption gate |
| `combined` | Raw history flushed | Same JSON schema requested | Curved packet with model-authored `sticky_facts`, previous `landing_point`, and previous `outgoing_vector`, plus the current turn | Same absorption gate |

The absorption gate never reads the ground-truth answer. On category D, where the final answer is requested on turn 2, it stops after turn 2 if a usable answer is present. On categories A, B, and C, the final answer is requested on turn 4, so the gate cannot stop early.

Flush-Heavy carries the previous answer forward. Combined carries whatever the model chose to store in `sticky_facts` and does not automatically copy the previous answer. That difference is part of the implemented Combined arm.

Each arm has its own system prompt. The four prompts are in `run_ablation.py`.

## Tasks

`tasks.json` holds 16 tasks, each with 4 turns, in four categories of 4:

- **A. Pivot residue** (`A_pivot_residue`): a later turn cancels an earlier rule, rate, unit, or time zone, and the stale assumption must be dropped.
- **B. Waypoints** (`B_waypoints`): a chain of dependent calculations, where each turn builds on the previous result.
- **C. Sticky vs. slick** (`C_sticky_slick`): verified updates mixed with rumors and unverified chatter that must be ignored.
- **D. Early stop** (`D_early_stop`): the final answer is requested on turn 2, and turns 3 and 4 are optional material that should not change it.

## Grading

Grading is deterministic. There is no LLM judge. Only the answer from the last executed turn is graded.

- `number` checks: the answer is parsed as a number after removing `DONE`, `$`, and thousands separators. If the whole string is not a number, it passes only when exactly one number appears in it and that number equals the expected value. A reply containing two or more numbers fails.
- `exact` checks: the answer is compared case-insensitively after removing `DONE` and surrounding spaces and periods. Any other extra text fails.

For the strict-JSON Barrier-Heavy rerun, a reply must also pass schema validation (see below). A task with any schema-invalid turn is a schema failure and cannot pass, even if its final answer is correct.

## Recorded runs

- Model: `grok-4.20-0309-non-reasoning`
- Temperature: 0
- Max tokens per call: 800
- Passes: one per arm. Control and Combined come from one two-arm pass. Flush-Heavy and the original Barrier-Heavy were run once afterward, about two minutes later. The strict-JSON Barrier-Heavy rerun was run later the same day. Control, Combined, and Flush-Heavy were not rerun.
- Every recorded API call succeeded on its first attempt.

| Arm | Passed | Pass rate | Prompt tokens | Completion tokens | Total tokens | Mean tokens/task | Turns | Latency total / mean (ms) | Early stops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 16/16 | 100.0% | 23,076 | 102 | 23,178 | 1,448.62 | 56 | 26,269.3 / 1,641.83 | 4 |
| Flush-Heavy | 8/16 | 50.0% | 23,877 | 114 | 23,991 | 1,499.44 | 53 | 24,970.0 / 1,560.62 | 5 |
| Barrier-Heavy (strict JSON) | 4/16 | 25.0% | 33,024 | 1,437 | 34,461 | 2,153.81 | 60 | 36,160.2 / 2,260.01 | 2 |
| Combined | 12/16 | 75.0% | 35,508 | 4,785 | 40,293 | 2,518.31 | 56 | 45,107.8 / 2,819.24 | 4 |

Token totals are prompt plus completion tokens across executed turns.

Barrier-Heavy strict-JSON schema compliance: 60/60 turns returned valid JSON, but only 19/60 turns passed the strict 5-field schema. The other 41 turns returned a bare JSON number, which is valid JSON but not the required object. 12 of 16 tasks had at least one schema-invalid turn. All 60 turns finished with `finish_reason: stop`, so no reply was truncated.

If the schema requirement is ignored and only the content of the last reply is graded, the strict-JSON rerun scores 15/16. Its only wrong answer is B3 (501.25, expected 470). The official score under the strict rule is 4/16.

### Passes by category

| Category | Control | Flush-Heavy | Barrier-Heavy (strict JSON) | Combined |
|---|---:|---:|---:|---:|
| A. Pivot residue | 4/4 | 2/4 | 0/4 | 4/4 |
| B. Waypoints | 4/4 | 3/4 | 1/4 | 3/4 |
| C. Sticky vs. slick | 4/4 | 2/4 | 1/4 | 1/4 |
| D. Early stop | 4/4 | 1/4 | 2/4 | 4/4 |

### Per task

| Task | Expected | Control | Flush-Heavy | Barrier-Heavy (strict JSON) | Combined |
|---|---|---|---|---|---|
| A1 | 90 | pass 90 | fail 45 | fail, schema failure (last reply 90) | pass 90 |
| A2 | 228 | pass 228 | pass 228 | fail, schema failure (last reply 228) | pass 228 |
| A3 | 33 | pass 33 | pass 33 | fail, schema failure (last reply 33) | pass 33 |
| A4 | 08:45 | pass 08:45 | fail 08:45 ET | fail, schema failure on turn 2 (final answer 08:45) | pass 08:45 |
| B1 | 189 | pass 189 | pass 189 | fail, schema failure (last reply 189) | pass 189 |
| B2 | 510 | pass 510 | pass 510 | pass 510 | pass 510 |
| B3 | 470 | pass 470 | fail 540.375 (with working shown) | fail, schema failure (last reply 501.25) | fail 636.25 |
| B4 | 18 | pass 18 | pass 18 | fail, schema failure (last reply 18) | pass 18 |
| C1 | 30 | pass 30 | pass 30 | fail, schema failure (last reply 30) | fail 28 |
| C2 | 22 | pass 22 | fail 20, stopped at turn 1 | fail, schema failure (last reply 22) | fail 24 |
| C3 | Thursday | pass Thursday | pass Thursday | pass Thursday | pass Thursday |
| C4 | 93 | pass 93 | fail 5 | fail, schema failure (last reply 93) | fail 98 |
| D1 | 20 | pass 20, 2 turns | fail 11, 2 turns | pass 20, 2 turns | pass 20, 2 turns |
| D2 | 25 | pass 25, 2 turns | fail "10 and 15", 2 turns | fail, schema failure (last reply 25), 4 turns | pass 25, 2 turns |
| D3 | P1 | pass P1, 2 turns | fail high, 2 turns | pass P1, 2 turns | pass P1, 2 turns |
| D4 | 11 | pass 11, 2 turns | pass 11, 2 turns | fail, schema failure (last reply 11), 4 turns | pass 11, 2 turns |

"Schema failure" means at least one executed turn did not return the required JSON object. Where the last reply was a bare value, it is shown in parentheses for transparency. It was not used as the answer.

The raw per-turn outputs, packets, token counts, and latencies are in `results.json`. The original un-enforced Barrier-Heavy run is preserved there under `audit_history.barrier_heavy_un_enforced_original`.

## Audit note: original vs. strict-JSON Barrier-Heavy

**Original Barrier-Heavy run (un-enforced): 15/16.** No `response_format` was sent. The parser fell back to treating the raw reply as the answer when a reply was not JSON. 55 of the 56 replies were plain text, and only D1 turn 1 returned JSON. That 15/16 therefore measured full history plus a different system prompt plus the gate, not a structured barrier. Its totals were 27,855 tokens (27,681 prompt + 174 completion), 56 turns, and 27,522.9 ms latency. It missed only B2 (210, expected 510).

**Strict-JSON rerun: 4/16.** The rerun sent `"response_format": {"type": "json_object"}` and validated every reply against the 5-field schema, with no plain-text fallback. The model still returned a bare JSON number on 41 of 60 turns, so the requested JSON object format was not followed even with `response_format` set. Because a schema-invalid turn makes the task fail, 12 tasks failed on schema. On D2 and D4, the bare-number reply on turn 2 gave the gate no usable answer, so the run continued to turn 4 instead of stopping at turn 2. That is why the rerun executed 60 turns with 2 early stops, instead of 56 turns with 4.

The content of the replies was mostly correct: grading the last reply's content, ignoring schema, gives 15/16, the same count as the original run, but with a different miss (B3 instead of B2).

## Statistical comparison

Two-sided exact McNemar tests on paired task outcomes, using the strict-JSON Barrier-Heavy score:

| Comparison | Discordant tasks | p |
|---|---:|---:|
| Control (16/16) vs. Barrier-Heavy strict JSON (4/16) | 0 / 12 | 0.0005 |
| Combined (12/16) vs. Barrier-Heavy strict JSON (4/16) | 0 / 8 | 0.0078 |
| Flush-Heavy (8/16) vs. Barrier-Heavy strict JSON (4/16) | 2 / 6 | 0.2891 |
| Barrier-Heavy original (15/16) vs. Barrier-Heavy strict JSON (4/16) | 1 / 12 | 0.0034 |

Using content-only grading for the strict-JSON rerun (15/16): vs. Control p = 1.0, vs. Combined p = 0.25, vs. Flush-Heavy p = 0.0156, vs. original Barrier-Heavy p = 1.0.

Other comparisons from the original runs: Control vs. Flush-Heavy p = 0.0078, Control vs. Combined p = 0.125.

## Caveats found on audit

1. **The structured barrier was not followed, even when JSON output was requested.** In the original run, 55 of 56 Barrier-Heavy replies were plain text. In the strict-JSON rerun, 41 of 60 replies were bare JSON numbers rather than the required object. Combined, by contrast, returned valid JSON on all 56 of its calls in the original run.
2. **Under strict schema scoring, Barrier-Heavy hurt.** It scored 4/16 against Control's 16/16, used 34,461 tokens against 23,178 (+48.7%), and took 36,160.2 ms against 26,269.3 ms (+37.7%). Under content-only grading it scored 15/16, still below Control, and still cost more tokens and latency.
3. **The gate added no early stopping beyond the control.** In the original runs, Control, Barrier-Heavy, and Combined each ran 56 turns with 4 early stops, all on category D turn 2. The control stopped there by emitting `DONE` on its own. In the strict-JSON rerun, schema-invalid turn-2 replies on D2 and D4 prevented the gate from stopping.
4. **One Flush-Heavy failure is a format miss.** On A4, Flush-Heavy answered `08:45 ET`. The time is correct, but the task asked for HH:MM only. Under a grader that ignored a trailing time-zone suffix, Flush-Heavy would score 9/16. Every other Flush-Heavy failure is a wrong answer.
5. **The sample is small.** There are 16 tasks, one model, and one pass per arm, at temperature 0.
6. **The arms are not separated one factor at a time.** System prompts differ between arms, the two flush arms carry different state, and the schema arms add the gate. A difference between two arms cannot be attributed to a single mechanism.
7. **Latency is not strictly comparable.** The arms ran at different times.
8. **The tasks are short and clean.** Four turns, with no long or polluted context. These runs do not test whether flushing helps in long sessions.

## Reproduce

Requirements: Python 3.9 or newer. The runner uses only the standard library.

Offline check, with no API calls:

    python3 run_ablation.py --dry-run

The dry run validates `tasks.json`, builds the message payloads for all 16 tasks and 4 arms with a stub model, checks that `response_format` is set only for `barrier_heavy` and `combined`, runs grading, gate, and strict-schema self-tests, and regrades every row of the bundled `results.json`. It exits 0 on success.

Live run, which calls a paid API with your own key:

    export XAI_API_KEY=...        # or OPENAI_API_KEY=...
    python3 run_ablation.py --provider xai --model grok-4.20-0309-non-reasoning

Options:

- `--provider xai|openai`. If omitted, `xai` is used when `XAI_API_KEY` is set, otherwise `openai` when `OPENAI_API_KEY` is set.
- `--model NAME`. Required for `openai`. Defaults to `grok-4.20-0309-non-reasoning` for `xai`.
- `--base-url URL`. Any OpenAI-compatible chat-completions base URL.
- `--arms control,flush_heavy,barrier_heavy,combined`. Any subset.
- `--tasks PATH`. Defaults to `tasks.json` next to the script.
- `--output PATH`. Defaults to `results_rerun.json`, so the bundled `results.json` is not overwritten.
- `--dry-run`.

Keys are read from the environment and are never printed or written.

The current runner always enforces strict JSON on `barrier_heavy` and `combined`. A rerun of `combined` with it will therefore use strict schema validation, unlike the recorded Combined run. A rerun on a different model, or on the same model at a different time, can give different numbers. Report the model, the date, and the number of passes with any result.

## Falsify it

This result is one model, one pass per arm, and 16 short tasks. Please try to break it:

- Run it on other models, including reasoning models, and with several passes per arm.
- Add longer sessions, 20 turns or more, and contexts polluted with irrelevant earlier material, where flushing might start to pay off.
- Add harder pivot, waypoint, and noise tasks, and tasks where the final answer format is less strict.
- Enforce the full 5-field schema with provider-side structured outputs (JSON schema), not only `json_object`, and check whether the model then returns the object.
- Make Combined carry the previous answer as well as `sticky_facts`, to separate state loss from the flush itself.
- Relax or tighten the grader and report both scores.

Open an issue or a pull request with your raw outputs.

## Files

- `README.md`: this document
- `tasks.json`: the 16-task suite
- `run_ablation.py`: standalone runner for all four arms
- `results.json`: recorded outputs, including the strict-JSON Barrier-Heavy rerun and the original un-enforced Barrier-Heavy run under `audit_history`
- `requirements.txt`: dependencies (none beyond the standard library)
- `LICENSE`: MIT

## License

MIT. Copyright (c) 2026 Greg Levi.
