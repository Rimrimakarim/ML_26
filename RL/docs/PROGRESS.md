# Implementation progress

## Direct board interaction revision — 2026-12-12

Replaced the action-list client with direct bank-token selection, removable choice chips, explicit confirmation/cancel, inspectable market/reserve/noble cards, buy/reserve intentions, payment/discount previews and clickable blind decks. Unaffordable cards remain visible and selectable for planning; confirmation explains unmet rules rather than hiding choices. Excess-token returns use the actual owned-token controls. Phase changes guide the player to the relevant board area. A compact mobile heading and persistent draft tray keep the controls available.

The engine, action schema and checkpoints are unchanged. Three complete games (2/3/4 total players, one AI) passed through direct board clicks, including refresh/reconnect and mobile overflow checks. Nine focused interaction checks passed, including all 30 token mappings, no-submit cancellation, invalid mixture/gold protection, unaffordable inspection, reserve-to-purchase, blind reserve, real token return, and a UI-only noble fixture never submitted as a real game. Evidence: `results/interactive_board_{2,3,4}players/` and `results/interaction_review/`. Server/player-count regressions: 13 passed. A background startup option now preserves service availability after the launcher exits; it refuses occupied ports.

## Completion work — 2026-12-12

**Final status: complete for the user-agreed scope.** All 12 controlled runs and all five matched single-seed ablations finished, including 1,000 held-out games per run. All 48 tournament combinations finished (48,000 games). The final check verified 134 passing test cases, 40 beneficial-denial probes, all three selectable browser modes, actual token/noble supplies, exact compatibility with the original four-player replay observation, and bitwise equality between the serving policy weights and the final validation-selected policy. Durable evidence: `docs/qa_summary.json`.

Human evaluation is explicitly deferred by the user. The web remains available for 2–4 total players with exactly one AI. No competitive-strength or human-level claim follows from software completion. The final report, figures, numeric summaries and delivery archive capture actual results. The paragraphs below retain the development record, including earlier running states.

The original 5,000-game queue completed all four models and their 1,000-game held-out tests. Original validation-selected serving policy: M2 (`ddqn-per_seed42/best.pt`). Pilot mixed test fractional win rates M1/M2/M3/M4: 0.45% / 1.5% / 0.7% / 2%; competitive strength is still weak.

Added FastAPI/WebSocket authority, strict action/version/request-ID validation, seat credentials, per-room locks, independent redaction, AI inference loaded once, private lobby, reconnect/pause, frozen-model identification, anonymous logs and a responsive original HTML/CSS/JS client. AI failures pause and invalidate evaluation; there is no silent fallback.

User clarification: exactly **one AI**, and selectable **2, 3 or 4 total players**. The engine now implements corresponding colored token supplies (4/5/7), noble counts (3/4/5), active-seat rounds and rankings. Four-player seeded observations and training behavior remain compatible. The same 397 features pad missing opponent/noble slots with zeros; two/three-player model strength is unmeasured.

All three selectable modes completed browser-driven games with the actual selected checkpoint, desktop/mobile screenshots, no horizontal mobile overflow, no JavaScript errors and successful refresh/reconnect. Artifacts: `results/browser_review_{2,3,4}players/`. These are automated QA, not human evidence. Latest full test run at this stage: **132 passed**, with two upstream deprecation warnings. Later authoritative checks are recorded in the final QA artifact.

Added checksum-verified frozen historical training and held-out pools; sparse/potential rewards; fixed-dimension opponent-hidden observations; token/reserve/bonus diagnostics; T1–T6 tournament; 40 explicitly sourced blocking probes with controls and deterministic rollouts; hierarchical aggregate/plot/report generator; strict human-result filtering. Numeric audit independently matches all 90 cards and all ten nobles against digital references (`docs/data_audit.json`); no physical-photo audit is claimed.

Running completion studies: M1–M4 × seeds 42/43/44, nominal 100k learner decisions each, independent held-out tests; matched single-seed-45 dense/sparse/potential/opponent-hidden/population pilots; 48 frozen tournament combinations with 1,000 games each. Use `python -m experiments.progress` for current completion, and regenerate `python -m experiments.report` once all finish. The generated report labels intermediate results instead of claiming completion prematurely.

The user explicitly **deferred human evaluation**. It is not a blocker for this delivery. The GDD below remains the historical plan; the current agreed scope includes variable player counts and no required three-human demo.

---

The following entries are the historical implementation record. Their earlier "pending" and "running" statements are superseded by the completion section and generated report above.

Started 2026-12-03 using `/home/makarim/miniconda3/envs/collage/bin/python` (Python 3.11.16). The original GDD is preserved.

Implemented: engine and invariant checks; 90-card/10-noble numeric dataset; fixed 397/72 schemas; information hiding; return/noble subphases; fair final rounds; deterministic snapshots; four baseline policies; single-learner rewards; uniform/PER replay; n-step return construction; DDQN; training, resume, validation and evaluation commands; local human-versus-three-heuristics CLI.

## Checks completed

`python -m pytest -q`: **113 passed**. Includes every one of the 72 action mappings, purchases and payment, token conservation, full seeded random and heuristic games, reserve information hiding, noble choice, all first-seat/final-round combinations, n-step arithmetic and flushes, PER sampling/wraparound/weights, masked Double DQN targets, checkpoint inference, and exact PER+n-step episode-boundary resume (identical final model weights). Python compilation also passed.

M1 smoke command is reproduced in README. Artifacts: `checkpoints/smoke_m1/{config.json,training.csv,validation.jsonl,summary.json,last.pt,best.pt}`. Both checkpoints include replay. These generated files are kept locally and ignored by Git.

| M1 execution check | Measured value |
|---|---:|
| Completed training games | 100 |
| Learner decisions / replay items | 4,785 |
| Optimizer updates | 1,165 |
| Mean finite training loss | 0.004416 |
| Training game truncation rate | 0% |
| Whole invocation, including validation | 9.41 seconds |
| Training loop, including warmup and invariant checks | 8.70 seconds |
| Fixed-seed mixed validation | 1 win / 20 games |

This is an initial execution smoke, not a post-warmup benchmark or a model-comparison study. Do not extrapolate these timings to mature GPU or population training.

A separate M4 integration smoke completed 12 games using PER and n=3, with 581 decisions, 137 optimizer updates, finite mean loss 0.011445 and zero truncations. Artifacts: `checkpoints/smoke_m4/`. The two smoke runs have different budgets; their metrics are not an algorithm comparison.

## Held-out smoke evaluation

Frozen M1 and random baseline were separately evaluated against mixed opponents on 100 games each, using seed groups starting at 2,000,000 and 25 games in each seat. These seeds were not used for validation. Raw match records and summaries: `results/smoke_m1_test.json` and `results/random_test.json`.

| Metric | M1 after 100 training games | Random |
|---|---:|---:|
| Fractional / unique win rate | 3% / 3% | 2% / 2% |
| 95% cluster bootstrap interval, fractional wins | 0–8% | 0–5% |
| Mean rank | 2.86 | 3.45 |
| Mean prestige | 7.04 | 3.43 |
| Mean score gap to best opponent | -9.24 | -13.06 |
| Truncation rate | 0% | 0% |
| Measured inference p95 | 0.430 ms | 0.045 ms |

Evaluation processes ran concurrently with a short M4 smoke on the same CPU; latency is a local measurement under that workload. These results do not establish a meaningful win-rate improvement, strong play, or human-level performance. The checkpoint is a working training artifact and remains weak against the heuristics.

## Main training runner

Added `python -m experiments.train_all` for sequential M1–M4 runs with identical shared settings, automatic checkpoint resume, completed-run skipping, separate held-out tests, and comparison/validation-selection files. New checkpoints save replay in `last.pt`; `best.pt` omits replay. Default save interval is 100 games; Ctrl+C or the queue's `--stop` request completes the active training episode and saves. Crash recovery trims logs newer than the saved checkpoint. Queue writes are protected by a file lock.

Tests now pass **115 cases**, including signal-handler restoration, recovery of logs newer than a checkpoint, identical resumed weights, and shared model command settings. A separate two-episode integration queue completed training and final evaluation for all four models under `/tmp/splendor_all_models_queue_check/`; these capped smoke matches are execution checks only.

Started a fresh main queue: 5,000 games × four models, seed 42, dense rewards, mixed heuristic opponents, CPU, replay 100k, batch 128, warmup 2,000, validation 100 games every 500 episodes and held-out test 1,000 games per model. Location: `checkpoints/all_models_5k/`. Current state is in `suite.json`; the queue is not reported as completed here. See [TRAINING.md](TRAINING.md) for controls.

Verified the live queue's stop/resume path: stop saved M1 after episode 605 with 27,752 decisions and 6,439 optimizer updates. Resuming the same command continued past episode 866 with contiguous CSV episode IDs and no duplicates. Training remains active in a persistent command session; the per-model logs and `--status` report live progress.

Pending: main training results, independent repeated-seed comparisons, independent physical noble-data audit, historical opponent population, potential-based rewards and observation ablations, strategy metrics/counterfactual tests, training plots, web server/client and human demo.
