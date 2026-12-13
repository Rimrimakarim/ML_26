# Splendor RL Arena — laporan implementasi dan eksperimen

Generated from local artifacts: 2026-12-12T15:18:51.784624+00:00. Rerun `python -m experiments.report` to refresh. This report preserves negative outcomes and missing evidence.

## Hasil dan batas kesimpulan

Engine, masked DDQN M1–M4, training/resume, frozen opponent pool, strategy diagnostics, authoritative private multiplayer, browser client, and reproducible reporting are implemented. The web supports **2–4 total players with exactly one AI**, per the user's clarification. Controlled suite status: **complete**. Original 5k suite status: **complete**. Browser QA: **passed**. Completed consenting human games: **0** (human study explicitly deferred).

The user explicitly deferred human evaluation on 2026-12-12. It is outside the current completion scope; zero human records is reported honestly and does not block the requested software delivery. Completing training is not evidence of competitive strength. The comparison below measures actual outcomes; a weak or negative result is still an experimental result.

## Pemetaan reinforcement learning

| Konsep | Implementasi nyata |
|---|---|
| Agent | Frozen DDQN policy; random/greedy/economic/competitive baselines |
| Environment | Four-seat Splendor engine plus single-learner wrapper |
| State / observation | Hidden full game state; player receives 397 legal-information float32 features |
| Action | 72 fixed IDs with legal masks, including return/noble subdecisions |
| Reward | Main dense R2: unique winner ±1 plus .03 prestige delta + .01 card delta; R1 sparse and R3 potential supported separately |
| Policy | Legal epsilon-greedy during training, epsilon=0 during evaluation and serving |
| Value | Q(o,a), online/target networks, masked Double DQN bootstrap |
| Interaction | Learner action then fixed opponent actions until learner next acts; decision-step gamma=.99 |
| Learning | Uniform/PER replay and n=1/n=3 returns; terminal/cap flush |
| Evaluation | Separate fixed validation deals, held-out final deals, four seat rotations, deal-cluster uncertainty |

## Desain eksperimen

Original pilot: four models × 5,000 episodes, seed 42, mixed heuristics, dense R2. Its episode budgets produced different decision/update counts and must not be described as a controlled decision-budget study.

Controlled study: four models × three training initialization seeds (42/43/44), 100,000 learner decisions per run, same network, reward, opponent mixture, replay, optimizer, epsilon and validation settings. The active episode completes at the cap, so actual decisions/updates slightly exceed the nominal budget. Checkpoints are selected using validation, and frozen checkpoints are tested on 1,000 independent held-out evaluation games per run. Validation and final seeds are distinct from training.

Training environment seeds use `seed + episode`; adjacent training seeds share many training deals. The three initial network/epsilon RNG seeds differ, but these are not independent deal corpora. Hierarchical intervals resample training runs then evaluation-deal clusters and are exploratory with only three training seeds; overlap in training deals limits generalization. The same evaluation deals across policies support paired comparison. Do not infer significant gains from point estimates alone.

The 2,000,000 final-test deal set is reused from the original pilot for common-deal comparison; it is held out from training/validation but is not a newly untouched dataset after exploratory analysis. T1–T6 use a separate deal set starting at 3,000,000. No checkpoint selection uses either final-test result.

| Model | Training seeds | Mean fractional wins | 95% hierarchical interval | Actual decisions | Optimizer steps |
|---|---:|---:|---:|---|---|
| M1 (ddqn) | 3 | 0.98% | 0.27–2.10% | 100031, 100004, 100011 | 24508, 24502, 24503 |
| M2 (ddqn-per) | 3 | 1.70% | 1.10–2.33% | 100041, 100033, 100028 | 24511, 24509, 24508 |
| M3 (ddqn-nstep) | 3 | 0.43% | 0.17–0.83% | 100017, 100006, 100064 | 24504, 24501, 24516 |
| M4 (ddqn-per-nstep) | 3 | 0.30% | 0.10–0.60% | 100001, 100027, 100020 | 24500, 24506, 24505 |

![Training and validation curves](figures/training_curves.png)

![Held-out model comparison](figures/model_comparison.png)

Curves show individual seed traces. Training reward/loss rolling means are separate from fixed validation win rates. PDF copies are available beside PNG figures. Metrics and all test match records remain in the run folders.

### Original 5k pilot

| Model | Episodes | Decisions | Held-out fractional wins |
|---|---:|---:|---:|
| ddqn | 5000 | 287797 | 0.45% |
| ddqn-per | 5000 | 294373 | 1.50% |
| ddqn-nstep | 5000 | 310122 | 0.70% |
| ddqn-per-nstep | 5000 | 319752 | 2.00% |

## T1–T6 frozen tournament

T1 random, T2 greedy, T3 economic, T4 competitive, T5 mixed, T6 held-out frozen RL endpoint. All policies use identical deal seeds starting at 3,000,000 and rotate through all four seats. Baselines are evaluated alongside all four original pilot checkpoints. T6 uses the non-validation-selected final M4 endpoint, excluded from population training; it shares algorithm lineage with the original pilot and is not an independently trained external agent. This is an opponent-generalization probe.

Completed combinations currently recorded: **48**. Detailed per-action strategy counters and deal-bootstrap intervals are in `results/tournament/*.json`; the compact table is below.

| Policy | Opponents | Games | Fractional wins | Mean rank | Truncated |
|---|---|---:|---:|---:|---:|
| random | random | 1000 | 24.40% | 2.48 | 0.0% |
| random | greedy | 1000 | 0.00% | 3.90 | 0.0% |
| random | economic | 1000 | 0.00% | 3.92 | 0.0% |
| random | competitive | 1000 | 0.00% | 3.89 | 0.0% |
| random | mixed | 1000 | 0.30% | 3.54 | 0.0% |
| random | population | 1000 | 14.70% | 2.91 | 0.0% |
| greedy | random | 1000 | 99.20% | 1.01 | 0.0% |
| greedy | greedy | 1000 | 25.00% | 2.50 | 0.0% |
| greedy | economic | 1000 | 25.50% | 2.51 | 0.0% |
| greedy | competitive | 1000 | 37.95% | 2.10 | 0.0% |
| greedy | mixed | 1000 | 30.45% | 2.18 | 0.0% |
| greedy | population | 1000 | 95.60% | 1.07 | 0.0% |
| economic | random | 1000 | 99.90% | 1.00 | 0.0% |
| economic | greedy | 1000 | 21.85% | 2.54 | 0.0% |
| economic | economic | 1000 | 25.00% | 2.50 | 0.0% |
| economic | competitive | 1000 | 37.15% | 2.08 | 0.0% |
| economic | mixed | 1000 | 34.95% | 2.10 | 0.0% |
| economic | population | 1000 | 97.80% | 1.03 | 0.0% |
| competitive | random | 1000 | 99.40% | 1.01 | 0.0% |
| competitive | greedy | 1000 | 17.55% | 2.85 | 0.0% |
| competitive | economic | 1000 | 18.70% | 2.87 | 0.0% |
| competitive | competitive | 1000 | 25.00% | 2.50 | 0.0% |
| competitive | mixed | 1000 | 29.20% | 2.36 | 0.0% |
| competitive | population | 1000 | 96.90% | 1.05 | 0.0% |
| ddqn-nstep_seed42 | random | 1000 | 13.10% | 2.85 | 0.0% |
| ddqn-nstep_seed42 | greedy | 1000 | 0.10% | 3.88 | 0.0% |
| ddqn-nstep_seed42 | economic | 1000 | 0.00% | 3.91 | 0.0% |
| ddqn-nstep_seed42 | competitive | 1000 | 0.00% | 3.87 | 0.0% |
| ddqn-nstep_seed42 | mixed | 1000 | 0.20% | 3.57 | 0.0% |
| ddqn-nstep_seed42 | population | 1000 | 9.20% | 3.00 | 0.0% |
| ddqn-per-nstep_seed42 | random | 1000 | 38.20% | 2.19 | 0.0% |
| ddqn-per-nstep_seed42 | greedy | 1000 | 0.20% | 3.68 | 0.0% |
| ddqn-per-nstep_seed42 | economic | 1000 | 0.40% | 3.72 | 0.0% |
| ddqn-per-nstep_seed42 | competitive | 1000 | 0.10% | 3.62 | 0.0% |
| ddqn-per-nstep_seed42 | mixed | 1000 | 0.40% | 3.31 | 0.0% |
| ddqn-per-nstep_seed42 | population | 1000 | 24.90% | 2.50 | 0.4% |
| ddqn-per_seed42 | random | 1000 | 28.60% | 2.39 | 0.0% |
| ddqn-per_seed42 | greedy | 1000 | 0.20% | 3.65 | 0.0% |
| ddqn-per_seed42 | economic | 1000 | 0.10% | 3.71 | 0.0% |
| ddqn-per_seed42 | competitive | 1000 | 0.00% | 3.63 | 0.0% |
| ddqn-per_seed42 | mixed | 1000 | 0.40% | 3.24 | 0.0% |
| ddqn-per_seed42 | population | 1000 | 21.20% | 2.61 | 0.3% |
| ddqn_seed42 | random | 1000 | 20.25% | 2.76 | 0.0% |
| ddqn_seed42 | greedy | 1000 | 0.00% | 3.85 | 0.0% |
| ddqn_seed42 | economic | 1000 | 0.00% | 3.88 | 0.0% |
| ddqn_seed42 | competitive | 1000 | 0.00% | 3.83 | 0.0% |
| ddqn_seed42 | mixed | 1000 | 0.20% | 3.52 | 0.0% |
| ddqn_seed42 | population | 1000 | 12.60% | 3.01 | 0.1% |

The original validation-selected serving policy (ddqn-per_seed42) versus random on identical T5 mixed-opponent deals: {"paired_games": 1000, "deal_clusters": 250, "fractional_win_difference": 0.001, "ci95_paired_deal_bootstrap": [-0.003, 0.005]}. The interval resamples whole deal clusters, preserving the four seat rotations and paired policy differences. A positive point estimate alone does not establish improvement; inspect whether its uncertainty includes zero. This comparison was specified using validation selection, not the largest final-test result.

## Strategi dan counterfactual

Metrics: bought-reserves/all-reserve-actions; tokens spent/tokens received; returns separately; three-color take rate only when a three-color take was legal; purchased-card prestige/tokens spent; zero-cost purchases separately; bonuses by round; final bonus colors and prestige. Undefined ratios are null rather than zero. Prestige/token includes card prestige and excludes noble points.

| Policy vs mixed | Reserve conversion | Token utilization | Three-color take when available | Card prestige / spent token |
|---|---:|---:|---:|---:|
| random | 26.7% | 38.4% | 51.1% | 0.159 |
| greedy | 73.2% | 79.0% | 42.8% | 0.350 |
| economic | 81.1% | 83.2% | 36.9% | 0.356 |
| competitive | 4.6% | 81.0% | 35.6% | 0.331 |
| ddqn-nstep_seed42 | 21.3% | 28.1% | 53.6% | 0.176 |
| ddqn-per-nstep_seed42 | 17.4% | 34.6% | 44.8% | 0.259 |
| ddqn-per_seed42 | 31.2% | 50.8% | 47.4% | 0.221 |
| ddqn_seed42 | 41.8% | 37.5% | 57.7% | 0.175 |

Detailed counters and zero-cost purchases are retained in each JSON summary. A lower TD loss does not imply better decisions; training prestige, validation wins, frozen tests and behavior must be read alongside it. Passing rule/target/replay tests establishes execution correctness, not competitive strength.

Blocking probes require one visible immediate winning target for the next opponent, a legal denial, and a token-taking alternative. The script first searches up to 100 valid heuristic games, then fills missing probes with invariant-valid constructed scarce-color threats, varying color, observer seat, deal and nobles. Sources are counted explicitly in `results/strategy_probes.json`; constructed probes are a narrow fixture family rather than a representative game-state sample. No assumption of a reachable identical history is made. Controls replace scoring purchased cards with same-bonus zero-point cards from their proper-tier decks and return replaced cards to their own-tier decks, preserving card uniqueness, bonus counts, score correctness and token conservation. Deck counts can change, so these controls are not a pure score-feature intervention. A refill can reveal another threat; actual post-denial threat counts are reported. Deterministic economic rollouts use the same saved deck for the policy action, reference denial and non-denial alternative. These do not establish optimal blocking or intent, and a denial may delay a loss without improving eventual win rate.

| Policy | Threat probes | Denial | No-threat control denial |
|---|---:|---:|---:|
| greedy | 40 | 0.0% | 0.0% |
| economic | 40 | 0.0% | 0.0% |
| competitive | 40 | 100.0% | 0.0% |
| random | 40 | 7.5% | 5.0% |
| ddqn-nstep_seed42 | 40 | 0.0% | 0.0% |
| ddqn-per-nstep_seed42 | 40 | 5.0% | 5.0% |
| ddqn-per_seed42 | 40 | 0.0% | 0.0% |
| ddqn_seed42 | 40 | 0.0% | 0.0% |

Actual probe source counts: {"constructed_scarce_color": 40}. Probes are retained only when reference denial improves the observer's fractional win over the token-taking alternative under the predeclared deterministic economic continuation. Constructed scarce-color probes give the observer 12 prestige and a one-token deficit on the threatened four-point card; reservation supplies the gold to buy it on the next turn. This is deliberate curation of a beneficial blocking opportunity, not evidence about how frequently such opportunities arise. Reported rollout outcomes and threat counts expose the continuation assumptions.

## RQ dan kesimpulan yang dapat dipertanggungjawabkan

The following separate single-seed ablations match M1, initialization seed 45, nominal 100k decisions, common held-out mixed test deals and shared settings. Each changes only the named factor relative to dense/full/mixed. The population manifest uses 10% random, 15% greedy, 15% economic, 20% competitive and 40% a frozen final M1 endpoint. No evaluation-selected best checkpoint enters the training pool. These exploratory pilots do not replace repeated-seed ablations.

| Condition (M1, seed 45) | Status | Decisions | Mixed held-out fractional wins | 95% deal-bootstrap interval |
|---|---|---:|---:|---:|
| dense/full/mixed | complete | 100047 | 2.60% | 1.50–4.00% |
| sparse/full/mixed | complete | 100058 | 0.30% | 0.00–0.70% |
| potential/full/mixed | complete | 100015 | 0.20% | 0.00–0.50% |
| dense/no-opponents/mixed | complete | 100033 | 2.40% | 1.10–4.00% |
| dense/full/population | complete | 100036 | 2.90% | 1.40–4.80% |

Controlled algorithm effects preserve both training-seed pairs and identical held-out deal/seat pairs:

| Contrast (left minus right) | Seed pairs | Win-rate difference | 95% paired hierarchical interval |
|---|---:|---:|---:|
| PER at n=1 | 3 | +0.72 pp | -0.43 to +1.77 pp |
| n-step with uniform replay | 3 | -0.55 pp | -1.73 to +0.33 pp |
| PER at n=3 | 3 | -0.13 pp | -0.47 to +0.20 pp |
| n-step with PER | 3 | -1.40 pp | -2.03 to -0.80 pp |
| Combined vs M1 | 3 | -0.68 pp | -1.87 to +0.12 pp |

Intervals are exploratory and uncorrected for these five contrasts. They describe this fixed reward, network, corpus and opponent mixture; they do not establish human-level play or performance under other player counts.

Completed controlled mixed-test means: M1 0.98%, M2 1.70%, M3 0.43%, M4 0.30%. N-step has a lower point estimate with uniform replay and a lower estimate with PER. PER has a higher point estimate at n=1 and a lower estimate at n=3. One fixed-budget endpoint and only three initialization seeds cannot establish general sample-efficiency superiority; interpret the paired intervals above. Separate seed-45 pilot: dense/full/mixed: 2.60%; sparse/full/mixed: 0.30%; potential/full/mixed: 0.20%; dense/no-opponents/mixed: 2.40%; dense/full/population: 2.90%. These reward, observation and population effects require repeated-seed replication.

- RQ1/RQ2: n-step and PER are isolated by M1–M4 under the controlled budget. Use the seed results and uncertainty above; higher numerical win rate alone does not establish superiority.
- RQ3: frozen historical population sampling is implemented with immutable checksum-verified endpoints, sampled per episode. Optional pilot settings and results are stored separately; a code smoke is not evidence that population training improves generalization.
- RQ4: no-opponent observation ablation is supported at the same 397 dimensions. Blocking probes and matched controls are behavioral measurements; only a matched-budget trained ablation can establish an observation effect.
- RQ5: the user deferred the three-human study. Any incidental consenting practice games (0 currently completed) are grouped by player count/checkpoint and are not a controlled three-human evaluation. Automated browser seats are excluded. Human-level competitiveness cannot be concluded.

## Online demo dan QA

`python -m backend --host 0.0.0.0 --port 8000` runs the shared engine and loads the frozen selected checkpoint once. Open `http://localhost:8000`; choose 2, 3 or 4 total players. There is always exactly one AI; solo play needs only the user's browser. Multiplayer friends use the host's LAN IP and shared room code. The chosen human count must connect and mark ready/consent before start. The UI shows all twelve market slots, deck counts, active nobles, tokens, bonuses, own reserves, known public reserves, legal controls, phase, turn, results and model hash.

Classic setup: 2 players = 4 tokens/color + 3 nobles; 3 players = 5 tokens/color + 4 nobles; 4 players = 7 tokens/color + 5 nobles; all retain 5 gold. Only active seats take turns and rank at game end. Missing opponent/noble slots are zero-filled in the existing 397-feature input. Four-player checkpoint compatibility is preserved, but the model was not trained for 2/3-player dynamics; no strength claim is made for those modes. See [the publisher rulebook setup](https://cdn.svc.asmodee.net/production-spacecowboys/uploads/2025/10/SCSPL01EN_SPLENDOR_RULES_LIGHT.pdf).

Server validation covers seat authorization, turn ownership, state version, legal phase/action and duplicate request IDs under per-room locks. Blind reserve identities and deck order never enter other clients' snapshots or public logs. WebSocket authentication travels in the first message rather than the URL. Disconnect pauses the match; refresh with sessionStorage seat credential reconnects and resyncs. There is no heuristic fallback on AI failure; it pauses and excludes the match. Runtime rooms are in memory; a server restart ends active rooms, while JSONL logs remain. This is a local/LAN MVP, not a persistent internet service.

Browser verification: {"status": "passed", "automated": true, "human_evaluation": false, "isolated_browser_contexts": 3, "player_count": 4, "ai_count": 1, "token_supply_totals": [7, 7, 7, 7, 7, 5], "noble_supply_total": 5, "human_seats_driven_by": "economic heuristic via UI clicks", "interaction": "direct bank-token/card/deck choices, preview, explicit confirmation", "checkpoint": {"id": "ddqn-per_seed42", "sha256": "bbb4169642837f95afdb54e071185267b7824e441ae2f755983bf6c26f13f555", "frozen": true, "epsilon": 0}, "result": {"winners": [2], "scores": [8, 6, 15, 2], "ranks": [2, 3, 1, 4], "turns": 100, "terminated": true, "truncated": false}, "human_seat_ui_actions": 88, "reload_reconnect": "passed", "mobile_horizontal_overflow": false, "page_errors": [], "match_id": "eed5fc14d1f7b83036c9b74d2b103971"}

The client now exposes the physical board rather than enumerated legal-action choices. Players click individual bank tokens, remove choice chips, inspect any market/reserved card (including unaffordable ones), select buy/reserve intentions, and explicitly confirm from a persistent preview tray. Payment and bonus discounts are visible. Blind reserves use the deck, returns use owned tokens, and noble choices use noble tiles. Invalid/incomplete plans remain visible with reasons and cannot be submitted. No engine, checkpoint or action-schema change was needed.

Focused interaction QA: {"status": "passed", "automated": true, "human_evaluation": false, "cases": ["30 token-action mappings and colored-before-gold preview", "single/duplicate/mixed gem selection previews; invalid mix blocked; cancel never submits", "three distinct gems and removable chips on mobile; gold cannot be drawn", "unaffordable cards remain inspectable/selectable; cost and discount shown; invalid purchase not submitted", "click market card, choose reserve, confirm: real private reserve plus gold", "collect individually chosen gems then buy a reserved card; count and reserve state verified", "click a deck, inspect a card back, reserve blind only after confirmation", "excess tokens returned by selecting the actual owned token, with a real server transition", "UI-only noble-choice fixture selects correct slot; reload restores untouched real engine state"], "ui_only_fixtures": ["multiple-noble selection; never submitted"], "page_errors": [], "match_id": "95b88469791718f37a6adc190de92ddd", "note": "Focused interaction checks; this match need not finish. Full matches are verified separately."}. The noble phase fixture is frontend-only and never submitted as a real game; all other listed gameplay transitions use the actual authoritative engine. These checks are not human-evaluation evidence.

Post-change browser QA for each selectable mode: {"2": {"status": "passed", "ai_count": 1, "turns": 62, "page_errors": []}, "3": {"status": "passed", "ai_count": 1, "turns": 81, "page_errors": []}, "4": {"status": "passed", "ai_count": 1, "turns": 100, "page_errors": []}}. All use actual selected-checkpoint inference and UI clicks; current screenshots and reviews remain under `results/interactive_board_{2,3,4}players/`, with earlier versions preserved under `results/browser_review_{2,3,4}players/`.

`results/automated_browser_qa` and `results/browser_review*` contain explicitly labeled automation. Any real consenting matches go to `results/human_matches`; `python -m experiments.human_results` excludes incomplete, capped, automated and AI-failure matches, and groups results by player count and model. No names or credentials are recorded. Human experience is optional and categorical. The AI seat is randomized per room. The user deferred the human study; practice play is usable without organizing three human participants.

## Reproduksi dan integritas

Durable final QA summary: {"test_cases": 134, "test_failures": 0, "study_runs": {"controlled_100k_3seeds": 12, "population_100k_seed45": 1, "ablation_mixed_100k_seed45": 1, "ablation_no_opponents_100k_seed45": 1, "ablation_potential_100k_seed45": 1, "ablation_sparse_100k_seed45": 1}, "tournament_combinations": 48, "tournament_games": 48000, "strategy_probes": 40, "browser_modes": {"2": {"status": "passed", "one_ai": true, "turns": 62, "interaction": "direct bank-token/card/deck choices, preview, explicit confirmation"}, "3": {"status": "passed", "one_ai": true, "turns": 81, "interaction": "direct bank-token/card/deck choices, preview, explicit confirmation"}, "4": {"status": "passed", "one_ai": true, "turns": 100, "interaction": "direct bank-token/card/deck choices, preview, explicit confirmation"}}, "original_four_player_observation_matches_historical_replay": true, "serving_policy_weights_match_final_validation_selected_policy": true, "direct_board_interaction_checks": 9, "human_study": "deferred by user; no synthetic human evidence"}.

Use the existing `collage` environment. See README and TRAINING.md for exact commands. All generated weights, detailed logs and test records are local and Git-ignored; the report and export figures are repository documentation. `results/report_data.json` is the machine-readable source for this report. Repeat the report command after all suites finish; do not mistake an intermediate report for a completed run.

Rules and numeric-data provenance are in RULES_AND_DATA.md. Independent digital noble definitions can be cross-checked; a physical-tile photo audit requires actual photographs and is not implied by structural or digital agreement. No publisher artwork or third-party engine code is included. Deterministic colored-before-gold payment, forced pass only with no move, artificial terminal cap, and zero sparse reward for unresolved shared wins are simulator conventions.

## Remaining external evidence

Human evaluation is deferred at the user's request. A physical noble-tile photo audit is not claimed; independent digital definitions were checked. These are potential future evidence, not blockers for the requested software scope. Automated matches never substitute for human results.
