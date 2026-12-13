# Splendor RL Arena
## Game Design Document & AI Technical Specification
**Version:** 1.1 | **Target:** same-day MVP | **Status:** proposed design, not experimental results

## 1. Project overview
Build a competitive reinforcement-learning agent for classic four-player Splendor and deploy the selected checkpoint into a private web room with three human players and one AI. The core research is whether multi-step learning, prioritized replay and diverse opponents improve long-term resource decisions and competitive play. No expansion, public matchmaking, or paid infrastructure is required for the MVP.

**Core concept:** Learn to build an economy, allocate scarce resources, anticipate opponents and maximize winning chances through interaction rather than scripted decisions.

**Design pillars:** resource efficiency; long-term planning; opponent awareness; fair human-versus-AI gameplay; reproducible experiments.

**Success:** (1) valid complete matches; (2) measurable improvement versus baselines; (3) controlled algorithm comparison; (4) three humans can finish an online match with a frozen AI. Human-level performance is an aspirational result, not a prerequisite for academic success.

## 2. Research background and gaps
| Reference | Relevant contribution / limitation |
|---|---|
| Max Candocia (2018) | Four value targets reported in prior discussion: projected score after 1, 3, 5 turns with resource/card bonuses, and win probability. These are value estimates, not complete policies; source details need verification. |
| Filip Mlynarski | Experimental neural Q-learning implementation, epsilon-greedy selection and action filtering; code has inconsistent experimental dimensions and should not be copied uncritically. |
| Yasmina Hobeika | README describes one-player Splendor and minimizing turns to win; not direct competitive evidence. |
| Jonatan Simonsson (2023) | DDQN, DDQN+PER, DDQN+Multi-Step; two-player implementation, weak human performance, failed multi-step implementation. |
| BreckEmert | Candidate engineering reference for resource management and blocking; claims in repository are self-reported and require independent verification. |

Simonsson, §4.2–4.3 (printed pp.17–19): DDQN trained against random, 20k games: 96.7% vs random, 41.39 turns to win, 0% vs human. DDQN self-play, 20k: 99.7%, 34.21 turns, 0% vs human. PER self-play, 20k: 99.8%, 35.23 turns, 0% vs human. Multi-step, 10k random training: 46%, 352.76 turns, not tested against human; author identifies implementation failure. These are two-player results and not comparable directly to four-player win rates. §4.3 identifies early reservation for gold, poor correlation between reserved cards and token collection, and inflexible two-color strategies. §5.1 (printed p.20) proposes reimplementing Multi-Step with self-play, combining PER and Multi-Step, observing humans and broader human evaluation. Blocking is our proposed behavioral test, not an explicit algorithm from this thesis.

**Research questions:** RQ1 Does n-step improve performance and resource efficiency over one-step? RQ2 Does PER improve sample efficiency? RQ3 Does diverse opponent training improve generalization? RQ4 Does opponent-aware observation support emergent blocking? RQ5 How competitive is the chosen model against three humans?

**Hypotheses:** N-step improves delayed credit assignment; PER accelerates learning; mixed opponents improve robustness; opponent features improve threat response. All require measurement. N-step targets are not the same as forecasting prestige after n turns or explicit lookahead.

## 3. Game rules and gameplay
Use classic rules, four seats, no expansion. 90 development cards (40/30/20 by tier), 10 nobles (5 sampled), 7 tokens of each of 5 colors, 5 gold, 4 visible card slots per tier. Each seat starts with zero tokens, cards, score and reserves. Shuffle decks with seeded RNG. Randomize first seat for experiments.

One primary action per turn: take three different available colors (fewer when fewer colors are available, according to selected rule edition); take two of one color only when at least four remain; buy visible or own reserved card; reserve visible or blind top card, receive gold if available. Maximum three reserves. Gold substitutes for missing colored payment. Pay with permanent discounts first, then colored tokens, then gold (deterministic payment convention for MVP; validate against selected edition or add payment choice). Refill vacated visible slots if deck remains. Resolve excess tokens by returning tokens until total <=10. At end of turn claim at most one eligible noble; if multiple, player chooses. Nobles depend on permanent bonuses, not tokens. Finish the round when any player reaches 15 or more points. Highest score wins, then fewest purchased development cards; unresolved tie is recorded as shared win/draw under project convention. Pass only when no legal primary action exists, as a documented simulator convention. No arbitrary endgame on first player reaching 15. Validate rules against chosen official edition before training.

Core loop: observe -> legal action generation -> select action -> apply -> return excess tokens -> resolve noble -> check final round -> next player or results. Training and online play must share these exact rules.

## 4. Architecture and interfaces
```mermaid
flowchart TD
    E[Shared game engine] --> W[RL environment wrapper]
    W --> T[Training and replay]
    T --> V[Validation tournament]
    V --> C[Frozen best checkpoint]
    E --> S[FastAPI authoritative server]
    C --> I[AI inference]
    I --> S
    S --> H[WebSocket room: 3 humans]
    S --> L[Match logs]
```
Python + NumPy engine; PyTorch model; custom single-learner wrapper for day-one, optional PettingZoo AEC adapter; FastAPI + WebSocket; simple HTML/JS client (React/Vite optional); JSONL logs, SQLite optional; pytest; Git. No need for a GPU on the serving machine if CPU inference is fast enough.

Engine API: `reset(seed)`, `observe(player_id)`, `legal_mask(player_id)`, `apply(action_id)`, `current_player`, `phase`, `result()`. Agent API: `select_action(observation, mask) -> int`. Implement random, greedy, economic heuristic, competitive heuristic, DDQN and HumanAgent. Engine is authoritative; agent never mutates internal state. All randomness controlled by RNG; snapshot/replay support for tests.

## 5. RL formulation
Partially observable stochastic multi-agent game. State is full internal game state; observation is legal player-specific information. Policy maps observation to legal action distribution; Q(o,a) estimates discounted future return. The feedforward model approximates a policy under partial observability, not a guaranteed optimal Markov policy. Opponent policies affect transition dynamics. One episode = one match. One learning decision = action by learner, followed by any internal choices or opponent turns until next learner decision or episode end. Use decision-step discount consistently; primary and secondary decisions are not equal to full rounds. Log both. If investigating n full player turns later, use a separate turn-level macro-transition design.

### Observation schema v1 (397 float32 features)
| Group | Dimensions |
|---|---:|
| Own player: 6 tokens, 5 bonuses, score, purchased card count | 13 |
| Own reserves: 3 × (score, 5 one-hot bonus, 5 costs, presence) | 36 |
| Opponent player: 3 × (same 13 plus reserved count) | 42 |
| Opponent reserve slots: 9 × (12 card features plus known mask) | 117 |
| Visible cards: 12 × 12 | 144 |
| Nobles: 5 × (5 requirements + presence) | 30 |
| Bank tokens | 6 |
| Remaining deck counts | 3 |
| Context: 3 phase one-hot, relative first seat, normalized round, final-round flag | 6 |
| Total | 397 |

Order players relative to observer; stable card slots; maintain known public reserve identities only if legally observed and tracked; hidden blind reserves use presence=1, known=0, other fields zero. Never expose deck order or hidden opponent cards. Normalize counts/costs by fixed rule maxima, score and round by fixed scales; document scales and version. Derived optional features: per-card color deficit max(0,cost-bonus-tokens), total deficit versus gold, opponent affordability, score gap, noble deficit, potential immediate endgame threat. No future knowledge. Observation ablation uses zeroed opponent blocks (same network size) versus full observation versus derived features.

### Action schema v1 (72 IDs)
| IDs | Action |
|---|---|
| 0–9 | 3 distinct colors (lexicographic combinations) |
| 10–19 | 2 distinct colors |
| 20–24 | 1 color |
| 25–29 | 2 same color |
| 30–41 | buy visible slot |
| 42–44 | buy own reserve slot |
| 45–56 | reserve visible slot |
| 57–59 | reserve blind from tier |
| 60 | forced pass if no other legal primary action |
| 61–66 | return one token (including gold) |
| 67–71 | select eligible noble |

Phase masks enforce primary/return/noble actions. Single eligible noble may be resolved automatically consistently in both engine and wrapper. Fixed color order white, blue, green, red, black, gold. No illegal action should reach engine. Mask with negative infinity for greedy action and target selection; sample uniformly from legal IDs for exploration. Do not evaluate argmax on terminal all-false masks. Test all 72 IDs and slot mappings. Action dimension is proposed, subject to rule verification; freeze schema before training.

## 6. Strategy behavior and baseline policies
Random: uniformly sample legal IDs. Greedy: prefer immediate prestige gain including noble; fallback legal token choice. Economic heuristic: score candidate affordable cards by point/discount value, target card deficits and token efficiency, reserve only useful targets. Competitive heuristic: also assess imminent opponent winning purchases; compare removing threatened card versus own progress. Define exact weights in configuration and freeze for validation. RL agents use none of these hardcoded decisions; they may learn similar behavior from reward and opponents. Desired behaviors: build permanent discounts, collect useful colors, buy reserved cards, switch priorities near endgame, contest shared resources, deny imminent opponent wins if beneficial. Do not reward reserve/block by default; evaluate whether it emerges.

## 7. Learning algorithms
| Model | Method | Experiment purpose |
|---|---|---|
| M1 | DDQN + uniform replay, n=1 | baseline |
| M2 | DDQN + PER, n=1 | isolate replay |
| M3 | DDQN + uniform replay, n=3 | isolate multi-step |
| M4 | DDQN + PER, n=3 | combined |

Use same MLP 397 -> 256 ReLU -> 256 ReLU -> 72 linear Q outputs across models. Optional dueling head (value + centered advantage) only in separate experiment; PPO/IS-MCTS excluded from same-day MVP. Online network selects legal a*=argmax Q_online(o',a); target network evaluates Q_target(o',a*). One-step target r+gamma Q_target (zero bootstrap on true termination). N-step target sum(k=0..m-1) gamma^k r[k] + gamma^m Q_target(o_next,a*) if nonterminal, where m<=n. Flush shortened sequences at episode boundary; no crossing seat or episode boundaries. For artificial time-limit truncation bootstrap only if valid same-agent next observation exists; otherwise explicitly use a documented terminal-cutoff convention consistently and report it. MVP can treat cap as an artificial terminal with draw reward zero, logged separately; sensitivity test later.

PER: p_i=abs(TD error)+1e-6; sampling P(i)=p_i^alpha/sum(p^alpha); importance weight (N*P(i))^-beta normalized by batch max; weighted Huber loss; update priorities after gradient step. Use sum tree or efficient tested implementation. New entries use max priority. Unit test sampling, wraparound and priority updates. Uniform replay uses identical transition format.

Policy: epsilon-greedy over legal moves, epsilon decreases from 1 to 0.05 on learner decision count; evaluation epsilon=0, model.eval(), no_grad. Target network hard copy online weights at intervals. No gradient through target.

| Hyperparameter | Initial configuration (not tuned) |
|---|---|
| Adam lr | 0.00025 |
| gamma | 0.99 per learner decision |
| batch size | 128 (64 fallback) |
| replay capacity | 100k–200k |
| warmup | 2,000–5,000 decisions |
| train frequency | every 4 learner decisions initially |
| target sync | every 1,000 optimizer updates |
| epsilon | 1 to .05 over shared decision budget |
| PER alpha / beta | .6 / .4 anneal to 1 |
| n | 1 or 3, optional 5 |
| loss | Huber |
| clip gradient norm | 10 |
| seeds | 1 for smoke/pilot, 3–5 for rigorous conclusion |

Replay item: observation, action, cumulative discounted reward, next observation, next legal mask, terminated, truncated, effective discount, episode ID, seat ID. Single-learner wrapper executes opponents until learner acts again, records learner rewards throughout intervening events. Maintain separate buffers if multiple learning seats are added. At final round award terminal rewards to correct seat even if another seat ended match.

## 8. Reward design
R1 sparse: +1 win, -1 loss, 0 unresolved draw or artificial cap; intermediate zero. For shared wins use a predeclared convention (e.g. 0 for tied first, fractional win metric separately). R2 dense: R1 + .03 delta prestige + .01 delta purchased cards. R3 optional potential-based: R1 + gamma Phi(o_next)-Phi(o), Phi=.03 prestige+.01 card count-.02(max opponent prestige-own prestige); terminal Phi=0. This is a candidate shaping method, not a guarantee of optimal policy preservation under all multi-agent/partial observation conditions. Log terminal and shaping components separately. No raw gem accumulation reward, no direct blocking bonus in main experiment. Avoid punishing legal one-token moves universally. Test reward attribution, final-round and terminal conditions. Start R2 for fast pilot; hold reward constant across algorithm ablation; compare R1/R2 later if time allows.

## 9. Training protocol and stopping criteria
A single episode terminates after final round and winner resolution. Artificial cap: 100 full rounds (400 completed player turns), not 100 optimizer updates; cap is not a real Splendor loss. Also protect engine with a bounded number of subdecisions and fail-fast on invalid state. Track truncation rate. High cap rate is a signal to debug learning, rules or rewards; never silently count caps as wins.

Training budget is distinct from episode termination. Smoke: 100 games, verify loss finite, replay grows, masks correct, no invalid actions. Pilot: 1,000 games each. Main same-day target: 5,000 per model if time permits. Longer study: 20k–50k+ only if justified. For controlled comparisons use matched learner-decision/optimizer budgets (episode counts also reported); same seeds, rewards, evaluation opponents and schedule. Log actual elapsed time and throughput. Select checkpoint from validation, never final test. Evaluate every 500 games or fixed learner-step interval on 100–200 fixed-seed validation games. Save last and best separately. Early stop candidate: no meaningful improvement (e.g. 2 percentage points) in mixed validation win rate over 5 checks, after minimum training budget; report uncertainty and retain best. Stop immediately on NaN, rule violation or time budget exhaustion; save resumable state. No target win rate guarantee.

### Curriculum and self-play
Stage A: random opponents for debugging. Stage B: fixed greedy/economic/competitive opponents. Stage C: population self-play with frozen historical snapshots and diverse heuristics. Sample opponents per episode and hold their weights fixed throughout match. Randomize seat. Initial pool weights per opponent: random 10%, greedy 15%, economic 15%, competitive 20%, historical 40%; if no historical checkpoint exists redistribute or warm-start. For clean ablation use same frozen opponent pool across models (including snapshot generated from separate baseline) or shared predeclared pool schedule; independent self-play pools create an additional confound. Test actual latest-only versus population training separately. Avoid evaluation checkpoints entering training pool. Keep historical snapshots periodically, not just strongest one, to prevent forgetting. Separate evaluation RNG seeds from training.

### Hardware and runtime
Target hardware: Lenovo LOQ RTX 4050 mobile 6GB, ~19 GiB RAM (user's reported specs). Small numerical MLP should fit comfortably; CPU simulation, Python overhead, replay and device transfer can dominate. Benchmark complete training with opponents, replay warmup and gradient updates enabled; do not extrapolate pure random simulation throughput as training throughput. Compare CPU/GPU after warmup; GPU batch training can help but tiny individual inferences may be faster on CPU. Use float32, compact replay arrays, no rendering during training, no per-step disk writes, batched updates, periodic logging; profile before parallelizing. Replay for 200k transitions with two 397 float32 vectors alone ~635 MB decimal, plus masks/metadata and framework overhead. Avoid storing full Python game objects.

Time formula: hours = episode_count / measured_episodes_per_second / 3600; for multiple sequential runs sum times. Example (not benchmark):
| Throughput | 1k games | 5k games | 20k games | 50k games |
|---:|---:|---:|---:|---:|
| 0.25 ep/s | 1.11 h | 5.56 h | 22.22 h | 55.56 h |
| 1 ep/s | 0.28 h | 1.39 h | 5.56 h | 13.89 h |
| 3 ep/s | 0.09 h | 0.46 h | 1.85 h | 4.63 h |

Four models at 5k and 1 ep/s total 5.56 h, excluding coding, validation and human matches. Real speed unknown until engine runs. Measure 100–200 post-warmup games, record game seconds, learner decisions/s, updates/s, CPU/GPU utilization. A same-day complete MVP is a goal, not assurance of four mature models. Prioritize working baseline over exhaustive training.

## 10. Evaluation protocol
Primary: unique win rate, fractional shared win rate (1/k for k tied winners), average rank (average tied rank), average prestige, score gap to best opponent, turns to win conditional on wins (do not report losing-game length as TTW). Additional: average episode length, truncation rate, reward curve, illegal action rate, inference p50/p95, training throughput, sample efficiency and wall clock. Record seat distribution and confidence intervals. Equal-strength four-seat fractional win baseline 25% under seat-balanced conditions; not proof of human equivalence. Use same seeds/seat rotations and frozen checkpoints; report per seed and aggregate.

Strategy metrics: reserve conversion = bought reserves / all reserve actions (undefined if none); token utilization = tokens spent on purchases / tokens received; record returns separately; three-token rate conditional on availability; purchase efficiency = prestige / tokens spent (zero-cost cards tracked separately); permanent bonus progression by round; distribution of colors and endgame points. Blocking tests: construct valid snapshots with unique visible winning target for next opponent, legal denial, and controlled alternatives; measure fraction choosing effective denial when beneficial and resulting opponent threat reduction. Compare to matched controls without threat; mere reservation is not proof of intent. Counterfactual rollouts use consistent deck randomness and fixed opponent policies; acknowledge uncertainty.

| Evaluation | Opponents | Same-day pilot / later |
|---|---|---|
| T1 | 3 random | 100 / 1000 games |
| T2 | 3 greedy | 100 / 1000 |
| T3 | 3 economic | 100 / 1000 |
| T4 | 3 competitive | 100 / 1000 |
| T5 | mixed held-out opponents | 100 / 1000 |
| T6 | held-out RL snapshots | 100 / 1000 |
| T7 | three consenting human players | 1–3 demo / 20–50+ study |

Selection: mixed validation fractional win rate, rank, score gap, then inference latency. Final human evaluation uses frozen checkpoint, no exploration, no learning, no private info. Rotate seat and first player; record human experience anonymously and disclose AI identity. Small human sample = exploratory evidence only. Example aspirational targets 90% vs random, 35–40% vs strong mixed/heuristic, 25% human; not validated acceptance thresholds. MVP criterion is improvement and playable matches.

Ablation order: M1–M4 fixed network/reward/opponents/budget; optional n=5; optional R1/R2/R3; optional opponent distribution; optional opponent observation ablation. Do not run full factorial on day one. Output CSV/JSONL with run ID, seed, model, episode, total decisions, optimizer steps, reward, win, rank, score, caps, duration, losses, epsilon; plot rolling training curves and validation separately. Checkpoint includes weights, optimizer, RNG state, model config, schema version, decision counter; replay state if exact resume needed. Store test results independently.

## 11. Online gameplay design
Private lobby: create room, share code, three human seats ready, AI seat automatically filled with selected model; seat position randomized for evaluation. Start match -> show public board and private own information -> choose action -> server validates -> update -> AI acts automatically -> final results. Minimal responsive desktop-first browser UI. Required: 12 card slots, decks/counts, five nobles, gem bank, four player panels, own reserves, legal-action controls, turn/phase indicator, public log, result ranking and model version. Original placeholder art, clear numbers/colors and text labels (colorblind accessibility). No public matchmaking, spectator, authentication beyond room/seat tokens for local MVP. Optional practice modes later.

Visual direction: forest #172321, emerald #426B5A, muted gold #C5A34D, ivory #E7DDC7, copper #98604A. Use original geometric card placeholders and gem icons; check license before copying official art or publishing using trademark. UI should prioritize readability over decorative animation.

Server authoritative: create per-room engine with lock, seat credential, state version and turn ownership. Never trust client game state. Each event includes room, action ID, state version, unique request ID. Reject stale/duplicate/unauthorized/illegal action; send per-client redacted snapshots, not global full state. Public log hides blind reserve identity. Model loaded once at startup, schema compatibility checked, eval/no_grad. AI turn loops through secondary decisions with bounded steps; if inference fails, record failure; fallback only in demo and label it, exclude such matches from model evaluation. Reconnect with seat credential and resync; pause on disconnect in MVP. No auto-replacement human in research matches unless excluded. Deploy on LAN or private accessible host; internet hosting/tunnel is optional and must use appropriate access controls/TLS for public exposure.

| Endpoint | Purpose |
|---|---|
| POST /rooms | create room |
| POST /rooms/{id}/join | join seat |
| POST /rooms/{id}/start | start when three humans ready |
| GET /rooms/{id}/state | authenticated seat-specific snapshot |
| GET /matches/{id} | redacted match result |
| WS /ws/{room_id} | authenticated events |

Events: player_joined, player_ready, game_started, action_requested, action_rejected, state_updated, turn_changed, ai_action_completed, game_finished, player_disconnected. Server validates all input. Log model ID, seed, seat, actions, elapsed time, results; do not publicly expose hidden state until match is over (or omit altogether). Avoid collecting sensitive human information.

## 12. Repository structure
```text
splendor-rl-arena/
  GDD.md
  README.md
  pyproject.toml
  requirements.txt
  data/cards.json
  data/nobles.json
  game_engine/{models.py,rules.py,game.py,observation.py,actions.py}
  environment/{wrapper.py,reward.py,action_mask.py}
  agents/{base.py,random.py,heuristic.py,ddqn.py}
  rl/{network.py,replay.py,per.py,nstep.py,trainer.py,self_play.py}
  experiments/{train.py,evaluate.py,tournament.py,strategy_tests.py,configs/}
  backend/{main.py,rooms.py,schemas.py,inference.py}
  frontend/{index.html,app.js,style.css}
  tests/{test_rules.py,test_actions.py,test_observation.py,test_rewards.py,test_nstep.py,test_per.py,test_rooms.py}
  checkpoints/
  results/
  docs/
```
CLI contract (proposed, implement before use): `python -m experiments.train --model ddqn --episodes 1000 --seed 42`; `python -m experiments.evaluate --checkpoint checkpoints/best.pt --games 100`; `uvicorn backend.main:app --host 0.0.0.0 --port 8000`. README documents installation, card-data provenance, run commands, config and results. Pin dependencies after testing. Gitignore large weights/logs or use release artifact storage.

## 13. QA and acceptance gates
- Engine: token conservation by color, card uniqueness, correct discounts/gold payment, reserve limits, replacement and empty decks, two-same threshold, smaller legal token picks, return-to-10, one noble per turn, final-round seat fairness and tiebreak. Seeded replay determinism. Random full matches without illegal state. Verify dataset has 90 unique cards, valid costs/colors and 10 nobles.
- Observation: exact 397 features, normalized finite values, correct seat rotation, blind identities not accessible, fixed masks/slots. Client snapshots independently redacted.
- RL: legal exploration/exploitation/target selection; reward recipient; no cross-seat transition; terminal masks; n-step numerical example gamma=.9, rewards [1,2,3] gives 5.23 before bootstrap; shortened terminal flush; PER sampling and weight tests; finite gradients; save/load same inference.
- Online: three separate browser clients, correct lobby/turn order, illegal/stale action rejected, no double submission, hidden state protected, reconnect, AI subphase handling, complete game and result logged.
- Performance: target P95 decision latency <500ms (measure); zero illegal actions; no unexplained resource duplication or cap-induced false wins. Do not train on broken engine.

## 14. Same-day execution plan (no weekly schedule)
The following is a prioritized sequence, not a promise of elapsed development time. Parallelize independent work only if team members are available.
| Order | Work | Exit gate |
|---|---|---|
| 1 | Freeze rules/data/action schema; implement four-player engine | seeded random games and unit tests pass |
| 2 | Wrapper, observation, legal masks, random + heuristic | valid learner transitions |
| 3 | M1 DDQN and replay, 100-game smoke | finite loss, valid checkpoint |
| 4 | Run benchmark after warmup; start 1k–5k baseline training | measured throughput and validation |
| 5 | Add n-step and PER with unit tests; run M3, then M2/M4 as budget allows | controlled pilot comparisons |
| 6 | Add frozen opponent pool, validation tournament | best checkpoint selected |
| 7 | Minimal FastAPI/WebSocket + HTML client (can develop alongside steps 3–6) | three humans join and finish match |
| 8 | Human demo, plots, report, archive configs | reproducible evidence |

**Must have today:** engine, baseline policies, DDQN, legal masks, training logs, saved checkpoint, playable 3-human + AI private room if integration passes. **Should have:** n-step DDQN, mixed opponents, comparison. **Stretch:** PER and combined model, 5k each, repeated seeds, additional metrics. If time is constrained, ship two compared models (M1/M3) or baseline only with honest limitations, not fabricated comparisons. Local CLI four-player demo is fallback if network fails. No claim of competitive strength without results. If training still improves at cutoff, report current best rather than extending beyond available time.

## 15. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Training weak vs humans | diverse opponents, resource diagnostics, validation; do not claim human-level |
| Multi-step errors | manual target tests, same-seat transitions, terminal flush |
| High runtime | benchmark, simplify UI, optimize simulation, fewer controlled runs |
| Reward hacking | separate terminal and shaping logs, sparse/dense comparison |
| Overfit opponents | frozen historical pool, held-out opponents, rotate seats |
| Information leakage | player-specific encoder and server snapshots |
| Game rule errors | official rulebook and invariants |
| Human evaluation too small | label pilot, report sample size and uncertainty |
| Public assets/licensing | original assets, private room first |

## 16. Final deliverables and reporting
Engine and tests; RL environment; baseline and trained checkpoints; configs and logs; evaluation plots/tables; private multiplayer demo; human match records; README/reproduction instructions; GDD; final report mapping Agent, Environment, State, Action, Reward, Policy, Value, interaction and evaluation to actual experiments. Report failed runs and actual model selection. No experimental numbers in this design document should be mistaken for achieved results.

## 17. References
1. Max Candocia (2018), Reinforcement Learning for Splendor: https://maxcandocia.com/article/2018/May/03/reinforcement-learning-for-splendor/
2. Filip Mlynarski, Splendor AI: https://github.com/filipmlynarski/splendor-ai
3. Yasmina Hobeika, Splendor Game Reinforcement Learning: https://github.com/yasminahobeika/Splendor_Game_Reinforcement_Learning
4. Jonatan Simonsson (2023), Creating an AI opponent with super-human performance for Splendor, supplied FULLTEXT01.pdf, §§3.1–5.1.
5. BreckEmert, Splendor-AI: https://github.com/BreckEmert/Splendor-AI
6. Space Cowboys, official game and rules: https://www.spacecowboys-games.com/game/splendor/ ; classic English rulebook https://media.play-in.com/pdf/rules_games/splendor_rules_en.pdf
7. Van Hasselt et al., Deep Reinforcement Learning with Double Q-learning: https://arxiv.org/abs/1509.06461
8. Schaul et al., Prioritized Experience Replay: https://arxiv.org/abs/1511.05952
9. Hessel et al., Rainbow: https://arxiv.org/abs/1710.02298
10. Sutton & Barto, Reinforcement Learning: An Introduction: http://incompleteideas.net/book/the-book-2nd.html

**Design assumptions / open decisions:** dimensions, reward coefficients, action IDs, budget, artificial cap, tie/pass/payment conventions, initial network and opponent weights are proposals. Verify selected rule edition and public reserve tracking, card-data license, actual hardware throughput, code compatibility and availability of three human testers. No code or trained checkpoint is supplied by this GDD. Exact Max Candocia targets and BreckEmert performance claims have not been independently verified here.
