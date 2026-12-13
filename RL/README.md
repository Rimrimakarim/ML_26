# Splendor RL Arena

Implementation of [GDD_Splendor_RL_Arena.md](GDD_Splendor_RL_Arena.md): a shared 2–4-player rules engine, four-player masked Double DQN M1–M4, reproducible experiments, and an authoritative private web room with **exactly one AI**. Choose two, three, or four total players (one to three humans). The user deferred human research evaluation; no human records are invented. See [the evidence-based report](docs/REPORT.md) and [acceptance gates](docs/ACCEPTANCE.md).

## Play in a browser

Completion checks: **134 tests passed**, all 2/3/4-player browser modes finished, **17 additional study runs** and **48,000 tournament games** completed. [QA evidence](docs/qa_summary.json), [final report](docs/REPORT.md), and [delivery manifest](docs/delivery_manifest.json) record the results. The AI remains weak against heuristic opponents; software completion is not a strength claim.

```bash
conda activate collage
python -m backend --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. Select **2 players (you + AI)**, **3 players (2 humans + AI)**, or **4 players (3 humans + AI)**, then create a room. For multiplayer, friends on the same LAN open `http://<host-LAN-IP>:8000` and join using the eight-character code. Each human consents to anonymous action/result logging and marks ready; the room owner starts. The AI seat is randomized, identified, frozen, and uses zero exploration. There is exactly one AI and no automatic heuristic fallback.

The setup follows classic Splendor: 2 players use 4 tokens of each color and 3 nobles; 3 players use 5 tokens and 4 nobles; 4 players use 7 tokens and 5 nobles. All modes retain 5 gold. Final rounds and rankings include only active players. The 397-feature input pads missing opponent/noble slots with zeros, preserving four-player checkpoints; those checkpoints were trained on four-player games, so their strength with two/three players is unmeasured.

Play directly on the board: click bank tokens individually, remove selected tokens with their chips, and confirm when ready. Every visible card can be inspected, including cards you cannot yet afford. Its detail view shows cost, permanent discounts and payment, with separate buy/reserve intentions. The bottom tray previews the intent and explains invalid choices before anything is sent. Click a deck to reserve a blind card, your own reserve to buy it, your owned tokens to return excess, or a noble when that choice is required. Cancel never advances the game. The enumerated action menu has been removed.

After updating the frontend, refresh the browser to load `board.js` and `interaction.js`; the rules engine, 72 action IDs and frozen model are unchanged. To keep the local service running independently of the command session, add `--background` to the server command. Startup checks `/health` and logs under `results/server_runtime/`; an occupied port is preserved rather than replaced.

The server loads the validation-selected `checkpoints/all_models_5k/.../best.pt` by default. Override with `--checkpoint <trusted-project-checkpoint>`. Seat credentials stay in each tab's sessionStorage; refresh reconnects. A disconnected human pauses play. Closing a tab loses its session credential; use refresh to reconnect. Active rooms are in memory and end on server restart; anonymous JSONL match logs remain under `results/human_matches/`. This is a private local/LAN MVP.

For a fresh environment, install `requirements.txt` (or `pip install -e '.[dev]'`). In the existing `collage` environment only missing packages need installation. Run `python -m experiments.human_results` after real matches; automated QA, incomplete games, AI failures and caps are excluded. Results are grouped by player count and checkpoint. Human research evaluation was explicitly skipped for this delivery.

## Reproduce the completion studies

```bash
# Four models × three initialization seeds, matched nominal decision budgets.
python -m experiments.train_all --episodes 50000 --max-decisions 100000 \
  --seeds 42 43 44 --opponent mixed --test-games 1000 \
  --output checkpoints/controlled_100k_3seeds --background

# Separate fixed training and held-out opponent manifests (uses last.pt endpoints).
python -m experiments.freeze_pool
python -m experiments.tournament --heldout-pool checkpoints/frozen_pool/heldout.json
python -m experiments.strategy_tests --scenarios 40
python -m experiments.progress
python -m experiments.report
```

The controlled study is a 100k-decision pilot, distinct from the original 5k-episode study. Adjacent training seeds reuse many deal seeds (`seed + episode`); initial networks and epsilon RNG differ. The report discusses this limitation and reports actual overshoot/update counts and hierarchical uncertainty. Checkpoints are selected from validation only. Detailed raw records stay local; reproducible figures (PNG/PDF), numeric summaries and the final report are in `docs/`.

Frozen population, sparse/potential rewards and opponent-hidden observations are available through `--opponent population --opponent-pool checkpoints/frozen_pool/training.json`, `--reward sparse|potential`, and `--observation-mode no-opponents`. See [training documentation](docs/TRAINING.md) for the matched single-seed ablation commands. These single-seed pilots do not support broad causal claims.

Use the existing **collage** Conda environment for all commands:

```bash
conda activate collage
python -c "import sys; print(sys.executable)"
python -m pytest -q
```

The environment already includes the dependencies. `requirements.txt` records tested versions; reinstalling PyTorch is unnecessary. For an unactivated shell, use `/home/makarim/miniconda3/envs/collage/bin/python` wherever `python` appears. CUDA currently reports unavailable in the execution session, so CPU and one PyTorch thread are the defaults. The source runs directly from this directory without installation.

Train all four models for 5,000 episodes each (20,000 training games, one seed):

```bash
conda activate collage
python -m experiments.train_all --episodes 5000 --seeds 42 --opponent mixed \
  --output checkpoints/all_models_5k
```

The queue trains M1, M2, M3 and M4 sequentially, saves full replay in `last.pt`, validates every 500 games, tests each frozen best checkpoint on 1,000 held-out games, and writes `comparison.csv` plus a validation-selected `selected_model.json`. Repeat the identical command to resume interrupted work; completed runs are skipped. Add `--background` to detach into `suite.log`. Inspect or stop a background queue:

```bash
python -m experiments.train_all --output checkpoints/all_models_5k --status
python -m experiments.train_all --output checkpoints/all_models_5k --stop
```

For three training seeds, use `--seeds 42 43 44 --output checkpoints/all_models_5k_3seeds` (60,000 training games). [docs/TRAINING.md](docs/TRAINING.md) explains settings, monitoring, resume and experiment limits.

Run an automated match or play seat 0 against three heuristics:

```bash
python -m experiments.play --seed 42
python -m experiments.play --seed 42 --human-seat 0
```

Run the 100-game smoke with a small replay and early updates:

```bash
python -m experiments.train --model ddqn --episodes 100 --seed 42 \
  --batch-size 64 --replay-capacity 10000 --warmup 128 \
  --epsilon-steps 10000 --eval-every 100 --eval-games 20 \
  --save-replay --check-invariants --output checkpoints/smoke_m1
```

The initial run already exists at `checkpoints/smoke_m1`; choose a new output directory to repeat it. Run a longer baseline when ready:

```bash
python -m experiments.train --model ddqn --episodes 1000 --seed 42 \
  --opponent mixed --save-replay --output checkpoints/m1_seed42
```

Model switches: `ddqn` (M1), `ddqn-per` (M2), `ddqn-nstep` (M3, n=3), `ddqn-per-nstep` (M4, n=3). `--n-step` overrides n. Keep seed, reward, opponents, epsilon schedule and decision budget matched for comparisons. `--max-decisions` stops after completing the current episode, so actual decisions and optimizer updates can exceed the requested threshold; these counts are recorded and should be checked before claiming a controlled comparison. The initial smoke verifies execution and is not evidence of competitive strength.

Every run writes `config.json`, per-episode `training.csv`, `validation.jsonl`, `summary.json`, `last.pt`, and validation-selected `best.pt` inside its output directory. Validation uses fixed mixed opponents and seeds starting at 1,000,000; final evaluation defaults to independent seeds starting at 2,000,000. Four consecutive evaluation games rotate the learner over all four seats using the same deal seed. Incomplete sets report their seat distribution. Confidence intervals bootstrap by deal seed, accounting for seat rotations.

```bash
python -m experiments.evaluate --checkpoint checkpoints/smoke_m1/best.pt \
  --games 100 --opponent mixed --output results/m1_test.json
python -m experiments.evaluate --agent economic --games 100 \
  --opponent mixed --output results/economic_test.json
```

For a single-model command, resume by repeating its original training settings, increasing `--episodes`, and adding `--resume checkpoints/<run>/last.pt`. `--episodes` is the total target, not the number of additional episodes. Checkpoints save optimizer, online/target weights, counters, schema/config and RNG state. Use `--save-replay` to include replay contents in `last.pt` for exact episode-boundary resume; without replay, resume is explicitly a warm restart of replay and is reported that way. New `best.pt` files omit replay to keep inference artifacts small; resume training from `last.pt`. Checkpoints default to every 100 completed games (`--checkpoint-every`) and at validation boundaries. Ctrl+C finishes the active episode and saves `last.pt`. Resume trims logs back to the saved episode, then consumes the same episode seed sequence. Validation-selected checkpoints remain separate from final test results. Load checkpoints created by this project from trusted local runs.

Rules, payment restrictions, feature scales, draw conventions and numeric-data sources are documented in [docs/RULES_AND_DATA.md](docs/RULES_AND_DATA.md). Engine `snapshot()` contains hidden state and is only for trusted in-process replay; player agents receive the encoded observation instead.

The private multiplayer implementation, frozen pool, expanded diagnostics, tournament and reporting tools are now present. See [docs/PROGRESS.md](docs/PROGRESS.md) for measured verification and [docs/REPORT.md](docs/REPORT.md) for current experiment completion and remaining external evidence. No human-level performance claim is made.
