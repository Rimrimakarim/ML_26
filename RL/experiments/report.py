"""Generate figures, seed aggregates, and an evidence-only repository report."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np


MODELS = ("ddqn", "ddqn-per", "ddqn-nstep", "ddqn-per-nstep")
LABELS = {k: f"M{i+1} ({k})" for i, k in enumerate(MODELS)}


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def paired_baseline_effect(left_path, right_path):
    left = json.loads(Path(left_path).read_text())["matches"]
    right = json.loads(Path(right_path).read_text())["matches"]
    left, right = ({(r["seed"], r["seat"]): r for r in rows} for rows in (left, right))
    if left.keys() != right.keys():
        raise ValueError("Paired comparison requires identical deal seeds and seats")
    clusters = defaultdict(list)
    for key in left:
        clusters[key[0]].append(left[key]["fractional_win"] - right[key]["fractional_win"])
    values = np.array([np.mean(v) for v in clusters.values()])
    rng = np.random.default_rng(3_456_789)
    boot = np.mean(rng.choice(values, size=(4000, len(values)), replace=True), axis=1)
    return {"paired_games": len(left), "deal_clusters": len(values), "fractional_win_difference": float(np.mean(values)),
            "ci95_paired_deal_bootstrap": np.quantile(boot, [.025, .975]).tolist()}


def aggregate_suite(suite):
    suite = Path(suite)
    rows, grouped, records = [], defaultdict(list), {}
    if not (suite / "comparison.csv").exists():
        status = json.loads((suite / "suite.json").read_text())["status"] if (suite / "suite.json").exists() else "missing"
        return {"status": status, "runs": [], "models": {}}
    for row in read_csv(suite / "comparison.csv"):
        folder = suite / f"{row['model']}_seed{row['seed']}"
        test = json.loads((folder / "test.json").read_text())
        row = {**row, "fractional_win_rate": float(row["fractional_win_rate"]),
               "decisions": int(row["decisions"]), "optimizer_steps": int(row["optimizer_steps"])}
        rows.append(row)
        grouped[row["model"]].append(row)
        records[(row["model"], row["seed"])] = test["matches"]
    results, contrasts = {}, {}
    rng = np.random.default_rng(101_2026)
    for model, runs in grouped.items():
        clusters = []
        for run in runs:
            deals = defaultdict(list)
            for match in records[(model, run["seed"])]:
                deals[match["seed"]].append(match["fractional_win"])
            clusters.append(np.array([np.mean(v) for v in deals.values()]))
        boot = []
        for _ in range(2000):
            sampled = rng.integers(len(clusters), size=len(clusters))
            boot.append(np.mean([np.mean(rng.choice(clusters[i], size=len(clusters[i]), replace=True)) for i in sampled]))
        results[model] = {"training_seeds": len(runs), "mean_fractional_win_rate": float(np.mean([r["fractional_win_rate"] for r in runs])),
                          "ci95_hierarchical_bootstrap": np.quantile(boot, [.025, .975]).tolist(),
                          "seed_rates": {r["seed"]: r["fractional_win_rate"] for r in runs},
                          "actual_decisions": [r["decisions"] for r in runs],
                          "optimizer_steps": [r["optimizer_steps"] for r in runs]}
    for name, left, right in [("PER at n=1", "ddqn-per", "ddqn"), ("n-step with uniform replay", "ddqn-nstep", "ddqn"),
                              ("PER at n=3", "ddqn-per-nstep", "ddqn-nstep"),
                              ("n-step with PER", "ddqn-per-nstep", "ddqn-per"),
                              ("Combined vs M1", "ddqn-per-nstep", "ddqn")]:
        seeds = sorted({s for m,s in records if m == left} & {s for m,s in records if m == right})
        samples = []
        for seed in seeds:
            left_rows = {(r["seed"], r["seat"]): r for r in records[(left, seed)]}
            right_rows = {(r["seed"], r["seat"]): r for r in records[(right, seed)]}
            if left_rows.keys() != right_rows.keys():
                raise ValueError("Model contrast requires identical evaluation deals/seats")
            by_deal = defaultdict(list)
            for key in left_rows:
                by_deal[key[0]].append(left_rows[key]["fractional_win"] - right_rows[key]["fractional_win"])
            samples.append(np.array([np.mean(v) for v in by_deal.values()]))
        if samples:
            boot = []
            for _ in range(2000):
                chosen = rng.integers(len(samples), size=len(samples))
                boot.append(np.mean([np.mean(rng.choice(samples[i], size=len(samples[i]), replace=True)) for i in chosen]))
            contrasts[name] = {"training_seed_pairs": len(samples), "left": left, "right": right,
                               "fractional_win_difference": float(np.mean([np.mean(v) for v in samples])),
                               "ci95_hierarchical_paired": np.quantile(boot, [.025,.975]).tolist()}
    state = json.loads((suite / "suite.json").read_text())
    return {"status": state["status"], "runs": rows, "models": results, "paired_contrasts": contrasts}


def figures(suite, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for i, model in enumerate(MODELS):
        color = plt.get_cmap("tab10")(i)
        labelled = False
        for folder in sorted(Path(suite).glob(f"{model}_seed*")):
            if not (folder / "training.csv").exists():
                continue
            rows = read_csv(folder / "training.csv")
            if not rows:
                continue
            x = np.array([float(r["decisions"]) for r in rows])
            window = min(100, len(rows))
            for ax, key in zip(axes.flat[:3], ("reward", "score", "loss")):
                values = np.array([float(r[key]) if r[key] else np.nan for r in rows])
                valid = np.isfinite(values).astype(float)
                numerator = np.convolve(np.nan_to_num(values), np.ones(window), "valid")
                denominator = np.convolve(valid, np.ones(window), "valid")
                smoothed = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
                ax.plot(x[window-1:], smoothed, color=color, alpha=.6, label=LABELS[model] if not labelled else None)
            val = folder / "validation.jsonl"
            if val.exists():
                data = [json.loads(line) for line in val.read_text().splitlines() if line]
                axes.flat[3].plot([r["decisions"] for r in data], [100*r["fractional_win_rate"] for r in data],
                                  color=color, alpha=.6, marker=".", label=LABELS[model] if not labelled else None)
            labelled = True
    for ax, title, ylabel in zip(axes.flat, ("Training reward (100-game rolling mean)", "Training prestige (100-game rolling mean)",
                                            "Huber loss (100-game rolling mean)", "Validation only (100 fixed games/check)"),
                                 ("Reward", "Prestige", "Loss", "Fractional wins (%)")):
        ax.set(title=title, xlabel="Learner decisions", ylabel=ylabel)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"training_curves.{ext}", dpi=180)
    plt.close(fig)
    summary = aggregate_suite(suite)
    if not summary["models"]:
        return
    names = list(summary["models"])
    means = np.array([summary["models"][m]["mean_fractional_win_rate"] * 100 for m in names])
    cis = np.array([summary["models"][m]["ci95_hierarchical_bootstrap"] for m in names]) * 100
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.bar(range(len(names)), means, color=[plt.get_cmap("tab10")(MODELS.index(m)) for m in names], alpha=.75)
    ax.errorbar(range(len(names)), means, yerr=np.stack([np.maximum(0, means-cis[:,0]), np.maximum(0, cis[:,1]-means)]), fmt="none", color="#222222", capsize=5)
    for i, m in enumerate(names):
        for rate in summary["models"][m]["seed_rates"].values():
            ax.scatter(i, 100*rate, color="#222222", zorder=3)
    ax.set(xticks=range(len(names)), xticklabels=[m.replace("ddqn", "DDQN") for m in names], ylabel="Fractional wins (%)",
           title="Held-out mixed opponents: mean across training seeds\nDots: individual seeds; bars: hierarchical bootstrap 95% interval")
    ax.grid(axis="y", alpha=.2)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"model_comparison.{ext}", dpi=180)
    plt.close(fig)


def generate(suite="checkpoints/controlled_100k_3seeds", docs="docs"):
    docs = Path(docs)
    docs.mkdir(exist_ok=True)
    suite = Path(suite)
    aggregate = aggregate_suite(suite)
    figures(suite, docs / "figures")
    original = aggregate_suite("checkpoints/all_models_5k")
    tournament_path = Path("results/tournament/tournament.csv")
    tournament = read_csv(tournament_path) if tournament_path.exists() else []
    baseline_effect = None
    selection = json.loads(Path("checkpoints/all_models_5k/selected_model.json").read_text())
    selected_name = Path(selection["checkpoint"]).parent.name
    selected_test = Path("results/tournament") / f"{selected_name}__mixed.json"
    random_test = Path("results/tournament/random__mixed.json")
    if selected_test.exists() and random_test.exists():
        baseline_effect = paired_baseline_effect(selected_test, random_test)
    probes_path = Path("results/strategy_probes.json")
    probes = json.loads(probes_path.read_text()) if probes_path.exists() else None
    qa_path = Path("results/browser_review/review.json")
    if Path("results/interactive_board_4players/review.json").exists():
        qa_path = Path("results/interactive_board_4players/review.json")
    qa = json.loads(qa_path.read_text()) if qa_path.exists() else None
    software_qa_path = Path("docs/qa_summary.json")
    software_qa = json.loads(software_qa_path.read_text()) if software_qa_path.exists() else None
    browser_modes = {}
    for players in (2, 3, 4):
        path = Path(f"results/interactive_board_{players}players/review.json")
        if not path.exists():
            path = Path(f"results/browser_review_{players}players/review.json")
        if path.exists():
            browser_modes[str(players)] = json.loads(path.read_text())
    ablations = {}
    interaction_path = Path("results/interaction_review/review.json")
    interaction = json.loads(interaction_path.read_text()) if interaction_path.exists() else None
    for name, folder in [("dense/full/mixed", "ablation_mixed_100k_seed45"),
                         ("sparse/full/mixed", "ablation_sparse_100k_seed45"),
                         ("potential/full/mixed", "ablation_potential_100k_seed45"),
                         ("dense/no-opponents/mixed", "ablation_no_opponents_100k_seed45"),
                         ("dense/full/population", "population_100k_seed45")]:
        ablations[name] = aggregate_suite(Path("checkpoints") / folder)
    from .human_results import summarize
    humans = summarize("results/human_matches", "results/human_summary.json")
    data = {"generated_at": datetime.now(timezone.utc).isoformat(), "controlled": aggregate, "original_5k": original,
            "tournament": tournament, "strategy": probes["summary"] if probes else None, "browser_qa": qa, "human_evaluation": humans,
            "ablations": ablations, "browser_player_modes": browser_modes, "selected_vs_random_paired": baseline_effect,
            "software_qa": software_qa, "direct_board_interaction": interaction}
    Path("results/report_data.json").write_text(json.dumps(data, indent=2) + "\n")
    table = ["| Model | Training seeds | Mean fractional wins | 95% hierarchical interval | Actual decisions | Optimizer steps |", "|---|---:|---:|---:|---|---|"]
    for model, result in aggregate["models"].items():
        lo, hi = result["ci95_hierarchical_bootstrap"]
        table.append(f"| {LABELS[model]} | {result['training_seeds']} | {100*result['mean_fractional_win_rate']:.2f}% | {100*lo:.2f}–{100*hi:.2f}% | {', '.join(map(str,result['actual_decisions']))} | {', '.join(map(str,result['optimizer_steps']))} |")
    old = ["| Model | Episodes | Decisions | Held-out fractional wins |", "|---|---:|---:|---:|"]
    for row in original["runs"]:
        old.append(f"| {row['model']} | {row['episodes']} | {row['decisions']} | {100*row['fractional_win_rate']:.2f}% |")
    tests = ["| Policy | Opponents | Games | Fractional wins | Mean rank | Truncated |", "|---|---|---:|---:|---:|---:|"]
    for r in tournament:
        tests.append(f"| {r['policy']} | {r['opponents']} | {r['games']} | {100*float(r['fractional_win_rate']):.2f}% | {float(r['mean_rank']):.2f} | {100*float(r['truncation_rate']):.1f}% |")
    strategy_table = ["| Policy vs mixed | Reserve conversion | Token utilization | Three-color take when available | Card prestige / spent token |", "|---|---:|---:|---:|---:|"]
    for r in tournament:
        if r["opponents"] != "mixed":
            continue
        def percent(value):
            return f"{100*float(value):.1f}%" if value else "undefined"
        efficiency = f"{float(r['card_prestige_per_token_spent']):.3f}" if r["card_prestige_per_token_spent"] else "undefined"
        strategy_table.append(f"| {r['policy']} | {percent(r['reserve_conversion'])} | {percent(r['token_utilization'])} | {percent(r['three_color_rate_when_available'])} | {efficiency} |")
    probe_table = ["| Policy | Threat probes | Denial | No-threat control denial |", "|---|---:|---:|---:|"]
    contrast_table = ["| Contrast (left minus right) | Seed pairs | Win-rate difference | 95% paired hierarchical interval |", "|---|---:|---:|---:|"]
    for name, r in aggregate.get("paired_contrasts", {}).items():
        lo, hi = r["ci95_hierarchical_paired"]
        contrast_table.append(f"| {name} | {r['training_seed_pairs']} | {100*r['fractional_win_difference']:+.2f} pp | {100*lo:+.2f} to {100*hi:+.2f} pp |")
    ablation_table = ["| Condition (M1, seed 45) | Status | Decisions | Mixed held-out fractional wins | 95% deal-bootstrap interval |", "|---|---|---:|---:|---:|"]
    for name, result in ablations.items():
        if result["runs"]:
            r = result["runs"][0]
            lo, hi = result["models"]["ddqn"]["ci95_hierarchical_bootstrap"]
            ablation_table.append(f"| {name} | {result['status']} | {r['decisions']} | {100*r['fractional_win_rate']:.2f}% | {100*lo:.2f}–{100*hi:.2f}% |")
        else:
            ablation_table.append(f"| {name} | {result['status']} | — | — | — |")
    measured_summary = "Interpretation remains provisional until every controlled run finishes."
    if aggregate["status"] == "complete" and all(m in aggregate["models"] for m in MODELS):
        rates = {m: aggregate["models"][m]["mean_fractional_win_rate"] for m in MODELS}
        direction = lambda left, right: "lower" if rates[left] < rates[right] else "higher" if rates[left] > rates[right] else "equal"
        measured_summary = ("Completed controlled mixed-test means: " + ", ".join(f"M{i+1} {100*rates[m]:.2f}%" for i,m in enumerate(MODELS)) + ". "
                            f"N-step has a {direction('ddqn-nstep','ddqn')} point estimate with uniform replay and a {direction('ddqn-per-nstep','ddqn-per')} estimate with PER. "
                            f"PER has a {direction('ddqn-per','ddqn')} point estimate at n=1 and a {direction('ddqn-per-nstep','ddqn-nstep')} estimate at n=3. "
                            "One fixed-budget endpoint and only three initialization seeds cannot establish general sample-efficiency superiority; interpret the paired intervals above.")
    if all(r["status"] == "complete" and r["runs"] for r in ablations.values()):
        measured_summary += " Separate seed-45 pilot: " + "; ".join(f"{name}: {100*r['runs'][0]['fractional_win_rate']:.2f}%" for name,r in ablations.items()) + ". These reward, observation and population effects require repeated-seed replication."
    if probes:
        for name, r in probes["summary"].items():
            probe_table.append(f"| {name} | {r['scenarios']} | {100*r['denial_rate']:.1f}% | {100*r['control_denial_rate']:.1f}% |")
    text = f"""# Splendor RL Arena — laporan implementasi dan eksperimen

Generated from local artifacts: {data['generated_at']}. Rerun `python -m experiments.report` to refresh. This report preserves negative outcomes and missing evidence.

## Hasil dan batas kesimpulan

Engine, masked DDQN M1–M4, training/resume, frozen opponent pool, strategy diagnostics, authoritative private multiplayer, browser client, and reproducible reporting are implemented. The web supports **2–4 total players with exactly one AI**, per the user's clarification. Controlled suite status: **{aggregate['status']}**. Original 5k suite status: **{original['status']}**. Browser QA: **{qa['status'] if qa else 'not yet observed'}**. Completed consenting human games: **{humans['completed_human_games']}** (human study explicitly deferred).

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

{chr(10).join(table)}

![Training and validation curves](figures/training_curves.png)

![Held-out model comparison](figures/model_comparison.png)

Curves show individual seed traces. Training reward/loss rolling means are separate from fixed validation win rates. PDF copies are available beside PNG figures. Metrics and all test match records remain in the run folders.

### Original 5k pilot

{chr(10).join(old)}

## T1–T6 frozen tournament

T1 random, T2 greedy, T3 economic, T4 competitive, T5 mixed, T6 held-out frozen RL endpoint. All policies use identical deal seeds starting at 3,000,000 and rotate through all four seats. Baselines are evaluated alongside all four original pilot checkpoints. T6 uses the non-validation-selected final M4 endpoint, excluded from population training; it shares algorithm lineage with the original pilot and is not an independently trained external agent. This is an opponent-generalization probe.

Completed combinations currently recorded: **{len(tournament)}**. Detailed per-action strategy counters and deal-bootstrap intervals are in `results/tournament/*.json`; the compact table is below.

{chr(10).join(tests)}

The original validation-selected serving policy ({selected_name}) versus random on identical T5 mixed-opponent deals: {json.dumps(baseline_effect) if baseline_effect else 'not yet available'}. The interval resamples whole deal clusters, preserving the four seat rotations and paired policy differences. A positive point estimate alone does not establish improvement; inspect whether its uncertainty includes zero. This comparison was specified using validation selection, not the largest final-test result.

## Strategi dan counterfactual

Metrics: bought-reserves/all-reserve-actions; tokens spent/tokens received; returns separately; three-color take rate only when a three-color take was legal; purchased-card prestige/tokens spent; zero-cost purchases separately; bonuses by round; final bonus colors and prestige. Undefined ratios are null rather than zero. Prestige/token includes card prestige and excludes noble points.

{chr(10).join(strategy_table)}

Detailed counters and zero-cost purchases are retained in each JSON summary. A lower TD loss does not imply better decisions; training prestige, validation wins, frozen tests and behavior must be read alongside it. Passing rule/target/replay tests establishes execution correctness, not competitive strength.

Blocking probes require one visible immediate winning target for the next opponent, a legal denial, and a token-taking alternative. The script first searches up to 100 valid heuristic games, then fills missing probes with invariant-valid constructed scarce-color threats, varying color, observer seat, deal and nobles. Sources are counted explicitly in `results/strategy_probes.json`; constructed probes are a narrow fixture family rather than a representative game-state sample. No assumption of a reachable identical history is made. Controls replace scoring purchased cards with same-bonus zero-point cards from their proper-tier decks and return replaced cards to their own-tier decks, preserving card uniqueness, bonus counts, score correctness and token conservation. Deck counts can change, so these controls are not a pure score-feature intervention. A refill can reveal another threat; actual post-denial threat counts are reported. Deterministic economic rollouts use the same saved deck for the policy action, reference denial and non-denial alternative. These do not establish optimal blocking or intent, and a denial may delay a loss without improving eventual win rate.

{chr(10).join(probe_table)}

Actual probe source counts: {json.dumps(probes.get('scenario_sources', {})) if probes else 'not yet available'}. Probes are retained only when reference denial improves the observer's fractional win over the token-taking alternative under the predeclared deterministic economic continuation. Constructed scarce-color probes give the observer 12 prestige and a one-token deficit on the threatened four-point card; reservation supplies the gold to buy it on the next turn. This is deliberate curation of a beneficial blocking opportunity, not evidence about how frequently such opportunities arise. Reported rollout outcomes and threat counts expose the continuation assumptions.

## RQ dan kesimpulan yang dapat dipertanggungjawabkan

The following separate single-seed ablations match M1, initialization seed 45, nominal 100k decisions, common held-out mixed test deals and shared settings. Each changes only the named factor relative to dense/full/mixed. The population manifest uses 10% random, 15% greedy, 15% economic, 20% competitive and 40% a frozen final M1 endpoint. No evaluation-selected best checkpoint enters the training pool. These exploratory pilots do not replace repeated-seed ablations.

{chr(10).join(ablation_table)}

Controlled algorithm effects preserve both training-seed pairs and identical held-out deal/seat pairs:

{chr(10).join(contrast_table)}

Intervals are exploratory and uncorrected for these five contrasts. They describe this fixed reward, network, corpus and opponent mixture; they do not establish human-level play or performance under other player counts.

{measured_summary}

- RQ1/RQ2: n-step and PER are isolated by M1–M4 under the controlled budget. Use the seed results and uncertainty above; higher numerical win rate alone does not establish superiority.
- RQ3: frozen historical population sampling is implemented with immutable checksum-verified endpoints, sampled per episode. Optional pilot settings and results are stored separately; a code smoke is not evidence that population training improves generalization.
- RQ4: no-opponent observation ablation is supported at the same 397 dimensions. Blocking probes and matched controls are behavioral measurements; only a matched-budget trained ablation can establish an observation effect.
- RQ5: the user deferred the three-human study. Any incidental consenting practice games ({humans['completed_human_games']} currently completed) are grouped by player count/checkpoint and are not a controlled three-human evaluation. Automated browser seats are excluded. Human-level competitiveness cannot be concluded.

## Online demo dan QA

`python -m backend --host 0.0.0.0 --port 8000` runs the shared engine and loads the frozen selected checkpoint once. Open `http://localhost:8000`; choose 2, 3 or 4 total players. There is always exactly one AI; solo play needs only the user's browser. Multiplayer friends use the host's LAN IP and shared room code. The chosen human count must connect and mark ready/consent before start. The UI shows all twelve market slots, deck counts, active nobles, tokens, bonuses, own reserves, known public reserves, legal controls, phase, turn, results and model hash.

Classic setup: 2 players = 4 tokens/color + 3 nobles; 3 players = 5 tokens/color + 4 nobles; 4 players = 7 tokens/color + 5 nobles; all retain 5 gold. Only active seats take turns and rank at game end. Missing opponent/noble slots are zero-filled in the existing 397-feature input. Four-player checkpoint compatibility is preserved, but the model was not trained for 2/3-player dynamics; no strength claim is made for those modes. See [the publisher rulebook setup](https://cdn.svc.asmodee.net/production-spacecowboys/uploads/2025/10/SCSPL01EN_SPLENDOR_RULES_LIGHT.pdf).

Server validation covers seat authorization, turn ownership, state version, legal phase/action and duplicate request IDs under per-room locks. Blind reserve identities and deck order never enter other clients' snapshots or public logs. WebSocket authentication travels in the first message rather than the URL. Disconnect pauses the match; refresh with sessionStorage seat credential reconnects and resyncs. There is no heuristic fallback on AI failure; it pauses and excludes the match. Runtime rooms are in memory; a server restart ends active rooms, while JSONL logs remain. This is a local/LAN MVP, not a persistent internet service.

Browser verification: {json.dumps(qa, ensure_ascii=False) if qa else 'No completed browser QA artifact yet.'}

The client now exposes the physical board rather than enumerated legal-action choices. Players click individual bank tokens, remove choice chips, inspect any market/reserved card (including unaffordable ones), select buy/reserve intentions, and explicitly confirm from a persistent preview tray. Payment and bonus discounts are visible. Blind reserves use the deck, returns use owned tokens, and noble choices use noble tiles. Invalid/incomplete plans remain visible with reasons and cannot be submitted. No engine, checkpoint or action-schema change was needed.

Focused interaction QA: {json.dumps(interaction, ensure_ascii=False) if interaction else 'not yet observed'}. The noble phase fixture is frontend-only and never submitted as a real game; all other listed gameplay transitions use the actual authoritative engine. These checks are not human-evaluation evidence.

Post-change browser QA for each selectable mode: {json.dumps({k: {'status': v['status'], 'ai_count': v['ai_count'], 'turns': v['result']['turns'], 'page_errors': v['page_errors']} for k, v in browser_modes.items()}, ensure_ascii=False)}. All use actual selected-checkpoint inference and UI clicks; current screenshots and reviews remain under `results/interactive_board_{{2,3,4}}players/`, with earlier versions preserved under `results/browser_review_{{2,3,4}}players/`.

`results/automated_browser_qa` and `results/browser_review*` contain explicitly labeled automation. Any real consenting matches go to `results/human_matches`; `python -m experiments.human_results` excludes incomplete, capped, automated and AI-failure matches, and groups results by player count and model. No names or credentials are recorded. Human experience is optional and categorical. The AI seat is randomized per room. The user deferred the human study; practice play is usable without organizing three human participants.

## Reproduksi dan integritas

Durable final QA summary: {json.dumps(software_qa) if software_qa else 'pending the final artifact-completion check; current pytest evidence is in results/qa/pytest.xml'}.

Use the existing `collage` environment. See README and TRAINING.md for exact commands. All generated weights, detailed logs and test records are local and Git-ignored; the report and export figures are repository documentation. `results/report_data.json` is the machine-readable source for this report. Repeat the report command after all suites finish; do not mistake an intermediate report for a completed run.

Rules and numeric-data provenance are in RULES_AND_DATA.md. Independent digital noble definitions can be cross-checked; a physical-tile photo audit requires actual photographs and is not implied by structural or digital agreement. No publisher artwork or third-party engine code is included. Deterministic colored-before-gold payment, forced pass only with no move, artificial terminal cap, and zero sparse reward for unresolved shared wins are simulator conventions.

## Remaining external evidence

Human evaluation is deferred at the user's request. A physical noble-tile photo audit is not claimed; independent digital definitions were checked. These are potential future evidence, not blockers for the requested software scope. Automated matches never substitute for human results.
"""
    (docs / "REPORT.md").write_text(text)
    (docs / "experiment_summary.json").write_text(json.dumps({"controlled": aggregate, "original_5k": original}, indent=2) + "\n")
    print(f"Wrote {docs / 'REPORT.md'}; controlled suite: {aggregate['status']}; human games: {humans['completed_human_games']}")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, default=Path("checkpoints/controlled_100k_3seeds"))
    p.add_argument("--docs", type=Path, default=Path("docs"))
    args = p.parse_args()
    generate(args.suite, args.docs)


if __name__ == "__main__":
    main()
