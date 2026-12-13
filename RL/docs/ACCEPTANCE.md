# Acceptance gates and external evidence

The GDD remains unchanged. This file distinguishes implemented software from measured research outcomes.

The current client uses direct board interaction: individually selected bank tokens, clickable cards/decks/nobles, inspectable payment and discounts, a preview tray, cancellation and explicit confirmation. `results/interaction_review/review.json` records nine focused checks; `results/interactive_board_{2,3,4}players/` records completed games with the new controls. No game action is sent merely by inspecting a card or selecting tokens. Planning can be incomplete/invalid and remains visible with a reason; the existing server still validates submitted actions.

| Gate | Implementation / evidence |
|---|---|
| Valid complete four-seat games | Engine invariants, deterministic snapshots, action/payment/final-round tests |
| Information hiding | 397-feature observation tests plus independently redacted web snapshots; no deck order or blind reserve identity leaks |
| DDQN / PER / n-step correctness | Numeric targets, terminal flush, legal masks, finite loss, exact resume tests |
| Original training | Four models × 5,000 completed games, seed 42; independent 1,000-game tests per model |
| Controlled repeated-seed comparison | `checkpoints/controlled_100k_3seeds/suite.json`; 100k nominal learner decisions per model/seed, actual counts reported |
| Frozen historical opponents | Hashed non-validation-selected endpoints; fixed per-match sampling; separate held-out M4 endpoint |
| Reward/observation/population probes | Separate matched seed-45, 100k-decision pilots; exploratory single-seed results |
| T1–T6 evaluation | `results/tournament/`, 1,000 games per combination, same deals/seat rotations, original pilot models plus baselines |
| Strategy metrics and blocking probes | Action counters, zero-denominator nulls, 40 valid-state probes, controls and deterministic counterfactual continuations |
| Authoritative online room | Choose 2–4 total players with exactly one AI; classic 4/5/7 colored-token banks and 3/4/5 nobles; FastAPI/WS authorization, strict actions, room locks, version and duplicate checks |
| Reconnect and AI secondary decisions | Disconnect pause, session reconnect, bounded AI return/noble loop; AI failures pause and invalidate evaluation |
| Complete browser matches | `results/browser_review_2players`, `browser_review_3players`, `browser_review_4players`: all three modes completed with exactly one real selected checkpoint AI, isolated contexts, UI clicks, reload, desktop/mobile, full results |
| Numeric dataset | 90 cards + 10 nobles agree with independent digital definitions; hashes and method in `data_audit.json` |
| Human demo | Deferred by the user on 2026-12-12; excluded from current delivery requirements. Automation never counts as human evidence |
| Competitive improvement | Must be established by reported metrics and uncertainty, not by completing training or implementation |
| Physical noble-photo audit | Not performed; digital agreement does not verify the user's physical edition |

The requested software supports one to three humans and exactly one AI. The research model comparison remains four-player; two/three-player strength is unmeasured. A competitive improvement claim requires evidence, regardless of software completion. Active rooms are not restored after a server restart. Room codes and per-seat tokens are local/LAN access controls; no public hosting was required or performed.

Run `python -m pytest -q` for automated checks. For optional browser QA, install Playwright and Chromium, run `python -m backend --automated-qa --port 8765`, then `python -m tools.browser_review` in another terminal. Those games are explicitly ineligible for human evaluation. Never run the automation against the normal human-log server.
