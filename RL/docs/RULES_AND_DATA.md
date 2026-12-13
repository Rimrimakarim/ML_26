# Frozen MVP rules and schemas

The supplied GDD remains the design source. This implementation targets classic four-player Splendor, without expansions. Rule reference: [publisher English rulebook](https://cdn.svc.asmodee.net/production-asmodeeca/uploads/2022/01/SCSPL01EN_SPLENDOR_RULES_LIGHT.pdf). The setup, token actions, reserve/gold rules, discounts, noble choice, final-round completion and fewest-cards tiebreak were checked against its published text on 2026-12-03. No official artwork is included.

User-requested online extension (2026-12-12): total players can be 2, 3 or 4, always with exactly one AI. The [current publisher rulebook](https://cdn.svc.asmodee.net/production-spacecowboys/uploads/2025/10/SCSPL01EN_SPLENDOR_RULES_LIGHT.pdf), setup on page 2, confirms colored-token banks 4/5/7 and noble counts 3/4/5 for 2/3/4 players; five gold remains in every mode. The engine creates only active players and completes a round across that active count. Observation schema v1 still has three opponent blocks and five noble slots; absent slots are zero-filled. Original four-player ordering, normalization, seeded setup and training semantics are unchanged. Two/three-player inference is a compatibility extension, not a model trained or benchmarked for those counts.

Conventions frozen for schema `splendor-v1`:

- Color order: white, blue, green, red, black, gold. Four players, seven of each colored token, five gold; 40/30/20 cards; five sampled nobles.
- Three different colors when three or more are available. When fewer than three colors remain, a nonempty smaller selection is legal, including one color when two remain. Gold is never drawn by a token action. Two of one color requires at least four in the bank before drawing.
- Deterministic payment uses discounts, then colored tokens, then gold. The official rules also allow choosing gold while retaining a colored token. The 72-action MVP deliberately restricts that payment choice; evaluation describes this simulator convention.
- Token returns occur before noble resolution. Return one token per subdecision until total is at most ten. One eligible noble resolves automatically; multiple eligible nobles require a choice. Noble slots and reserve slots stay fixed; empty slots do not compact.
- Publicly reserved cards remain known in their slot to all observers; blind reserves remain hidden until purchased. All players are assumed to have observed the match from the start.
- Reaching 15 ends the round, after equal turns for all seats. Score then fewest purchased development cards resolves rank; remaining ties share the victory. Artificial caps occur only after a full round and have no winners.
- Pass is legal only when no other primary action exists. This is a simulator convention.
- One hundred rounds is the default cap. It is an artificial terminal cutoff with zero bootstrap and zero sparse reward; it is logged as truncation. No cap is counted as a win.
- Each learner decision, including return/noble choice, is one discount step. Opponent decisions run internally until the same learner acts again. N-step accumulation flushes at termination or truncation.
- Sparse reward: unique winner +1, losers -1; a shared victory is treated as an unresolved draw with zero reward for every seat. Fractional wins are reported separately. Dense reward adds .03 times own prestige change and .01 times own purchased-card change. No reserve or gem accumulation reward.

## Observation and action schema

The GDD's 397-feature observation and 72 action IDs are implemented exactly in group order. Player order is clockwise relative to observer. Own reserves start at offset 13; opponent summaries 49; opponent reserve slots 91; visible cards 208; nobles 352; bank 382; decks 388; context 391. Unknown opponent reserves contain presence=1, known=0, all identity features zero. An off-turn legal mask is all false. Terminal masks are all false.

Scales: player tokens /10, bonuses /18 (18 cards of each bonus color in the complete deck), player prestige /30, purchased count /90, reserve count /3; card prestige /5, cost /7, noble requirements /4; bank colors /7 and gold /5; remaining decks /40, /30, /20; relative first seat /3 and round /100. Values are finite but are not clipped: prestige can exceed 30 and custom round caps can exceed 100. Context phase is primary/return/noble. The same network is used for every model: 397 → 256 ReLU → 256 ReLU → 72.

## Numeric data provenance

`data/cards.json` and `data/nobles.json` contain numeric gameplay facts only, converted from [inhabae/Splendor-Ref](https://github.com/inhabae/Splendor-Ref), downloaded 2026-12-03. Card costs, bonus, tier, and points for all 90 cards were independently compared as a complete set with [anicolao/splendor's photo-verified transcription](https://github.com/anicolao/splendor/blob/main/data/verified_card_properties.csv); all 90 match. The comparison source is GPL-3.0; no implementation code or artwork from either repository was copied. Splendor-Ref did not advertise a license in the inspected listing; no license grant for its material is assumed. Review redistribution/licensing before publishing a game or assets. Noble definitions currently have structural validation but have not been independently compared against photographs of all ten physical tiles.

SHA-256 hashes of the downloaded reference files are recorded in `data/provenance.json`. IDs preserve the JSON reference ordering. Runtime requires no network access. This is a private research implementation, unaffiliated with the publisher.

On 2026-12-12, `python -m tools.audit_data` independently checked the numeric set of all 90 cards against the photo-verified CSV again and all ten noble definitions against [cestpasphoto/alpha-zero-general's Splendor definitions](https://github.com/cestpasphoto/alpha-zero-general/blob/master/splendor/SplendorLogic.py). All matched. The tool parses the remote source as syntax and extracts only numeric data; it never executes that code or copies the engine. Source checksums and results are stored in `docs/data_audit.json`. This is an independent **digital** cross-check, not an audit of ten physical tile photographs. The physical-photo limitation remains explicit.

Potential reward R3 is implemented per learner decision as `terminal + gamma*Phi(next)-Phi(current)`, with `Phi=.03*own_score+.01*purchased_count-.02*(highest_opponent_score-own_score)` and terminal/cap potential zero. Its gamma matches replay's gamma; discounted shaping telescopes in tests. The `no-opponents` ablation zeros offsets `[49:208]` for the learner during training, validation, checkpoint inference and final evaluation, retaining 397 features. Other players still receive their legal full observations.
