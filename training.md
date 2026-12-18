# How the training works

Describes the current code (`Training.c`, `Simulation.c`, `NeuralLogic.c`). The named constants are `DEF_*` defaults in `Config.h`; the live values are fields of `sim_config` (runtime-adjustable in the dashboard's parameter view).

## Overview

- **Network:** encoder -> GRU -> output (see "Network"). The GRU state is each agent's memory and is carried from step to step; it is trained with truncated backpropagation through time (BPTT).
- **Tribes (Sippen).** The agents of a group (hunters, preys) share a few networks: agent `i` uses and trains the network of its tribe (`brain_slot(i)`, round robin over the first `sippen_count()` networks of the group). Preys form `count / sippen_min_agents` tribes, hunters `hunter_count / hunter_sippen_min` (default 1, so few hunters still get PBT), at most `SIPPEN_MAX` (8), at least 1. Networks are persistent from epoch to epoch.
- **Reinforcement learning** inside every epoch: policy gradient. Without critic (`use_critic` off, default) the advantage is the n-step return minus a running mean per agent. With critic, each tribe has a **separate critic net** (`critics[]`, own encoder of `critic_hidden` and own GRU of `critic_memory`, own Adam with the tribe's learning rate). Its input is the agent's observation plus the actor's GRU state before the step (first `critic_mem_in` values), so it knows what the agent remembers; no gradient flows from the critic into the actor. Evolution copies the critic with its tribe; checkpoints do not store critics (they restart after loading).
- **Population Based Training (PBT).** Every tribe has its own hyperparameters (`tribe_hparams`): learning rate, Adam betas, gamma, exploration std, GAE window, GAE lambda, BPTT window, batch size, gradient clip, advantage EMA, z-clip, weight-mutation strength. Rewards are deliberately not mutated, so the score measures the same goal for every tribe.
- **Evolution = PBT exploit/explore** every `STICHPROBEN_GROESSE` (8) scored epochs per group: the worst `MERZ_FAKTOR` (25 %, but at least one as soon as a group has 2 tribes) are replaced by copies of better tribes (weights, Adam moments, hyperparameters); the copied hyperparameters are then perturbed. A group with only one tribe has no evolution, only RL.
- **Growth when learning stalls.** The networks start small (`nn_hidden` 8, 2 layers, `nn_memory` 8). Every `anchor_eval_every` epochs one group is tested against a frozen *anchor* opponent; when that score stops improving (plateau), the networks change shape (see "Anchors, plateau and growth"). Growing never changes what a network computes at that moment (Net2Net).
- **Hall of fame (HOF).** At each generation end the best tribe's network is stored (`HOF_SIZE` slots, then random replacement), with that tribe's exploration std. The HOF is only an opponent pool: in `HOF_EPOCH_PROBABILITY` (25 %) of the epochs one group plays entirely with frozen HOF brains, so the other group keeps training against old strategies. HOF networks grow along with the tribes.

## One epoch

1. Random positions, zero velocity, GRU state zero.
2. If a "(PBT-Start)" parameter was edited in the GUI, all tribes take over that value (otherwise the evolved values stay). Step limit schedule: linear from `START_STEPS_PER_EPOCH` to `MAX_STEPS_PER_EPOCH` until `step_ramp_epochs` (formerly "Action-STD Cutoff Epoche"; old config files with `action_std_cutoff_epoch` are still read).
3. Epoch kind: normal, HOF hunters or HOF preys. Frozen agents act but do not learn and are not scored.
4. Step loop until the step limit or until all preys are caught: simulation step, then training step.
5. Remaining history is trained, partial batches are applied, then fitness, (at generation end) evolution, and (every `grow_every_epochs`) growth.

## Simulation step

- **Observation (134 inputs):** `NN_NEIGHBOURS` = 32 neighbour slots x (closeness vector x/y, velocity x/y), 4 wall distances, own velocity x/y. (The 4 memory inputs are gone; memory is the GRU state.) In **Everything-Mode** (`everything_mode`, restart) the neighbour slots are replaced by `agent_input_cap` fixed slots, one per agent index (hunters first, then preys), same 4 values each, closeness normalised by the arena diagonal instead of the sight radius (no sight limit); dead/self/unborn slots are zero. The cap also bounds `count_agents` and prey splitting. Wall/velocity tail unchanged, at offset `4 x cap`. Hunters see up to 27 preys (slots 0-26) and 5 other hunters (27-31); preys see up to 5 hunters (0-4) and 27 fellow preys (5-31), always (the old team switch is gone). Within each range the nearest visible ones, sorted by distance. With `sticky_slots` (off by default) a neighbour that stays among the chosen keeps its slot instead. Sight radius: `SIGHT_RADIUS` for preys, `SIGHT_RADIUS` x `HUNTER_SIGHT_FACTOR` (default 1.2, set in the start-up window) for hunters. Wall distances use the own radius too. Closeness vector = unit direction to the neighbour x (1 - distance / own sight radius), so a neighbour at the edge of sight looks like an empty slot. Neighbour velocities are absolute, not relative to the own velocity (see "What was wrong", point 4).
- **Action (2 tanh outputs):** wish velocity x/y (length clipped to 1 = top speed). Executed action = mean + Gaussian noise with the std of the agent's tribe (or of the HOF champion), clamped.
- **Inertia:** per step the velocity moves towards the wish velocity by at most `AGILITY` x top speed (`HUNTER_AGILITY` 0.2, `PREY_AGILITY` 0.7). Hunters are faster (default 600 vs 500) but turn in wide curves at full speed; preys are slower but can dodge. Hitting a wall removes the velocity component into the wall.
- **Prey splitting:** a prey that no hunter has seen for `PREY_SPLIT_STEPS` steps (default 150, runtime setting `prey_split_steps`, 0 = off; "seen" uses the hunter sight radius) multiplies while fewer than "Max. Agenten" (`agent_input_cap`) agents are alive, in every mode. The child takes the slot of a dead clone whose history is already trained, otherwise it is appended; start slots are never reused. It appears 2 body radii away and inherits velocity, GRU state, advantage scale and tribe, and acts with the tribe net (no private mutated copy any more: its experience must come from the net it trains, otherwise the gradient is wrong). At the epoch end `COUNT_AGENTS` returns to `COUNT_AGENTS_BASE`; the clones are gone. Clones train their tribe's network like everyone else; fitness and evolution are computed for the original agents only, but each original is credited with all its descendants (see Fitness). Catch rate = caught / (initial + born); the console line shows "Geboren". Exponential growth hits the cap quickly if hunters lose sight of preys (in a test with 100 agents it took about 500 steps), so a smaller base count or a larger split time may be needed.
- **Catching:** a prey is caught if a hunter came within `EAT_TOLERANCE` at any point of the step (swept test on the relative movement).

In the arena window a prey seen by a hunter is yellow if it does not see that hunter (hunter sees further than the prey), red if both see each other, light blue if unseen.

`SIGHT_RADIUS` must be several times the distance covered per step (`MAX_SPEED * DT`), otherwise an opponent arrives before it can be reacted to.

### Rewards (all of order 1)

Both:
- `-WALL_PENALTY` x (distance blocked by the wall / max distance per step).

Hunter:
- `-STEP_REWARD` per step.
- per catch: `CATCH_REWARD` + `RARITY_BONUS` x (fraction of preys already caught) + `ASSIST_BONUS` x sight contacts of *other* hunters with that prey (max `ASSIST_CAP`) + `FIRST_CONTACT_BONUS` if caught on the catcher's first sight contact.

Prey:
- `+STEP_REWARD` per step alive.
- when caught: `-(CATCH_REWARD + RARITY_BONUS x (fraction still alive) + FIRST_CONTACT_BONUS if caught on first contact)`.

The **score** of an agent is the sum of these rewards over the epoch.

**Shaping** (learning aid, not part of the score): potential `Phi` = closeness to the nearest visible opponent (hunters `+`, preys `-`); extra reward `SHAPING_REWARD x (gamma Phi_new - Phi_old)`. Potential-based, so it does not change which strategy is optimal; gamma is the agent's tribe gamma. With a bootstrapping critic the telescoping of the shaping terms works again (without one, the drop in closeness right after a catch cost the catching actions about -0.5 within the n-step window).

## Network

`NeuralLogic.c`. Every `neural_net` carries its own shape (`net->L`), so tribes can differ. Encoder: layer 0 is `x0 = tanh(W_in input + b)`, every further layer is residual, `x_l = x_(l-1) + tanh(W_l x_(l-1) + b_l)` (`nn_layers` layers of width `nn_hidden`); residual weights start small. GRU with `nn_memory` units on top of the last encoder layer: z = sig(Wz x + Uz h + bz), r = sig(Wr x + Ur h + br), n = tanh(Wn x + r * (Un h) + bn), h' = (1 - z) n + z h. Output: 2 tanh units from h'. Each agent keeps its own h (`arena.agent_h`); it starts at zero every epoch. `nn_check.c` tests the gradients numerically and checks that growing keeps the network's outputs unchanged (shrinking is only approximate; its deviation is printed).

## Switches tested December 2026

`use_critic` (default off) and `sticky_slots` (default off). Ablation, seed 1, 300 epochs, 3 hunters (speed 700, agility 0.7) vs. 10 team preys (550, 0.3), split 50, cap 100, net 28x2 GRU 16; benchmark = trained hunters vs. scripted fleeing preys, noise-free (scripted vs. scripted: 0.70):

| critic | slots | hunter benchmark | catch rate last 50 epochs |
|---|---|---|---|
| off | by distance | 0.362 | 86% |
| off | sticky | 0.175 | 59% |
| on | by distance | 0.112 | 13% |
| on | sticky | 0.191 | 35% |

The shared-net critic hurt the hunters most (hunter critic explained variance only ~0.2; its loss shares encoder and GRU with the actor). Sticky slots hurt without critic: "slot 0 = nearest prey" is a very useful simplification. Without the critic the advantage is the n-step return (no bootstrap) minus a running mean per agent, as before.

Note: single-seed results vary a lot (the same configuration as "off / by distance" scored 0.132 on another run), so the table above is only a hint.

Second test (separate critic with PopArt normalisation, 32 neighbour slots, 5 hunters as fast as the preys at 550 but more agile, team share 0.5, 2 seeds x 200 epochs; scripted vs. scripted: 0.50):

| critic | hunter benchmark (seed 1 / 2) | prey benchmark | catch rate last 50 epochs |
|---|---|---|---|
| off | 0.066 / 0.135 | 0.203 / 0.456 | 69.7% / 43.1% |
| on | 0.008 / 0.049 | 0.145 / 0.314 | 38.4% / 43.9% |

The critic is still worse for both groups in both seeds and costs ~40% more time. PopArt raised the hunter critic's mean explained variance from 0.24 to 0.36, but it still cannot predict catch bursts; part of a catch's reward (rarity bonus, first-contact bonus) depends on things the hunter does not observe.

Third test (bonuses off: rarity, first contact and assist = 0; otherwise as the second test; 2 seeds x 150 epochs):

| training | hunter benchmark (seed 1 / 2) | prey benchmark | catch rate last 50 epochs | critic explained variance hunters / preys | time |
|---|---|---|---|---|---|
| critic, online | 0.220 / 0.001 | 0.159 / 0.268 | 56% / 52% | 0.35-0.45 / 0.51-0.64 | ~620 s |
| PPO | 0.004 / 0.000 | 0.164 / 0.151 | 42% / 31% | 0.57-0.75 / 0.83-0.87 | ~1160 s |

PPO makes the critic work (fresh values over whole rollouts), but in 150 epochs the policies did not learn better and it costs about twice the time. The hunter benchmark is very noisy (0.22 vs 0.001 between seeds of the same setup).

Fourth test (bonuses 0 everywhere; 5 hunters vs. 10 preys at 550, agility 0.7/0.3, split 50, cap 100, net 32x2 GRU 16; 150 epochs; scripted vs. scripted 0.50 without and 0.42 with action repeat). "Old" = decision every step, tribes with PBT inside the arena (1 hunter / 1 prey per tribe), online policy gradient, shaping 0.5, catch share 0.5. "New" = action repeat 8, one net per role in a single arena (no selection), synchronous PPO with critic, shaping 0, team reward.

| setup | seeds | hunter benchmark | prey benchmark | catch rate last 50 | time |
|---|---|---|---|---|---|
| old | 1 / 2 | 0.000 / 0.210 | 0.368 / 0.275 | 36% / 81% | ~350 s |
| new | 1 / 2 | 0.000 / 0.000 | 0.119 / 0.140 | 6% / 7% | ~280 s |
| new + shaping 0.5 | 1 / 2 | 0.000 / 0.000 | 0.107 / 0.122 | 17% / 11% | ~135 s |
| new + shaping, 400 epochs | 1 | 0.000 | 0.113 | 5% | 403 s |
| new + shaping, without PPO | 1 | 0.000 | 0.136 | 31% | 62 s |
| new + shaping, without action repeat | 1 | 0.000 | 0.175 | 27% | 1034 s |

All new variants are weaker, with or without PPO, action repeat or shaping, and more epochs do not help. What they share is one net per role without any selection. The tribe PBT inside the arena did real work, especially for the preys, whose RL signal is sparse (+0.001 per step, -1 on death). Therefore `role_shared_nets` is off by default; PPO and action repeat also run with tribes. Fifth test, exploration arena: 600 x 600 (sight 120 / 144 stays, so most of the map is out of view and preys proliferate unseen), hunters 700 vs. preys 550, agility 0.7 / 0.3, 4000 steps per epoch, 5 hunters + 10 preys, split 50, cap 100, bonuses 0, 150 epochs. Scripted vs. scripted: hunters 0.71.

| setup | hunter benchmark | prey benchmark | catch rate last 50 | preys born per epoch | time |
|---|---|---|---|---|---|
| old (seed 1 / 2) | 0.172 / 0.166 | 0.224 / 0.251 | 58% / 67% | ~200 | ~1050 s |
| new, one net per role, PBT over 4 arenas (seed 1) | 0.000 in all 4 arenas | 0.178-0.207 | - | - | 2389 s |

The old setup works well here (hunters catch, preys regrow at ~200 births per epoch). With the new setup the hunters of all four arenas never caught a scripted prey, so their fitness was always tied at 0 and PBT had nothing to select. In every new variant so far the hunters failed this way; what all of them share are the hunter team reward and one shared hunter net. Most likely cause: with 5 hunters sharing every reward, a single hunter's action barely changes its own return (credit assignment), and the shared net removed the selection that kept good individual hunters. Not yet isolated.

Sixth test, same arena, old setup (tribes, individual rewards, shaping 0.5) plus the new pieces, seed 1, 150 epochs:

| setup | hunter benchmark | prey benchmark | catch rate last 50 | preys born | time |
|---|---|---|---|---|---|
| old (seed 1 / 2, fifth test) | 0.172 / 0.166 | 0.224 / 0.251 | 58% / 67% | ~200 | ~1050 s |
| old + action repeat 8 | 0.017 | 0.234 | 48% | 183 | 159 s |
| old + action repeat 8 + PPO | 0.000 | 0.169 | 39% | 146 | 538 s |

PPO is worse for both roles and slower; it stays available but is off by default. Action repeat keeps the preys as good and is 6.6x faster, but the hunters are clearly weaker per epoch (coarser steering in the final approach). Default back to 1; open question: action repeat with ~1000 epochs (same compute as 150 old epochs).

## Training step

- **History:** every learning agent stores input, GRU state before the step, mean, action, reward and terminal flag in a ring buffer (`hist_*`, capacity = largest `rl_n_step + bptt_steps + 1` of all tribes).
- **Advantage (GAE):** step t is ready once its `rl_n_step` rewards and the value after them are in. delta_k = r_k + gamma V(k+1) - V(k) (V = 0 after a terminal step: prey caught or all caught), A_t = sum over at most `rl_n_step` steps of (gamma lambda)^k delta_(t+k). The critic bootstraps everything beyond, so the horizon is about 1/(1-gamma), not n. The step limit is not terminal: at the epoch end the last step without successor uses V(k) for V(k+1).
- **Trust in the critic** is set by lambda alone (mutated by PBT): lambda near 1 = mostly real rewards, lower = more bootstrap. There is no warm-up switch (a first version had one; hunter critics rarely passed it and then trained on ~50-step real returns, which are very noisy). Explained variance per tribe (`critic_ev`) is only displayed (dashboard chart "Critic-Qualitaet").
- **Critic loss:** own BPTT pass over the same window from the critic's stored GRU state (`hist_ch`), on **normalised** targets (PopArt per tribe: running mean `critic_mu` and second moment `critic_nu` with rate `critic_norm_rate` per sample; V = mu + sigma x output; when mu/sigma move, the value output layer is rescaled so V stays the same). Errors are clipped at `critic_huber` standard deviations. Reason: hunter returns are heavy-tailed (each catch up to ~4, spread jumps from ~0.2 to 2-6 when catches cluster); with plain squared error those few spikes dominated and the critic kept chasing the drifting scale.
- **PPO (`ppo`, default off, implies the critic), synchronous per role:** every learning agent of a role collects decisions; as soon as the role has `ppo_batch` (2048) decisions or one agent has `ppo_rollout` (128), the role is updated: the critic recomputes the values of each agent's rollout from its stored GRU state, GAE (gamma, lambda) runs backwards over each rollout (the last decision stays as bootstrap row unless the agent died or the epoch ended), advantages are normalised over the whole batch (mean/std, clipped to +-`advantage_clip`), then `ppo_epochs` (4) passes over the batch, each split into `ppo_minibatches` (4) minibatches of agents, with one Adam step per minibatch (actor: clipped surrogate with ratio pi_new/pi_old for the fixed-std Gaussian, `ppo_clip` 0.2; critic: normalised targets, Huber). At the epoch end both roles are updated with everything left.
- **Action repeat (`action_repeat`, default 1, i.e. off):** with k > 1 an agent decides every 8 simulation steps and holds the action; the rewards of those steps are summed into one transition. GRU, gamma, GAE and BPTT therefore work on decisions: gamma 0.99 reaches ~800 steps (~440 units at speed 550), a BPTT window of 8 covers 64 steps. Before, an 8-step horizon covered ~4.4 units of movement, far less than any pursuit or search takes.
- **One net per role (`role_shared_nets`, default off):** all hunters share one actor (and critic), all preys another; no tribes and no PBT inside the arena (the hall of fame and anchor tests stay). Meant for PBT across arenas (below); in a single arena it removes all selection, which made both roles clearly weaker in the test below.
- **PBT across arenas (`pop_size` > 1, Model/Population.c, headless only so far):** `pop_size` independent arenas, each with its own nets and hyperparameters (start values spread like the tribes before). Every `pop_every` epochs every arena is measured per role against scripted opponents (noise-free, 3 episodes, `arena_benchmark`); the weakest `pop_fraction` arenas take over that role (actor, critic, Adam, PopArt, hyperparameters) from a random one of the best if it is better, then perturb the hyperparameters. Hunters and preys are selected separately.
- **Hunter starvation and reproduction:** a hunter that has not caught anything for `hunter_starve_factor` (2) x `prey_split_steps` steps dies (terminal, reward -`hunter_starve_penalty` = -1, otherwise dying would end the per-step costs and look attractive). The limit is phased in: over `hunter_starve_ramp` (150) epochs it falls linearly from the epoch length to the target (without this, untrained hunters starved after ~300 steps in every epoch and never learned anything). After `hunter_birth_catches` (15) catches a hunter splits into a free hunter slot (one whose training history is used up). Hunters have fixed slots 0..`hunter_max`-1 (start hunters + room for offspring, `cfg_hunter_slots()`); each slot belongs to a fixed tribe. If nobody else lives in the child's tribe, that tribe gets a mutated copy of the parent's net (with Adam, critic and hyperparameters), so the child learns on-policy with its own brain; otherwise it shares the tribe's net unmutated. The epoch also ends when all hunters are dead. Fitness only counts agents that lived during the epoch. The benchmark disables starvation and births.
  Test (old setup with tribes, hunters 700 vs. preys 550, prey split 150, 250 epochs of which 150 ramp, seed 1): with the default factor 2 (limit 300 steps) all hunters starved within 300-550 steps in every epoch once the ramp was over, in both arenas (catch rate 1-16%, hunter benchmark 0). With factor 6 (limit 900 steps): 300 x 300 arena: boom-bust epochs (catch rate between 11% and 100%, last 50 epochs 49%, hunter benchmark 0.141); 600 x 600 arena with 4000 steps: ~110 preys born and ~5.6 hunters starved and 0.7 born per epoch, hunter benchmark 0.264 and prey benchmark 0.282, the best values of all tests so far.
- **Hunter team reward (`hunter_team_reward`, default on):** every hunter gets `catch_reward` when any hunter catches (like the team rewards in hide-and-seek), so cutting off and driving pays as much as catching. Off: only hunters that see the prey at the catch get `catch_team_share` x `catch_reward`.
- **Defaults changed (December 2026):** shaping 0 (it rewarded greedy pursuit of the nearest opponent and does not cancel out with truncated returns), rarity / first-contact / assist bonus 0 (they depend on state the agents cannot observe).
- **Normalisation:** A / running RMS per agent, clipped to +-`advantage_clip`.
- **Policy gradient:** output gradient `-A x z` with `z = (action - mean) / std` clipped to +-`action_z_clip`.
- **BPTT:** ready steps are trained in windows of `bptt_steps`: starting from the stored GRU state before the first step, the window is recomputed with the current weights and the gradient flows back through the GRU across the whole window. Memory that pays off within a window can be learned; longer-range dependencies are cut at the window border.
- **Regulariser:** a wish velocity longer than 1 is pulled back to 1.
- **Optimiser:** every agent sums its gradients in its own buffer (OpenMP loop, weights are read-only there). After the loop `apply_gradients()` adds them to the tribe's mini-batch and makes one Adam step (mean gradient, the tribe's learning rate and betas, bias correction) once the tribe's `adam_batch` samples are there; at the epoch end also for a partial batch.
- **Initialisation:** Xavier for the encoder, +-1/sqrt(memory) for the GRU, small output layer, zero biases.

## PBT details

- **Start values:** each tribe draws every hyperparameter log-uniformly from [value / `pbt_init_spread`, value x `pbt_init_spread`] around the "(PBT-Start)" value of the config (spread 2 by default). Values near 1 (gamma, Adam betas) are drawn and mutated on the scale of 1 - value.
- **Explore:** after a copy, every hyperparameter of the copy is multiplied or divided by `pbt_perturb` (1.25). Integers (n-step, BPTT window, batch) move by at least 1. Every copy additionally gets uniform weight noise of its tribe's `mutation_strength` (identical tribes add nothing to the search).
- **Bounds:** learning rate 1e-6..0.1, beta1 0..0.999, beta2 0.9..0.99999, gamma 0.5..0.9999, std 0.01..1, grad clip >= 0.1, advantage EMA 1e-5..1, z-clip >= 0.5, mutation 1e-5..10, batch >= 8, lambda 0..0.999. GAE and BPTT windows take any configured value; mutation alone does not push them above 128 / 32.
- `pbt_log.csv` in the session folder lists the hyperparameters of all tribes of a group after each generation with replacements.

## Reshaping (Net2Net)

`nn_reshape()` changes width, depth and GRU size of one network (and its Adam moments).

- **Wider** (encoder or GRU, Net2WiderNet): every new unit is a copy of a random existing unit; the outgoing weights of the original are split between original and copies with random shares that sum to 1. Exact: the grown network computes the same function, but the copies get different gradients and drift apart. Because of the residual paths a new encoder unit is the same copy in all encoder layers.
- **Deeper:** a new residual layer is appended with W = 0, b = 0, i.e. exactly the identity; it still gets gradients and starts to learn.
- **Narrower / shallower / smaller GRU:** the units with the smallest outgoing weights, or the residual layer with the smallest weights, are dropped. This changes the network a little; evolution decides whether that was a good idea.
- Limits: `grow_max_hidden`, `grow_max_layers`, `grow_max_memory` (set freely; `NN_MAX_*` are only sanity bounds), minimum width 2, 1 layer, GRU 1. In Everything-Mode the encoder is as wide as the input and only depth and GRU change.

## Anchors, plateau and growth

- **Anchor:** a frozen copy of a champion per group (`arena.anchor[0]` hunters, `[1]` preys). The first one is the group's first hall-of-fame champion. Unlike the co-evolving opponents it never changes, so a better score against it means the other group really got better.
- **Anchor test:** every `anchor_eval_every` (8) epochs, alternating: current hunters against anchor preys, or current preys against anchor hunters, for exactly `anchor_eval_steps` (2000) steps. Result 0..1 from the mean fraction of living preys over those steps: hunters score 1 - fraction, preys the fraction. The live side learns and is scored as usual in that epoch. Shown in the dashboard ("Fortschritt gegen Anker") and in `training_log.csv`.
- **Saturation:** a result above 0.9 means the anchor is too weak; it is replaced by the opponents' newest champion and that group's history starts over.
- **Plateau test:** over the last `plateau_window` (6) results of a group, the newer half is compared with the older half. Progress only if the gain exceeds both `plateau_min_gain` (0.02) and its standard error (otherwise it could be luck). Otherwise: plateau, and the window starts over.
- **On a plateau, without `pbt_architecture`** (`grow_on_plateau` on): all networks grow together, in turn wider, bigger GRU, deeper (step sizes `grow_hidden_step` / `grow_memory_step`). All networks keep one shape, so checkpoints work. `grow_every_epochs` > 0 additionally grows on a fixed schedule.
- **On a plateau, with `pbt_architecture`** ("PBT Netz-Architektur"): every tribe has its own shape. At that group's next generation end every copy made gets an architecture mutation: grow (wider, deeper or bigger GRU) in 3 of 4 cases, shrink otherwise. Outside plateaus each copy mutates its shape with `arch_mutation_prob` (5 %). Selection then shows whether bigger or smaller tribes do better. A group with one tribe mutates that tribe directly. **No checkpoints are saved in this mode.**
- `evolution_log.csv` lists architecture changes (type `architecture`) and the shape after every event.

## Rules (freely combinable)

All off by default. Rules with their own inputs (energy, height map, cave, hive mind) change the input size and therefore reset training; checkpoints store the rule mask (`header.rules`, `cfg_rule_mask`) and only load into an arena with the same mask. Extra inputs are appended after the tail in this order: energy 1, height map 3, cave 3 (`cfg_agent_obs`).

- **Height map** (`rule_height_map`): `hill_count` soft Gaussian hills, new every epoch (`generate_terrain` in `reset_simulation`), height clipped to 0..1. The target speed is multiplied by `1 - hill_slowdown * height`. Inputs: height and slope x/y (scaled by 0.1 x arena length, clipped to +-1). Drawn as shades of grey.
- **Energy** (`rule_energy`): both species' speed limits scale linearly with their stored energy fraction; existing velocity is clipped immediately when the limit falls. The full-energy hunter limit includes `energy_dash_factor` and terrain. Speed above the normal terrain-adjusted maximum drains `energy_drain` x (share of the dash range) per step; otherwise hunter energy regenerates by `energy_regen`. Preys currently do not spend energy in RL, so normally remain full. Input: hunter energy (preys get 0). Drawn as a bar over each hunter.
- **Cave** (`rule_cave`): `cave_count` circular caves of radius `cave_radius` x arena length (+-30 %), new every epoch. An agent inside a cave is invisible to everyone not inside the same cave, in both directions (`sim_can_see`): neighbour inputs, everything-mode slots, shaping, "seen" for prey splitting and catch first-contact counts all use it. Catching still works by contact. Inputs: inside flag and closeness vector to the nearest cave centre. Since hidden preys count as unseen, hiding in caves leads to splitting; hunters have to learn to search caves.
- **Hive mind** (`rule_hive_mind`): all hunters share one net (one hunter tribe, so no hunter PBT selection; HOF and anchors still work). Its input is the acting hunter's own observation followed by every other hunter's observation plus that hunter's position relative to the acting one (`HIVE_INPUT_EXTRA`). The net runs once per hunter with that hunter's view first, so it outputs an action for every hunter from the joint information of all of them; each hunter keeps its own GRU state. Prey nets get the same input size, zero padded (the padded weights get no gradient). Input size depends on `hunter_count`, so changing it resets training. Off in everything mode (there every net already sees all agents).
- **Sexual reproduction** (`rule_sexual_reproduction`): (1) evolution: a replaced tribe gets a second parent from the better tribes; the net is blended weight by weight, `alpha * A + (1 - alpha) * B` with `alpha` in 0.5 +- `crossover_mix` (only if both nets have the same shape, otherwise a copy of A), every hyperparameter comes from a random parent, then the usual PBT perturbation and mutation (event type `crossover` in evolution_log.csv). (2) prey splitting: a prey ready to split needs a partner, the nearest visible living prey; the child joins the tribe (and net) of a random one of the two. Without a partner the prey waits.

## Fitness and evolution

- **Fitness per epoch:** z-score of the agent's score within its group. For preys the score used here is raw score + `PREY_OFFSPRING_BONUS` (0.25) x number of descendants (children, grandchildren, ...) of that original prey in the epoch, so tribes whose preys multiply a lot are copied more often. This bonus only affects selection, not the RL reward and not the logged scores. Agents of all tribes of a group are mixed on the field against the same opponents. A group that played frozen gets no fitness for that epoch.
- **Generation end** (after 8 scored epochs of the group): tribe fitness = mean of the summed fitness of its agents; best tribe -> HOF; worst 25 % (at least one) of the tribes replaced by copies of better tribes, with perturbed hyperparameters (see PBT details).
- "Hunters/Preys GEMERZT" in the console marks a generation end with replacements. `evolution_log.csv` lists every copy and HOF entry (target/source = network index of the tribe).

## Reading the numbers

- **Fangquote** (catch rate) is split in the dashboard by epoch kind: normal, against HOF preys, HOF hunters against current preys. If both sides improve, current hunters catch more old preys than current ones, and old hunters catch fewer current preys than current hunters do.
- **Hunter-AVG / Prey-AVG** are average scores of the epoch; they depend on the opponent and on the epoch length, so they are not a progress measure on their own.
- Expect a flat start: with 60-70 agents the catch rate stays low for the first 150-350 epochs and then rises quickly once hunters start to pursue.

## What was wrong (found by measurement, December 2026)

This section describes the earlier actor-critic version (before the GRU/PBT rewrite); it explains why the inputs, physics and rewards look the way they do.

Measured with a headless harness: mean cosine between an agent's movement and the direction to (hunter) / away from (prey) the nearest visible opponent. Before: about 0 for hunters, slightly negative for preys, at any training length. After: about +0.6 to +0.8 for hunters, +0.5 for preys after 300-400 epochs with 60 agents.

1. **Preys were blind.** `SIGHT_RADIUS` 10 with 10 units per step (speed 1000, `DT` 0.01) and `EAT_TOLERANCE` 6: a hunter crossed the whole sight radius in one step. With 300 agents, random movement alone caught 75 % in 100 steps.
2. **No direction information.** The observation had the neighbour's speed but not its direction; own velocity was missing.
3. **Constant-direction collapse.** Outputs were (direction x/y, speed) with a regulariser pulling the direction vector to length 0.5. The cheapest way to satisfy it is a constant direction, so agents ran straight into a wall. Pressed against a wall, exploration noise changes nothing, so there is no learning signal to leave it. Now: output = wish velocity, no such regulariser, and blocked movement costs `WALL_PENALTY`.
4. **Own action noise fed back as input.** Neighbour velocities relative to the own velocity put the own last (noisy) action into ten inputs; the nets learned mainly to continue their own movement. Absolute neighbour velocities learn several times faster.
5. **Critic saturated.** tanh x `VALUE_CLIP` 5 with hunter returns above 5: no gradient, advantages were critic error. Now linear.
6. **Advantage scale.** The RMS started at 1 with EMA 0.001; when it finally adapted, Adam's second moments were far too small and the steps far too large.
7. **Too little data per network.** One network per agent, each trained on its own (for preys short) experience with batches of 16 consecutive steps. Now tribes with shared batches of 64.
8. **n-step 10-50** buried the effect of one action in the noise of the following steps, 1 is too slow; 3 works.
9. **Exploration 0.10** after the cutoff was too small to produce a measurable signal; 0.20 constant learns clearly better.
10. **Prey reward for sight contacts** (`ASSIST_BONUS` for the prey) paid for running into the sight of many hunters. Removed for preys.
11. **Team mode** stopped searching mates after the first 4 found instead of taking the nearest.

## Known limits

- Tuned on 20-70 agents and 300-1000 epochs. With 300 agents in the 300 x 300 arena the field is so crowded that hunters catch everything within about 350 steps; use fewer agents or a larger `BORDER_LENGTH` for real pursuit.
- The game favours hunters early on. Lower `START_MAX_SPEED_HUNTER` or `HUNTER_AGILITY` to shift the balance.
- **PBT needs at least 2 tribes per group.** Hunters default to 1 per tribe (`hunter_sippen_min`); with a single hunter there is still only one tribe.
- The critic sees only what the agent sees (plus memory); hidden preys make its estimates uncertain. Values recorded while acting are slightly stale when trained (no PPO ratio clipping).
- Memory is learned only within one BPTT window (`bptt_steps`); the GRU state itself is carried over the whole epoch.
- Adam moments are not saved in checkpoints and restart at zero after loading. Checkpoints of earlier versions (1-4) are not offered for loading. With `pbt_architecture` nothing is saved.
- The anchor test is one epoch against one frozen opponent; single results are noisy, hence the window and the standard-error rule. A false plateau only costs a few architecture variants that selection can discard.
