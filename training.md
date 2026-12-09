# How the training works

Describes the current code (`Training.c`, `Simulation.c`, `NeuralLogic.c`). The named constants are `DEF_*` defaults in `Config.h`; the live values are fields of `sim_config` (runtime-adjustable in the dashboard's parameter view).

## Overview

- **Tribes (Sippen).** The agents of a group (hunters, preys) share a few networks: agent `i` uses and trains the actor ("brain") and critic of its tribe (`brain_slot(i)`, round robin over the first `sippen_count()` networks of the group). A group has `count / SIPPEN_MIN_AGENTS` tribes, at most `SIPPEN_MAX` (4), at least 1. Networks are persistent from epoch to epoch.
- **Reinforcement learning** inside every epoch: n-step advantage actor-critic. Every agent collects gradients, the tribe's network makes one Adam step per `ADAM_BATCH` samples.
- **Evolution** every `STICHPROBEN_GROESSE` (8) scored epochs per group: the worst `MERZ_FAKTOR` (25 %) of the tribes are replaced by copies of the best (actor, critic and Adam moments). Groups with fewer than 4 tribes have no replacement, only RL.
- **Hall of fame (HOF).** At each generation end the best tribe's actor is stored (`HOF_SIZE` slots, then random replacement). The HOF is only an opponent pool: in `HOF_EPOCH_PROBABILITY` (25 %) of the epochs one group plays entirely with frozen HOF brains, so the other group keeps training against old strategies.

## One epoch

1. Random positions, zero velocity.
2. Schedules, linear from epoch 1 to the "Action-STD Cutoff Epoche": exploration noise `ACTION_STD` -> `ACTION_STD_MIN` (both 0.20 at the moment, so constant), step limit `START_STEPS_PER_EPOCH` -> `MAX_STEPS_PER_EPOCH`.
3. Epoch kind: normal, HOF hunters or HOF preys. Frozen agents act but do not learn and are not scored.
4. Step loop until the step limit or until all preys are caught: simulation step, then training step.
5. Remaining n-step buffers and partial batches are trained, then fitness and (at generation end) evolution.

## Simulation step

- **Observation (30 inputs):** 5 neighbour slots x (closeness vector x/y, velocity x/y), 4 wall distances, own velocity x/y, 4 memory values. In **Everything-Mode** (`everything_mode`, restart) the neighbour slots are replaced by `agent_input_cap` fixed slots, one per agent index (hunters first, then preys), same 4 values each, closeness normalised by the arena diagonal instead of the sight radius (no sight limit); dead/self/unborn slots are zero. The cap also bounds `count_agents` and prey splitting. Wall/velocity/memory tail unchanged, at offset `4 x cap`. Hunters see the 3 nearest preys and 2 nearest hunters, preys the 2 nearest hunters and (team mode) the 3 nearest preys, all within the own sight radius: `SIGHT_RADIUS` for preys, `SIGHT_RADIUS` x `HUNTER_SIGHT_FACTOR` (default 1.2, set in the start-up window) for hunters. Wall distances use the own radius too. Closeness vector = unit direction to the neighbour x (1 - distance / own sight radius), so a neighbour at the edge of sight looks like an empty slot. Neighbour velocities are absolute, not relative to the own velocity (see "What was wrong", point 4).
- **Action (6 tanh outputs):** wish velocity x/y (length clipped to 1 = top speed), 4 memory values. Executed action = mean + Gaussian noise, clamped.
- **Inertia:** per step the velocity moves towards the wish velocity by at most `AGILITY` x top speed (`HUNTER_AGILITY` 0.2, `PREY_AGILITY` 0.7). Hunters are faster (default 600 vs 500) but turn in wide curves at full speed; preys are slower but can dodge. Hitting a wall removes the velocity component into the wall.
- **Prey splitting:** a prey that no hunter has seen for `PREY_SPLIT_STEPS` steps (default 150, runtime setting `prey_split_steps`, 0 = off; "seen" uses the hunter sight radius) multiplies: a new prey is appended (`COUNT_AGENTS` grows during the epoch, at most `MAX_COUNT_AGENTS` = 500) 2 body radii away in a random direction, inheriting the parent's velocity, memory and tribe. The clone gets a private copy of the parent's brain mutated by `mutation_strength` (`agent_own_brains[]`) — it plays its own variant for the rest of the epoch, while its gradients still train the shared tribe net (parameter-space exploration). At the epoch end `COUNT_AGENTS` returns to `COUNT_AGENTS_BASE`; the clones are gone. Clones train their tribe's network like everyone else; fitness and evolution are computed for the original agents only, but each original is credited with all its descendants (see Fitness). Catch rate = caught / (initial + born); the console line shows "Geboren". Exponential growth hits the 500 cap quickly if hunters lose sight of preys (in a test with 100 agents it took about 500 steps), so a smaller base count or a larger split time may be needed.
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

**Shaping** (learning aid, not part of the score): potential `Phi` = closeness to the nearest visible opponent (hunters `+`, preys `-`); extra reward `SHAPING_REWARD x (gamma Phi_new - Phi_old)`. Potential-based, so it does not change which strategy is optimal. It only helps while the critic is still bad: an accurate critic cancels it exactly.

## Training step

Ring buffer of `RL_N_STEP` transitions per agent (default 3); the oldest is trained when the buffer is full:

- **Target:** n-step return + `gamma^n V(s_n)`, no bootstrap after a terminal transition (prey caught, or all preys caught). The step limit is not terminal.
- **Critic:** linear output x `VALUE_CLIP` (only a scale), squared error.
- **Advantage:** target - V(s), divided by a running RMS of the agent's advantages (plain mean at first, then EMA).
- **Actor:** output gradient `-A x z x (std / ACTION_STD)` with `z = (action - mean) / std` clipped to +-`ACTION_Z_CLIP`.
- **Regularisers:** a wish velocity longer than 1 is pulled back to 1 (beyond that it only drifts into tanh saturation); memory outputs are pulled weakly to 0.
- **Optimiser:** every agent sums its gradients in its own buffer (OpenMP loop, weights are read-only there). After the loop `apply_gradients()` adds them to the tribe's mini-batch and makes one Adam step (mean gradient, `ACTOR_LR` / `CRITIC_LR`, bias correction) once `ADAM_BATCH` (64) samples are there; at the epoch end also for a partial batch.
- **Initialisation:** Xavier, small output layer, zero biases.

## Fitness and evolution

- **Fitness per epoch:** z-score of the agent's score within its group. For preys the score used here is raw score + `PREY_OFFSPRING_BONUS` (0.25) x number of descendants (children, grandchildren, ...) of that original prey in the epoch, so tribes whose preys multiply a lot are copied more often. This bonus only affects selection, not the RL reward and not the logged scores. Agents of all tribes of a group are mixed on the field against the same opponents. A group that played frozen gets no fitness for that epoch.
- **Generation end** (after 8 scored epochs of the group): tribe fitness = mean of the summed fitness of its agents; best tribe -> HOF; worst 25 % of the tribes replaced by copies of the best.
- "Hunters/Preys GEMERZT" in the console marks a generation end with replacements. `evolution_log.csv` lists every copy and HOF entry (target/source = network index of the tribe).

## Reading the numbers

- **Fangquote** (catch rate) is split in the dashboard by epoch kind: normal, against HOF preys, HOF hunters against current preys. If both sides improve, current hunters catch more old preys than current ones, and old hunters catch fewer current preys than current hunters do.
- **Hunter-AVG / Prey-AVG** are average scores of the epoch; they depend on the opponent and on the epoch length, so they are not a progress measure on their own.
- Expect a flat start: with 60-70 agents the catch rate stays low for the first 150-350 epochs and then rises quickly once hunters start to pursue.

## What was wrong (found by measurement, December 2026)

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
- The game favours hunters (80-90 % catch rate after training at 60 agents with speeds 600/500). Lower `START_MAX_SPEED_HUNTER` or `HUNTER_AGILITY` to shift the balance.
- Few hunters mean one hunter tribe, so no hunter evolution and few samples per hunter Adam step.
- `FIRST_CONTACT_BONUS` is nearly always paid now, because a prey rarely leaves a sight radius of 80 before it is caught.
- The memory outputs are trained without backpropagation through time; it is not known whether they carry anything useful.
- Adam moments are not saved in checkpoints and restart at zero after loading. Checkpoints from before this change (28 inputs, 7 outputs) are not offered for loading.
