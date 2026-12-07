# How the training works

Describes the current code (`Training.c`, `Simulation.c`, `NeuralLogic.c`). All constants are in `Config.h`.

## Overview

- **Population.** Every agent owns an actor network ("brain") and a critic. Brains are persistent: an agent keeps its brain and critic from epoch to epoch and keeps learning.
- **Reinforcement learning** inside every epoch: online n-step advantage actor-critic, one update per agent per step.
- **Evolution** every `STICHPROBEN_GROESSE` (8) epochs per group (hunters, preys): the worst `MERZ_FAKTOR` (25 %) of the group are replaced by copies of the best 25 % (actor and critic together, every second copy mutated).
- **Hall of fame (HOF).** At each generation end the best agent of the group is stored (16 slots, then random replacement). The HOF is only used as opponent pool: in `HOF_EPOCH_PROBABILITY` (20 %) of the epochs one group plays entirely with frozen HOF brains, so the other group keeps training against old strategies and cannot forget how to beat them.

## One epoch

1. Random positions for all agents.
2. Schedules, linear from epoch 1 to the "Action-STD Cutoff Epoche": exploration noise 0.20 -> 0.10, step limit 100 -> `MAX_STEPS_PER_EPOCH`.
3. Epoch kind: normal, HOF hunters or HOF preys. Frozen agents act but do not learn and are not scored.
4. Step loop until the step limit or until all preys are caught: simulation step, then training step.
5. Remaining n-step buffers are trained, then fitness and (at generation end) evolution.

## Simulation step

- **Observation (28 inputs):** 5 neighbour slots x (distance, rel. x, rel. y, speed), 4 wall distances, 4 memory values. Hunters see the 3 nearest preys and 2 nearest hunters, preys the nearest hunter and (team mode) up to 4 preys, all within `SIGHT_RADIUS`.
- **Action (7 tanh outputs):** direction x/y, speed, 4 memory values. Executed action = mean + Gaussian noise, clamped.
- **Catching:** a prey is caught if a hunter came within `EAT_TOLERANCE` at any point of the step (swept test on the relative movement), so fast hunters cannot jump over preys.

### Rewards (all of order 1)

Hunter:
- `-STEP_REWARD` per step, `+HUNTER_MOVE_REWARD` x (distance actually moved / max distance). Standing still or pushing into a wall costs, free movement pays slightly.
- per catch: `CATCH_REWARD` + `RARITY_BONUS` x (fraction of preys already caught) + `ASSIST_BONUS` x sight contacts of *other* hunters with that prey (max `ASSIST_CAP`) + `FIRST_CONTACT_BONUS` if caught on the catcher's first sight contact.

Prey:
- `+STEP_REWARD` per step alive.
- when caught: `-(CATCH_REWARD + RARITY_BONUS x (fraction still alive) + FIRST_CONTACT_BONUS if caught on first contact) + ASSIST_BONUS x sight contacts of all hunters`.

The **score** of an agent is the sum of these rewards over the epoch.

**Shaping** (learning aid, not part of the score): potential `Phi` = closeness to the nearest visible opponent (hunters `+`, preys `-`); extra reward `SHAPING_REWARD x (gamma Phi_new - Phi_old)`. Potential-based, so it does not change which strategy is optimal. Set `SHAPING_REWARD` to 0 to switch it off.

## Training step

Ring buffer of `RL_N_STEP` transitions per agent (default 10); the oldest is trained when the buffer is full:

- **Target:** n-step return + `gamma^n V(s_n)`, no bootstrap after a terminal transition (prey caught, or all preys caught). The step limit is not terminal.
- **Optimiser:** Adam on mini-batches: each agent sums the gradients of `ADAM_BATCH` (16) training steps, then makes one Adam step with their mean (also at the end of an epoch for a partial batch, so evolution never copies pending gradients). Adam constants `ADAM_BETA1/2/EPS`, step size `ACTOR_LR` / `CRITIC_LR` (0.001), with bias correction. Every actor and every critic has its own moments (`adam_state`); on evolution they are copied together with the network.
- **Critic:** output 0 x `VALUE_CLIP` (5), squared error, `CRITIC_LR`.
- **Advantage:** target - V(s), divided by a running RMS of the agent's advantages. The actor step size therefore does not depend on the reward scale.
- **Actor:** output gradient `-A x z x (std / ACTION_STD)` with `z = (action - mean) / std` clipped to +-`ACTION_Z_CLIP`. Steps shrink together with the exploration noise.
- **Regularisers:** the length of the direction vector (outputs 0, 1) is pulled to `DIRECTION_RADIUS`; only its direction matters and it otherwise drifts into tanh saturation, where only the four diagonals are left. Memory outputs are pulled weakly to 0.
- **Initialisation:** Xavier, small output layer, zero biases.

## Fitness and evolution

- **Fitness per epoch:** z-score of the agent's score within its group. Epochs of different length, prey count or opponent strength are comparable this way. A group that played frozen gets no fitness for that epoch.
- **Generation end** (after 8 scored epochs of the group): rank by summed fitness; best agent -> HOF; worst 25 % replaced by copies of random agents from the best 25 %. Works for any group size (with 4 hunters: 1 replaced).
- "Hunters/Preys GEMERZT" in the console marks a generation end with replacements. `evolution_log.csv` lists every copy and HOF entry.

## Reading the numbers

- **Fangquote** (catch rate) is the main progress number, split in the dashboard by epoch kind: normal, against HOF preys, HOF hunters against current preys. Current hunters should beat old preys (and current preys escape old hunters) if both sides really improve.
- **Hunter-AVG / Prey-AVG** are average scores of the epoch; they depend on the opponent and on the epoch length, so they are not a progress measure on their own.

## What was changed (the eleven points)

1. Groups < 16 never evolved -> evolution works on the population itself, any group size.
2. Large groups culled every epoch on 1 sample -> fixed 8 epochs per generation, 25 % replaced.
3. RL progress thrown away every epoch -> brains are persistent.
4. Critics not belonging to their brain -> actor and critic are copied together.
5. Rewards far outside the critic range -> all rewards of order 1, `VALUE_CLIP` 5.
6. Actor gradient always clipped -> normalised gradient (z-score x normalised advantage).
7. Hunters jumping over preys -> swept catch test.
8. Scores not comparable across epochs -> selection on within-group z-scores.
9. HOF slots judged by changing copies -> HOF only stores champions and serves as frozen opponents.
10. Last prey never hunted -> epoch runs until all preys are caught.
11. Dead code removed; the wall penalty became the movement reward.

## Known limits

- Tuned by short runs on 60 agents only (constants in `Config.h` are first guesses that worked there). Long runs and 500 agents are untested.
- The learner is Adam on mini-batches of `ADAM_BATCH` consecutive steps of one agent. Consecutive steps are strongly correlated, and with only a few hunters each one sees little data; shared experience within a group would be the next step. Adam moments are not saved in checkpoints and restart at zero after loading.
- `RL_N_STEP` should stay small (about 10). With 100 the effect of a single action drowns in the noise of the following steps.
- Hunters and preys have the same top speed by default; a single hunter cannot run down a prey that flees well.
