# How the training works

This describes what the code does today (`Training.c`, `Simulation.c`, `NeuralLogic.c`), not what it is meant to do.
Constants are from `Config.h`.

## Overview

Training is a mix of two things:

1. **Reinforcement learning inside an epoch.** Every agent has its own actor network ("brain") and its own critic network. Both are updated online, one sample at a time, while the epoch runs (n-step advantage actor-critic).
2. **Evolution between epochs.** Hunters and preys each have a hall of fame (HOF) of 16 networks. At the start of every epoch all agent brains are overwritten with HOF brains. What an agent learned during an epoch survives only if its brain makes it into the HOF.

So the RL part acts as a local improvement step inside an evolutionary loop.

## One epoch

1. **Reset.** All agents get random positions. Hunters are agents `0 .. HUNTER_COUNT-1`, preys are the rest.
2. **Clone.** Agent `i` gets a copy of HOF slot `i % 16` of its group. Critics are not touched; critic `i` stays with agent slot `i` for the whole run.
3. **Schedules.** Both run linearly from epoch 1 to the "Action-STD Cutoff Epoche" and are constant afterwards:
   - exploration noise `current_action_std`: 0.20 -> 0.01
   - step limit `current_step_limit`: `START_STEPS_PER_EPOCH` (100) -> `MAX_STEPS_PER_EPOCH` (5000)
4. **Step loop** until the step limit is reached or at most one prey is alive:
   - simulation step (below)
   - training step (below)
5. **Flush.** All transitions still in the n-step buffers are trained.
6. **Scores and hall of fame** (below).

## Simulation step

- **Observation (28 inputs):** 5 neighbour slots x (distance, rel. x, rel. y, speed), 4 wall distances, 4 memory values.
  - Hunter: the 3 nearest preys and the 2 nearest other hunters, each only within `SIGHT_RADIUS`.
  - Prey: the nearest hunter, plus up to 4 other preys if "Preys als Team" is on.
- **Action (7 outputs, tanh):** direction x/y, speed, 4 memory values that are fed back as inputs in the next step.
  The executed action is `mean + noise`, clamped to [-1, 1]. Noise is Gaussian with `current_action_std` and is also added to the memory outputs.
- **Movement:** `pos += direction * speed * DT`, clamped to the arena.
- **Catching:** a prey is caught if a hunter is within `EAT_TOLERANCE` after the move.

### Scores and rewards

Hunter, when it catches a prey (added to `hunter_score`; the per-step reward is the score difference):

- `initial_prey_count / alive_prey` (later catches are worth more)
- `+` number of times *other* hunters had this prey enter their sight
- `+ initial_prey_count` if the hunter caught it on its first sight contact

Hunters also get `-0.001` per step.

Prey:

- `+0.001` per step while alive
- when caught, a single reward (also its epoch score): `-alive_prey + sight contacts of all hunters - initial_prey_count (if caught on the catcher's first contact)`
- preys that survive get the elapsed time in seconds (`steps * DT`) as epoch score

## Training step (per agent, every step)

Each agent stores its transitions in a ring buffer of length `RL_N_STEP`. When the buffer is full, the oldest transition is trained and removed:

- **Target:** `G = r_0 + gamma r_1 + ... + gamma^(n-1) r_(n-1) + gamma^n V(s_n)`, with `gamma = 0.99`. No bootstrap after a terminal transition.
- **Critic:** output 0 of the critic network, scaled by `VALUE_CLIP` (20). Trained towards `G` clamped to [-20, 20], learning rate 0.001.
- **Advantage:** `A = G - V(s_0)`, clamped to [-20, 20].
- **Actor:** gradient on all 7 outputs is `-A * (action - mean) / std^2`, clamped per output to +-`GRAD_CLIP` (5), learning rate 0.0004.

A transition is terminal when the prey was caught, or for everybody when at most one prey is left. Hitting the step limit is not terminal; the remaining transitions bootstrap from the critic.

## Hall of fame (after every epoch, separately for hunters and preys)

1. **Statistics.** Every agent's epoch score is added to the HOF slot it was cloned from (`score_sum`, `descendant_count`).
2. **Queue.** The best agent of the group is copied into a candidate queue if its score beats the HOF average from *before* this epoch (always, if the HOF has no statistics yet). The copy is the brain *after* this epoch's RL updates.
3. **Cull ("merzen")** happens only when *every* one of the 16 slots has at least `STICHPROBEN_GROESSE` (4) descendants:
   - slots are ranked by average descendant score; the worst 8 (`MERZ_FAKTOR` 0.5) are replaced:
     - 4 by the best queue entries (clones of the top slots if the queue is too short)
     - 2 by clones of the top slots
     - 2 by mutated queue entries (uniform noise +-0.05 on every weight)
   - then *all* slot statistics and the queue are reset.

The reported Hunter-AVG / Prey-AVG is the average descendant score over all slots including the current epoch, taken before a cull resets it.

## Checkpoints

Every 20 epochs and at the end: both HOFs, both queues, all agent brains, all critics (`README.md` has the file format). Loading a checkpoint restores the HOF brains (and critics if agent and hunter count match). The epoch counter, and with it both schedules, start again at 1.

## Things that look wrong or weak

Found while reading the code; none of these are changed.

1. **Groups smaller than 16 never evolve.** Agent `i` clones slot `i % 16`, so with 7 hunters slots 7-15 never get descendants, the cull condition is never met and the hunter HOF stays at its random initial networks forever. Hunters then start every epoch from the same random brains; only what they learn within one epoch counts. The same holds for fewer than 16 preys.
2. **Large groups cull every epoch.** With 64+ agents in a group the cull condition is met after one epoch. Slots are then ranked on 4-12 single noisy episodes, the queue holds exactly one candidate, and half the HOF is replaced every epoch.
3. **RL progress is mostly thrown away.** All brains are overwritten at the start of each epoch. Per group at most one RL-trained brain per epoch reaches the queue, selected by one episode's score.
4. **Critics do not belong to the brain they judge.** Critic `i` stays with agent slot `i`, but the brain in that slot is replaced whenever its HOF slot is culled.
5. **Rewards are far outside the critic's range.** Catch rewards and penalties scale with the prey count (hundreds with 200 preys), while values and advantages are clipped to +-20.
6. **The actor gradient is almost always clipped.** With `std = 0.01` the factor `1/std^2` is 10000, so nearly every output gradient saturates at +-5 and only its sign is used.
7. **Hunters can jump over preys.** At full speed an agent moves `500 * 0.01 = 5` units per step, the catch radius is 2. Catching is only tested at the end positions.
8. **Scores are not comparable across epochs.** They scale with prey count and, for surviving preys, with epoch length (1 at 100 steps, 50 at 5000 steps). With the step schedule, HOF statistics and "Rekord" mix epochs of different length.
9. **HOF slots are judged while their copies are changing.** Descendant scores are earned with exploration noise and ongoing weight updates, not by the stored network.
10. **The last prey is never hunted.** The epoch ends when one prey is left.
11. **Dead code:** `hunter_wall_penalty` and `hunter_catches` are computed but never used; `MUT_RATE`, `PUSH_AWAY`, the `worst_*_hof` arrays, `all_time_best_hunter_brain` and several helper functions in `Training.c` are unused.
