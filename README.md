# HunterPrey
A ML-Project that revolves around a game of hunters and prey, where hunters try to catch prey.

## Saved networks (`network_persistent/`)

Every training run creates `network_persistent/session_<date>_<time>/` with:

- `session_config.cfg`, `session_info.txt`: runtime settings, seed, compile-time constants
- `training_log.csv`: one row per epoch (steps, epoch kind, catch fraction, scores, losses, ...)
- `agents_log.csv`: one row per agent per epoch (role, frozen, score, fitness, alive)
- `evolution_log.csv`: every hall-of-fame entry and every replaced agent
- `checkpoint_epoch_<n>_<hidden>x<layers>.bin`: all networks, written every `SAVE_EVERY_EPOCHS` (20) epochs and at the end

The session folder name carries the net size too (`session_<date>_<time>_<hidden>x<layers>`), and `training_log.csv` has `nn_hidden`, `nn_layers`, `nn_params` columns.

On startup the latest checkpoint of each of the last sessions with the same net size as the configured one is listed and can be loaded as starting point (agent brains, critics, hall of fame; distributed round-robin if the agent counts differ). Old version-1 checkpoints load their hall of fame as population.

Checkpoint layout, version 2 (little endian): `checkpoint_header` (see `Persistence.c`), then network records in this order:
hunter hall of fame (`hunter_hof_count`), prey hall of fame (`prey_hof_count`), agent brains (`count_agents`, hunters first), critics (`count_agents`). Agents of one tribe share a network (see `training.md`); each agent record holds the network of its tribe.
Each record is `double score; int32 number; int32 origin;` followed by `param_count` doubles in the order
`w_in[hidden][input] | w_h[layers-1][hidden][hidden] | b_h[layers][hidden] | w_out[output][hidden] | b_out[output]`.
For hall-of-fame records `score` is the fitness and `number` the epoch of entry; for agents `number` is the agent index.

See `training.md` for the training algorithm.

## Agent Arena window

Keys: V toggles rendering / fast training, Enter skips the epoch, C toggles prey-only mode (mouse control). The slider right of the arena sets the playback speed from 0.05x to 100x (1x = 100 simulation steps per second, logarithmic, drag with the left mouse button). It only paces the display, the simulation itself is unchanged; above what the CPU can compute the simulation simply runs at full speed, drawing at most 60 frames per second.
