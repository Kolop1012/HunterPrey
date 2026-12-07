# HunterPrey
A ML-Project that revolves around a game of hunters and prey, where hunters try to catch prey.

## Saved networks (`network_persistent/`)

Every training run creates `network_persistent/session_<date>_<time>/` with:

- `session_config.cfg`, `session_info.txt`: runtime settings, seed, compile-time constants
- `training_log.csv`: one row per epoch (steps, seconds, scores, losses, updates, ...)
- `agents_log.csv`: one row per agent per epoch (role, hall-of-fame parent, score, alive)
- `hof_log.csv`: hall-of-fame state after every epoch
- `checkpoint_epoch_<n>.bin`: all networks, written every `SAVE_EVERY_EPOCHS` (20) epochs and at the end

On startup the latest checkpoint of each of the last sessions is listed and can be loaded as starting point (hall of fame, plus critics if agent and hunter count match).

Checkpoint layout (little endian): `checkpoint_header` (see `Persistence.c`), then network records in this order:
hunter hall of fame (`hof_size`), prey hall of fame (`hof_size`), hunter queue (`hunter_queue_count`), prey queue (`prey_queue_count`),
all-time best hunter (only if `all_time_best_valid`), agent brains (`count_agents`), critics (`count_agents`).
Each record is `double score; int32 descendant_count; int32 origin;` followed by `param_count` doubles in the order
`w_in[hidden][input] | w_h[layers-1][hidden][hidden] | b_h[layers][hidden] | w_out[output][hidden] | b_out[output]`.
For agent brains `descendant_count` holds the hall-of-fame parent index and `origin` is `H`/`P`.
