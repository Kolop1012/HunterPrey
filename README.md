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

On startup a configuration window opens: all parameters are editable input fields, presets (`presets/*.cfg`, the last used one preselected via `gui_state.cfg`) can be loaded with Select and saved with Save preset. A dropdown lists the latest checkpoint of each recent session whose net size matches the configured `nn_hidden`/`nn_layers`; picking one loads it as starting point (agent brains, critics, hall of fame; distributed round-robin if the agent counts differ). Old version-1 checkpoints load their hall of fame as population. The Train button starts the simulation.

The **Zufalls-Preset** button varies the current mode's settings around their current values (numeric values generally within ±50%, booleans randomly), subject to their limits and configuration validation. Zero values use the default or a small fallback scale. Existing automation remains in place. Each click creates an unsaved configuration and clears the preset name; enter a name and click **Preset speichern** to save it.

Checkpoint layout, version 2 (little endian): `checkpoint_header` (see `Persistence.c`), then network records in this order:
hunter hall of fame (`hunter_hof_count`), prey hall of fame (`prey_hof_count`), agent brains (`count_agents`, hunters first), critics (`count_agents`). Agents of one tribe share a network (see `training.md`); each agent record holds the network of its tribe.
Each record is `double score; int32 number; int32 origin;` followed by `param_count` doubles in the order
`w_in[hidden][input] | w_h[layers-1][hidden][hidden] | b_h[layers][hidden] | w_out[output][hidden] | b_out[output]`.
For hall-of-fame records `score` is the fitness and `number` the epoch of entry; for agents `number` is the agent index.

See `training.md` for the training algorithm.

## Everything mode

The `everything_mode` switch in the startup window gives each net input for *all* agents at fixed neuron positions: `agent_input_cap` (default 200) slots x the usual 4 values (closeness vector + velocity), one slot per agent index — hunters first, then preys; dead/own/unborn slots are zero, closeness is normalised by the arena diagonal. The cap is also the maximum number of living agents (prey splitting stops there), so it must cover population growth. It changes the network shape, so switching it resets training; in this mode `nn_hidden` is automatically raised to at least the input size (checkpoints from the other mode are filtered out of the session dropdown automatically). In this mode the AgentPOV panel shows all living agents as dots (red = hunters, blue = preys) without connecting lines.

## Agent Arena window

Keys: V toggles rendering / fast training, Enter skips the epoch. Drag the marked lower-right arena corner to resize the square view; the side panel moves with it. Clicking an agent selects it and opens the AgentPOV panel on the right: it shows what the agent currently perceives — its sight circle, the arena borders within it, and the up to 5 neighbours the network receives as black dots connected by lines — plus two arrows for the wish velocity the network outputs and the actual velocity. Clicking empty space deselects.

The slider right of the arena sets the playback speed from 0.05x to 100x (1x = 100 simulation steps per second, logarithmic, drag with the left mouse button). It only paces the display, the simulation itself is unchanged; above what the CPU can compute the simulation simply runs at full speed, drawing at most 60 frames per second.

## Dashboard / parameter window

The dark dashboard shows one chart per metric. The A/B toggle in the top-right corner switches it to the parameter view: nearly every `sim_config` parameter is editable there; Apply commits them — parameters flagged LIVE take effect immediately, others at the next epoch, and changes to the network shape reset training.
