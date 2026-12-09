# HunterPrey

Build (MSYS2 gcc, Windows only):

    gcc -O3 -march=native -fopenmp main.c App.c Simulation.c Training.c NeuralLogic.c Config.c Persistence.c View.c ViewArena.c ViewDashboard.c ViewConfig.c -o SIMPLY_RL.exe -lgdi32

`-march=native` ties the exe to this CPU family; use `-mavx2 -mfma` or drop it for a portable build. Do not compile `RL.c` (old single-file version, kept only as reference, no longer matches the headers).

## Architecture (MVC)

- **Model**: `Config.c/.h` (`sim_config` + parameter registry), `NeuralLogic.c/.h` (network math: encoder -> GRU -> output, BPTT, Net2Net growth), `Simulation.c/.h` (game logic), `Training.c/.h` (policy gradient without critic, PBT, growth schedule, hall of fame), `Persistence.c/.h` (checkpoints + CSV logs in `network_persistent/`).
- **Controller**: `App.c/.h` (owns `app_state`, the epoch loop, pending config edits); `main.c` is a thin entry that runs the config dialog then `app_run()`.
- **View**: `View.c/.h` (shared fonts/colours/draw helpers + message pump), `ViewConfig.c` (modal startup window), `ViewArena.c` (arena + speed slider + AgentPOV panel), `ViewDashboard.c` (metric charts + A/B param-adjust view).

## Key structures

- `arena` (`Simulation.h`) is a heap struct holding ALL per-simulation state: agents, compact tribe nets (`brains[2*SIPPEN_MAX]`) with their PBT hyperparameters (`tribe_hp[]`, `tribe_hparams` in `Training.h`), per-agent GRU state (`agent_h`), training history (`hist_*`), metrics, its own `sim_config` and `nn_layout`. There is no critic. All model functions take `arena*` — this is the groundwork for a future multi-arena mode where each arena has its own rules (cave, energy, hive mind, ... plug in via `rule_*` flags in `sim_config`).
- `sim_config` (`Config.h`) holds every runtime parameter; `DEF_*` macros are the compiled-in defaults. `cfg_registry[]` in `Config.c` is the single source of truth for the GUI: each `cfg_param` has a struct offset, type, label, min/max and an apply flag (`LIVE` / `NEXT_EPOCH` / `RESTART`). Presets live in `presets/*.cfg`; `gui_state.cfg` remembers the last selection.
- `nn_layout` (`NeuralLogic.h`) carries input/hidden/layers/memory/output sizes and the offsets into `neural_net.p` (heap-allocated by `nn_alloc`, sized `param_count`); every `nn_*` function and the `NN_*` macros take a `const nn_layout*`. `a->layout.hidden`/`memory` are the CURRENT sizes and grow during training (`arena_set_net_size()` with Net2Net, called every `grow_every_epochs` at the epoch end); `cfg.nn_hidden`/`nn_memory` are only the start sizes. Anything sized by the layout (Adam states, grad buffers, HOF brains, clone brains, `agent_h`) must be handled in `arena_set_net_size()`. Changing `nn_hidden`/`nn_layers`/`nn_memory`/`everything_mode`/`agent_input_cap` invalidates training state (full reset via `arena_reset_all`). `cfg_validate` raises `nn_hidden` to at least the input size in everything mode (normal mode caps it at `NN_MAX_HIDDEN`); hidden-layer activations live in per-thread heap scratch (`nn_scratch` in NeuralLogic.c), not on the stack.
- `everything_mode` replaces the 5-neighbour observation with `agent_input_cap` fixed per-agent slots (index = slot; `cfg_nn_input()` gives the input size). It also caps `count_agents`/prey splitting via `sim_agent_limit()`. Input-dependent buffers are heap: `neural_net.p`, `step_input`/`step_next_input` (rows `i * layout.input`), `n_step_data` (transition input/next_input slab), all (re)allocated in `arena_alloc_nets_and_io()` / `begin_training_epoch()`.
- `app_state` (`App.h`): windows, mode (startup/training), selected agent, dashboard A/B mode, and `pending_cfg` with a bitmask of which apply-classes were touched (`app_apply_pending()` applies LIVE immediately, defers NEXT_EPOCH, and resets on RESTART).

## Conventions

- The epoch loop lives in `App.c` and calls `arena_epoch_begin()` / `arena_epoch_step()` / `arena_epoch_end()` (Training.c). Views only read the `arena`; they never change simulation state directly — input goes through `app_state`.
- Win32: use the W variants (`DefWindowProcW` etc.); the project is not built with UNICODE. Files are plain C — no C++ lambdas, no GNU statement expressions.
- `a->count_agents` grows during an epoch when preys split and resets to `count_agents_base` at `arena_epoch_end()`. Tribes come from `agent_tribe[]` (`sim_brain_slot()`), compact into `2*SIPPEN_MAX` slots (hunters 0..SIPPEN_MAX-1, preys SIPPEN_MAX..2*SIPPEN_MAX-1). Split clones get a private mutated brain copy (`agent_own_brains[]`, lazily `nn_alloc`'d per index, freed in `arena_destroy`/`arena_reset_all`); their gradients still train the tribe net via `sim_brain_slot()`.
- Per-agent work (simulation step, training step) runs in OpenMP loops; anything touched there must be per-agent state. Tribe nets are read-only inside those loops; gradients go to per-agent buffers, only `apply_gradients()` (serial) changes weights.
- Dashboard: add a metric by extending the `METRIC_*` enum, filling it in `dashboard_record_epoch()`, and adding it to `charts[]` (all in `ViewDashboard.c`). The A/B toggle in its top-right corner switches to `param_adjust_view` (EDIT controls bound to `app.pending_cfg`).

- PBT: hyperparameters marked "(PBT-Start)" in the registry are start values; the live values are `a->tribe_hp[slot]`. Use those (not `a->cfg`) for learning rate, gamma, exploration std, n-step, BPTT window, batch, grad clip, advantage EMA, z-clip and mutation strength. The list of mutated fields is `hp_table[]` in `Training.c`; rewards are deliberately not in it.

`training.md` describes the training algorithm and its known weak points; keep it in sync when changing `Training.c` or the rewards in `Simulation.c`.

Network self-test: `gcc -O2 -fopenmp nn_check.c NeuralLogic.c -o nn_check.exe` checks the BPTT gradients numerically and that `nn_grow` keeps outputs unchanged. Run it after every change to `NeuralLogic.c`.

Headless check of learning: `headless_check.c` links `Simulation.c Training.c NeuralLogic.c Config.c Persistence.c` (no windows), builds an `arena` via `arena_create()` and loops `arena_epoch_begin/step/end`. It measures the cosine between agent movement and the direction to the nearest opponent; the catch rate alone says little. Args: `everything` (everything_mode + cap 100), `epochs=N`, `grow=N` (growth every N epochs, 0 = off), `split=N` (prey splitting, 0 = off; with splitting on, populations reach ~1900 agents and epochs get slow). A link error `ld returned 5` means the target exe is still running — build to another name.

Source files use CRLF line endings; comments and prompts are German.
