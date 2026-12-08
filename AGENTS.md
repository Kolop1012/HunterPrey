# HunterPrey

Build (MSYS2 gcc, Windows only):

    gcc -O3 -march=native -fopenmp main.c Simulation.c Training.c Render.c NeuralLogic.c Config.c Persistence.c -o SIMPLY_RL.exe -lgdi32

`-march=native` ties the exe to this CPU family; use `-mavx2 -mfma` or drop it for a portable build. Do not compile `RL.c` (old single-file version, kept only as reference, no longer matches the headers).

Layout: `main.c` entry point, `Simulation.c` game logic, `Training.c` RL + hall of fame + epoch loop, `Render.c` Win32 windows (Agent Arena + dark-mode Dashboard with metric charts), input, `NeuralLogic.c` network math, `Persistence.c` checkpoints + CSV logs (`network_persistent/`), `Config.c/.h` defines and runtime settings (`last_config.cfg`).

`training.md` describes the training algorithm and its known weak points; keep it in sync when changing `Training.c` or the rewards in `Simulation.c`.

`training.md` describes the training algorithm and its known weak points; keep it in sync when changing `Training.c` or the rewards in `Simulation.c`.

Networks are stored packed in `neural_net.p` (see `NeuralLogic.h`, access via `NN_W_IN` etc.); call `nn_update_layout()` after changing `NN_HIDDEN_RT`/`NN_LAYERS_RT`.

The dashboard opens at startup (`render_init_dashboard()`), gets its data from `dashboard_record_epoch()` in `main.c` and repaints at most every 100 ms; window messages are pumped from `process_global_hotkeys()`. Its X button only minimises it. To add a metric: extend the `METRIC_*` enum, fill it in `dashboard_record_epoch()`, add it to `charts[]` (all in `Render.c`). Use the W variants of Win32 calls (`DefWindowProcW` etc.), the project is not built with UNICODE.

`COUNT_AGENTS` is the live agent count: it grows during an epoch when preys split and `end_training_epoch()` resets it to `COUNT_AGENTS_BASE` (set in `init_agents()`). Tribes come from `agent_tribe[]` (`brain_slot()`), set by `assign_tribes()`, inherited by clones. Per-agent arrays are sized `MAX_COUNT_AGENTS`; gradient buffers of clones are allocated lazily.

Per-agent work (simulation step, training step) runs in OpenMP loops; anything touched there must be per-agent state. Results are independent of the thread count. Network weights are shared by a tribe (`brain_slot(i)` in `Simulation.h`), so they are read-only inside those loops: agents sum gradients into their own `grad_buffer`, and only `apply_gradients()` in `Training.c` (serial) changes weights.

Headless check of learning (no window, no prompts): compile `Simulation.c Training.c NeuralLogic.c Config.c` with a small `main` that stubs the `Render.h` symbols, sets the config globals, calls `nn_update_layout()`, `init_agents()`, `init_training()` and loops `epoche(e, false)`. Measure the cosine between agent movement and the direction to the nearest opponent; the catch rate alone says little. A link error `ld returned 5` means `SIMPLY_RL.exe` is still running.

Source files use CRLF line endings; comments and prompts are German.
