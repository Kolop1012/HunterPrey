# HunterPrey

Build (MSYS2 gcc, Windows only):

    gcc -O3 -march=native -fopenmp main.c Simulation.c Training.c Render.c NeuralLogic.c Config.c Persistence.c -o SIMPLY_RL.exe -lgdi32

`-march=native` ties the exe to this CPU family; use `-mavx2 -mfma` or drop it for a portable build. Do not compile `RL.c` (old single-file version, kept only as reference, no longer matches the headers).

Layout: `main.c` entry point, `Simulation.c` game logic, `Training.c` RL + hall of fame + epoch loop, `Render.c` Win32 windows (Agent Arena + dark-mode Dashboard with metric charts), input, `NeuralLogic.c` network math, `Persistence.c` checkpoints + CSV logs (`network_persistent/`), `Config.c/.h` defines and runtime settings (`last_config.cfg`).

`training.md` describes the training algorithm and its known weak points; keep it in sync when changing `Training.c` or the rewards in `Simulation.c`.

`training.md` describes the training algorithm and its known weak points; keep it in sync when changing `Training.c` or the rewards in `Simulation.c`.

Networks are stored packed in `neural_net.p` (see `NeuralLogic.h`, access via `NN_W_IN` etc.); call `nn_update_layout()` after changing `NN_HIDDEN_RT`/`NN_LAYERS_RT`.

The dashboard opens at startup (`render_init_dashboard()`), gets its data from `dashboard_record_epoch()` in `main.c` and repaints at most every 100 ms; window messages are pumped from `process_global_hotkeys()`. Its X button only minimises it. To add a metric: extend the `METRIC_*` enum, fill it in `dashboard_record_epoch()`, add it to `charts[]` (all in `Render.c`). Use the W variants of Win32 calls (`DefWindowProcW` etc.), the project is not built with UNICODE.

Per-agent work (simulation step, training step) runs in OpenMP loops; anything touched there must be per-agent state. Results are independent of the thread count.

Source files use CRLF line endings; comments and prompts are German.
