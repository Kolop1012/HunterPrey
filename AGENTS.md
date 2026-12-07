# HunterPrey

Build (MSYS2 gcc, Windows only):

    gcc -O3 -march=native -fopenmp main.c Simulation.c Training.c Render.c NeuralLogic.c Config.c Persistence.c -o SIMPLY_RL.exe -lgdi32

`-march=native` ties the exe to this CPU family; use `-mavx2 -mfma` or drop it for a portable build. Do not compile `RL.c` (old single-file version, kept only as reference, no longer matches the headers).

Layout: `main.c` entry point, `Simulation.c` game logic, `Training.c` RL + hall of fame + epoch loop, `Render.c` Win32 windows (Agent Arena + dark-mode Dashboard with metric charts), input, `NeuralLogic.c` network math, `Persistence.c` checkpoints + CSV logs (`network_persistent/`), `Config.c/.h` defines and runtime settings (`last_config.cfg`).

Networks are stored packed in `neural_net.p` (see `NeuralLogic.h`, access via `NN_W_IN` etc.); call `nn_update_layout()` after changing `NN_HIDDEN_RT`/`NN_LAYERS_RT`.

`render_init_dashboard()` opens the dashboard at startup (also in fast mode); it refreshes once per epoch (`render_dashboard()` in main). Closing it only hides it.

Per-agent work (simulation step, training step) runs in OpenMP loops; anything touched there must be per-agent state. Results are independent of the thread count.

Source files use CRLF line endings; comments and prompts are German.
