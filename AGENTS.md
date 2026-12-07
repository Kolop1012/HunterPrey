# HunterPrey

Build (MSYS2 gcc, Windows only):

    gcc -O2 -fopenmp main.c Simulation.c Training.c Render.c NeuralLogic.c Config.c -o SIMPLY_RL.exe -lgdi32

Layout: `main.c` entry point, `Simulation.c` game logic, `Training.c` RL + hall of fame + epoch loop, `Render.c` Win32 window/input, `NeuralLogic.c` network math, `Config.c/.h` defines and runtime settings (`last_config.cfg`).

Source files use CRLF line endings; comments and prompts are German.
