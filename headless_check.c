// Headless-Lerncheck (kein Fenster, keine Prompts):
//   gcc -O3 -march=native -fopenmp headless_check.c Simulation.c Training.c NeuralLogic.c Config.c Persistence.c -o headless_check.exe
// Misst am Ende den mittleren Cosinus zwischen Bewegung und Richtung zum naechsten
// Gegner (Hunter: hin, Prey: weg). Positive Werte zeigen, dass gelernt wird.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"
#include "Training.h"

int main(int argc, char** argv){
    setvbuf(stdout, NULL, _IONBF, 0);
    sim_config cfg;
    cfg_defaults(&cfg);
    cfg.count_agents = 60;
    cfg.hunter_count = 4;
    cfg.epochs = 150;
    for(int i = 1; i < argc; i++){
        if(strcmp(argv[i], "everything") == 0){
            cfg.everything_mode = true;
            cfg.agent_input_cap = 100;
            printf("Everything-Mode aktiv (cap=%d, input=%d)\n", cfg.agent_input_cap, cfg_nn_input(&cfg));
        }
        if(strncmp(argv[i], "epochs=", 7) == 0) cfg.epochs = atoi(argv[i] + 7);
    }
    srand(7);
    arena* a = arena_create(&cfg);
    if(a == NULL){
        printf("arena_create fehlgeschlagen\n");
        return 1;
    }
    printf("Netz: %d -> %dx%d -> %d (%d Parameter)\n",
           a->layout.input, a->layout.hidden, a->layout.layers, a->layout.output, a->layout.param_count);
    for(int e = 0; e < cfg.epochs; e++){
        if(arena_epoch_begin(a, e + 1)){
            while(arena_epoch_running(a)) arena_epoch_step(a);
        }
        arena_epoch_end(a, e + 1);
        if((e + 1) % 25 == 0){
            printf("Epoche %d | Fangquote %.1f%% | Hunter-AVG %.3f | Prey-AVG %.3f | Updates %d\n",
                   e + 1, 100.0 * a->last_epoch_catch_fraction, a->last_epoch_hunter_avg, a->last_epoch_prey_avg, a->last_epoch_rl_updates);
        }
    }

    double hunter_cos = 0.0, prey_cos = 0.0;
    int hunter_n = 0, prey_n = 0;
    for(int i = 0; i < a->count_agents; i++){
        if(a->agents[i].speed < 1e-6) continue;
        if(sim_is_hunter(a, i)){
            int best = -1;
            double bd = 1e30;
            for(int j = a->cfg.hunter_count; j < a->count_agents; j++){
                if(a->agents[j].tot) continue;
                double d = distance_agents(a, i, j);
                if(d < bd){ bd = d; best = j; }
            }
            if(best < 0) continue;
            double dx = a->agents[best].pos[0] - a->agents[i].pos[0];
            double dy = a->agents[best].pos[1] - a->agents[i].pos[1];
            double l = sqrt(dx * dx + dy * dy);
            if(l < 1e-9) continue;
            hunter_cos += (a->agents[i].vel[0] * dx + a->agents[i].vel[1] * dy) / (a->agents[i].speed * l);
            hunter_n++;
        } else {
            if(a->agents[i].tot) continue;
            int best = -1;
            double bd = 1e30;
            for(int j = 0; j < a->cfg.hunter_count; j++){
                double d = distance_agents(a, i, j);
                if(d < bd){ bd = d; best = j; }
            }
            if(best < 0) continue;
            double dx = a->agents[i].pos[0] - a->agents[best].pos[0];
            double dy = a->agents[i].pos[1] - a->agents[best].pos[1];
            double l = sqrt(dx * dx + dy * dy);
            if(l < 1e-9) continue;
            prey_cos += (a->agents[i].vel[0] * dx + a->agents[i].vel[1] * dy) / (a->agents[i].speed * l);
            prey_n++;
        }
    }
    printf("Richtungs-Cosinus: Hunter %.3f (n=%d) | Prey %.3f (n=%d)\n",
           hunter_n > 0 ? hunter_cos / hunter_n : 0.0, hunter_n,
           prey_n > 0 ? prey_cos / prey_n : 0.0, prey_n);
    int own = 0;
    for(int i = 0; i < MAX_COUNT_AGENTS; i++){
        if(a->agent_own_brains[i].p != NULL) own++;
    }
    printf("Private Klon-Gehirne: %d | Geborene Preys letzte Epoche: %d\n", own, a->last_epoch_born_prey);
    arena_destroy(a);
    return 0;
}
