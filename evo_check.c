// Headless-Test des Evolutions-Modus: baut eine evo_world und laesst sie laufen.
// Aufruf: evo_check preset=datei.cfg epochs=N seed=N log key=value ...  (jeder Registry-Schluessel; spaetere Argumente gewinnen)
// Bauen: gcc -O3 -fopenmp evo_check.c Model/Evolution.c Model/NeuralLogic.c Model/Config.c -o evo_check -lm
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Model/Config.h"
#include "Model/Evolution.h"

int main(int argc, char** argv){
    setvbuf(stdout, NULL, _IONBF, 0);
    sim_config cfg;
    cfg_defaults(&cfg);
    cfg.evo_mode = true;
    cfg.epochs = 20;
    unsigned seed = 7;
    bool log = false;
    for(int i = 1; i < argc; i++){
        if(strncmp(argv[i], "seed=", 5) == 0){ seed = (unsigned)atoi(argv[i] + 5); continue; }
        if(strcmp(argv[i], "log") == 0){ log = true; continue; }
        if(strncmp(argv[i], "preset=", 7) == 0){
            if(!cfg_load_file(&cfg, argv[i] + 7)) printf("Preset nicht lesbar: %s\n", argv[i] + 7);
            cfg.evo_mode = true;
            continue;
        }
        const char* eq = strchr(argv[i], '=');
        if(eq == NULL) continue;
        char key[64];
        size_t len = (size_t)(eq - argv[i]) < sizeof(key) - 1 ? (size_t)(eq - argv[i]) : sizeof(key) - 1;
        memcpy(key, argv[i], len);
        key[len] = '\0';
        const cfg_param* p = cfg_param_find(key);
        if(p != NULL) cfg_set(&cfg, p, atof(eq + 1));
        else printf("Unbekannter Schluessel: %s\n", key);
    }
    cfg_validate(&cfg);
    evo_world* w = evo_create(&cfg, seed);
    if(w == NULL){ printf("evo_create fehlgeschlagen\n"); return 1; }
    if(log) evo_open_log(w, "network_persistent", seed);
    double t0 = omp_get_wtime();
    for(int e = 1; e <= cfg.epochs; e++){
        double te = omp_get_wtime();
        evo_epoch_begin(w, e);
        for(int s = 0; s < w->cfg.evo_epoch_steps; s++) evo_step(w);
        evo_epoch_end(w, e, omp_get_wtime() - te);
    }
    evo_update_stats(w);
    for(int s = 0; s < 2; s++){
        const evo_species_stats* st = &w->st[s];
        printf("%s: lebend %d | Gene: Groesse %.2f Muskel %.2f Sicht %.2f Schwelle %.2f Invest %.2f Fruchtbar %.0f Mutation %.3f sexuell %.0f%% | Netz %.1f x %.1f, GRU %.1f, Verbindungen %.0f%%, Verdrahtung %.2f | Hebb %.4f (A %.2f B %.2f C %.2f D %.2f) | Energie %.2f | Alter %.0f\n",
               s == 0 ? "Hunter" : "Preys", st->alive, st->mean[0], st->mean[1], st->mean[2], st->mean[3], st->mean[4], st->mean[5],
               st->mean[6], 100.0 * st->mean[7], st->mean_hidden, st->mean_layers, st->mean_memory, 100.0 * st->mean_density, st->mean[8],
               st->mean[9], st->mean[10], st->mean[11], st->mean[12], st->mean[13], st->mean_energy, st->mean_age);
    }
    printf("Laufzeit %.1f s\n", omp_get_wtime() - t0);
    evo_destroy(w);
    return 0;
}
