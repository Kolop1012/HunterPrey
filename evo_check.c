// Headless-Test des Evolutions-Modus: baut eine evo_world und laesst sie laufen.
// Aufruf: evo_check preset=datei.cfg epochs=N seed=N log key=value ...  (jeder Registry-Schluessel; spaetere Argumente gewinnen)
// Bauen: gcc -O3 -fopenmp evo_check.c Model/Evolution.c Model/NeuralLogic.c Model/Config.c -o evo_check -lm
#include <omp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Model/Config.h"
#include "Model/Evolution.h"
#include "Model/EvoCluster.h"

int main(int argc, char** argv){
    setvbuf(stdout, NULL, _IONBF, 0);
    sim_config cfg;
    cfg_defaults(&cfg);
    cfg.evo_mode = true;
    cfg.epochs = 20;
    unsigned seed = 7;
    bool log = false, cluster = false;
    for(int i = 1; i < argc; i++){
        if(strncmp(argv[i], "seed=", 5) == 0){ seed = (unsigned)atoi(argv[i] + 5); continue; }
        if(strcmp(argv[i], "log") == 0){ log = true; continue; }
        if(strcmp(argv[i], "cluster") == 0){ cluster = true; continue; }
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
    double agent_steps = 0.0;
    double t0 = omp_get_wtime();
    for(int e = 1; e <= cfg.epochs; e++){
        double te = omp_get_wtime();
        evo_epoch_begin(w, e);
        for(int s = 0; s < w->cfg.evo_epoch_steps; s++){
            evo_step(w);
            for(int i = 0; i < w->count; i++) agent_steps += w->agents[i].alive;
        }
        evo_epoch_end(w, e, omp_get_wtime() - te);
        if(getenv("STAG_DIAG")) printf("  Stagnation %.2f (H %.2f = %.0f Steps je Ereignis, P %.2f = %.0f), Drift %.3f\n", w->stagnation, w->stag_species[0], w->stag_steps[0], w->stag_species[1], w->stag_steps[1], w->stag_drift);
    }
    evo_update_stats(w);
    for(int s = 0; s < 2; s++){
        const evo_species_stats* st = &w->st[s];
        printf("%s: lebend %d | Gene: Groesse %.2f Muskel %.2f Sicht %.2f Schwelle %.2f Invest %.2f Fruchtbar %.0f Mutation %.3f sexuell %.0f%% | Netz %.1f x %.1f, GRU %.1f, Verbindungen %.0f%%, Verdrahtung %.2f | Hebb %.4f (A %.2f B %.2f C %.2f D %.2f) | Energie %.2f | Alter %.0f\n",
               s == 0 ? "Hunter" : "Preys", st->alive, st->mean[0], st->mean[1], st->mean[2], st->mean[3], st->mean[4], st->mean[5],
               st->mean[6], 100.0 * st->mean[7], st->mean_hidden, st->mean_layers, st->mean_memory, 100.0 * st->mean_density, st->mean[8],
               st->mean[9], st->mean[10], st->mean[11], st->mean[12], st->mean[13], st->mean_energy, st->mean_age);
    }
    printf("Stagnation %.2f, letztes Fenster:", w->stagnation);
    for(int s = 0; s < 2; s++){
        const long long* n = w->stag_count[s];
        printf(" %s %.2f (%.0f Steps je Ereignis: Geburten %lld, gefressen %lld, verhungert %lld, Alter %lld, Zuwanderer %lld)%s", s == 0 ? "Hunter" : "Preys",
               w->stag_species[s], w->stag_steps[s], n[0], n[1], n[2], n[3], n[4], s == 0 ? " |" : "\n");
    }
    if(w->cfg.evo_grass_cap) printf("Gras gesamt %.1f, Grenze %.1f\n", w->grass_total, w->grass_limit);
    printf("Zuwanderer: Hunter %lld, Preys %lld", w->st[0].immigrants, w->st[1].immigrants);
    if(w->cfg.evo_world_drift || w->cfg.evo_world_drift_all){
        printf(" | Welt-Drift:");
        for(int k = 0; k < EVO_DRIFT_COUNT; k++) if(w->drift_f[k] != 1.0) printf(" %s x%.2f", evo_drift_name(k), w->drift_f[k]);
    }
    printf("\n");
    printf("Laufzeit %.1f s  (%.0f Agenten-Steps, %.2f us je Agent und Step)\n", omp_get_wtime() - t0, agent_steps,
        1e6 * (omp_get_wtime() - t0) / (agent_steps > 0 ? agent_steps : 1));
    if(cluster){
        // genetische Cluster-Analyse beider Arten (wie das Cluster-Fenster)
        for(int sp = 0; sp < 2; sp++){
            evo_cluster_result r = {0};
            double t0 = omp_get_wtime();
            evo_cluster_compute(w, sp, &r);
            printf("\n%s: %d Agenten, K = %d (PCs %d, PC1 %.0f %%, PC2 %.0f %%), F_ST gesamt %.2f, Merkmale %.2f, Marker %.2f  [%.2f s]\n",
                sp == EVO_HUNTER ? "Hunter" : "Preys", r.n, r.k, r.pcs, 100 * r.var_pc[0], 100 * r.var_pc[1],
                r.fst_all, r.fst_traits, r.fst_markers, omp_get_wtime() - t0);
            printf("  Gap:");
            for(int k = 1; k <= EVO_CL_MAX; k++) if(r.gap[k] == r.gap[k]) printf(" K%d=%.2f", k, r.gap[k]);
            printf("\n");
            for(int c = 0; c < r.k; c++){
                printf("  Cluster %d: %4d (Gen %.1f, sexuell %.0f %%, Q %d/%d/%d/%d)", c + 1, r.size[c], r.gen[c], 100 * r.sexual[c],
                    r.quad[c][0], r.quad[c][1], r.quad[c][2], r.quad[c][3]);
                int used[EVO_CL_TRAITS] = {0};
                for(int t = 0; t < 3; t++){
                    int b = -1;
                    for(int j = 0; j < EVO_CL_TRAITS; j++) if(!used[j] && (b < 0 || fabs(r.trait_z[c][j]) > fabs(r.trait_z[c][b]))) b = j;
                    used[b] = 1;
                    printf("  %s %+.1fs", evo_cl_trait_names[b], r.trait_z[c][b]);
                }
                printf("  | Paarung:");
                for(int d = 0; d < r.k; d++) printf(" %.0f%%", 100 * r.accept[c][d]);
                printf("\n");
            }
            for(int m = 0; m < r.k - 1; m++) printf("  UPGMA %d: %d + %d bei %.2f\n", m, r.merge[m][0], r.merge[m][1], r.merge_h[m]);
            evo_cluster_free(&r);
        }
    }
    evo_destroy(w);
    return 0;
}
