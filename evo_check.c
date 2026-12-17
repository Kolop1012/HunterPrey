// Headless-Test des Evolutions-Modus: baut eine evo_world und laesst sie laufen.
// Aufruf: evo_check preset=datei.cfg epochs=N seed=N log hunter_birth_check mate_sync_check auto=key,max,ende,bend key=value ...
// Bauen: gcc -O3 -fopenmp evo_check.c Model/Evolution.c Model/NeuralLogic.c Model/Config.c Model/EvoCluster.c -o evo_check.exe -lm
#include <omp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Model/Config.h"
#include "Model/Evolution.h"
#include "Model/EvoCluster.h"

static int migration_balance_controls_parameter(const char* key){
    static const char* const controlled[] = {
        "evo_graze_efficiency", "evo_catch_efficiency", "max_speed_prey", "max_speed_hunter",
        "prey_agility", "hunter_agility", "evo_predation_size_ratio", "evo_immigrant_energy"
    };
    for(int i = 0; i < (int)(sizeof(controlled) / sizeof(controlled[0])); i++){
        if(strcmp(key, controlled[i]) == 0) return 1;
    }
    return 0;
}

static int verify_default_input_genomes(const evo_world* w){
    int checked = 0;
    for(int i = 0; i < w->count; i++){
        const evo_agent* a = &w->agents[i];
        if(!a->alive) continue;
        if(a->g.inputs != EVO_CORE_INPUT || a->brain.L.input != EVO_CORE_INPUT || a->born.L.input != EVO_CORE_INPUT
           || a->g.grass_precision){
            fprintf(stderr, "Frisches Genom %lld startet nicht mit %d Inputs und gemitteltem Grassinn\n", a->id, EVO_CORE_INPUT);
            return 0;
        }
        checked++;
    }
    if(checked == 0){
        fprintf(stderr, "Keine frischen Genome fuer den Input-Startwert geprueft\n");
        return 0;
    }
    return 1;
}

static int verify_evolution_invariants(const evo_world* w, const sim_config* initial_cfg){
    long long immigrants = w->st[EVO_HUNTER].immigrants + w->st[EVO_PREY].immigrants;
    for(int i = 0; i < w->count; i++){
        const evo_agent* a = &w->agents[i];
        if(!a->alive) continue;
        if(a->g.inputs < EVO_CORE_INPUT || a->g.inputs > EVO_INPUT
           || a->brain.L.input != a->g.inputs || a->born.L.input != a->g.inputs){
            fprintf(stderr, "Ungueltige Input-Gen-/Netzform bei Agent %lld\n", a->id);
            return 0;
        }
        for(int o = 0; o < a->born.L.output; o++){
            bool connected = false;
            for(int m = 0; m < a->born.L.memory; m++) if(NN_W_OUT(&a->born.L, &a->born, o, m) != 0.0){ connected = true; break; }
            if(!connected){
                fprintf(stderr, "Ausgang %d bei Agent %lld ist nicht verbunden\n", o, a->id);
                return 0;
            }
        }
        const float* in = w->inputs + (size_t)i * EVO_INPUT;
        for(int k = 0; k < EVO_CORE_INPUT; k++){
            if(in[k] < 0.0 || in[k] > 1.0){
                fprintf(stderr, "Kern-Input %d bei Agent %lld ist nicht normiert\n", k, a->id);
                return 0;
            }
        }
    }
    for(int s = 0; s < 2; s++){
        int minimum = s == EVO_HUNTER ? w->eff.evo_min_hunters : w->eff.evo_min_prey;
        if(!w->is_composite && w->alive_n[s] < minimum){
            fprintf(stderr, "%s unter Mindestzahl: %d von %d\n", s == EVO_HUNTER ? "Hunter" : "Preys", w->alive_n[s], minimum);
            return 0;
        }
    }
    if(!w->is_composite && initial_cfg->evo_migration_balance && immigrants > 0
       && w->cfg.max_speed_hunter == initial_cfg->max_speed_hunter
       && w->cfg.max_speed_prey == initial_cfg->max_speed_prey
       && w->cfg.evo_graze_efficiency == initial_cfg->evo_graze_efficiency
       && w->cfg.evo_catch_efficiency == initial_cfg->evo_catch_efficiency
       && w->cfg.evo_predation_size_ratio == initial_cfg->evo_predation_size_ratio
       && w->immigrant_energy[EVO_HUNTER] == initial_cfg->evo_immigrant_energy
       && w->immigrant_energy[EVO_PREY] == initial_cfg->evo_immigrant_energy){
        fprintf(stderr, "Migration hat trotz Zuwanderern keine Balance angepasst\n");
        return 0;
    }
    if(!w->is_composite && initial_cfg->evo_migration_balance && immigrants > 0
       && (initial_cfg->evo_world_drift || initial_cfg->evo_world_drift_all)){
        int drift_count = initial_cfg->evo_world_drift_all ? EVO_DRIFT_COUNT : EVO_DRIFT_BASIC;
        bool non_overlapping_drift = false;
        for(int k = 0; k < drift_count; k++){
            const char* key = evo_drift_name(k);
            if(migration_balance_controls_parameter(key)){
                if(fabs(w->drift_f[k] - 1.0) > 1e-12){
                    fprintf(stderr, "Migration-Balance hat ueberlappende Welt-Drift fuer %s nicht ueberstimmt\n", key);
                    return 0;
                }
            } else if(fabs(w->drift_f[k] - 1.0) > 1e-12){
                non_overlapping_drift = true;
            }
        }
        if(!non_overlapping_drift){
            fprintf(stderr, "Welt-Drift blieb fuer alle nicht-ueberlappenden Werte aus\n");
            return 0;
        }
    }
    for(int i = 0; !w->is_composite && i < initial_cfg->auto_count; i++){
        const cfg_automation* au = &initial_cfg->autos[i];
        const cfg_param* p = cfg_param_find(au->key);
        if(!cfg_automatable(p) || au->bypass) continue;
        int duplicates = 0;
        for(int j = 0; j < initial_cfg->auto_count; j++) duplicates += strcmp(initial_cfg->autos[j].key, au->key) == 0;
        if(duplicates > 1) continue;
        double start = cfg_get(initial_cfg, p);
        double expected = cfg_automation_value(au, start, initial_cfg->epochs);
        expected = fmin(p->max, fmax(p->min, expected));
        double actual = cfg_get(&w->cfg, p);
        double tolerance = 1e-9 * fmax(1.0, fabs(expected));
        if(initial_cfg->evo_migration_balance && immigrants > 0 && migration_balance_controls_parameter(au->key)){
            if(fabs(expected - start) > tolerance && fabs(actual - expected) <= tolerance){
                fprintf(stderr, "Migration-Balance hat Automation von %s nicht ueberstimmt\n", au->key);
                return 0;
            }
        } else if(fabs(actual - expected) > tolerance){
            fprintf(stderr, "Automation von %s blieb nicht aktiv\n", au->key);
            return 0;
        }
        if(!initial_cfg->evo_migration_balance && strcmp(au->key, "evo_immigrant_energy") == 0
           && (fabs(w->immigrant_energy[EVO_HUNTER] - actual) > tolerance
               || fabs(w->immigrant_energy[EVO_PREY] - actual) > tolerance)){
            fprintf(stderr, "Automation der Zuwandererenergie erreichte die Laufzeitwerte nicht\n");
            return 0;
        }
    }
    return 1;
}

int main(int argc, char** argv){
    setvbuf(stdout, NULL, _IONBF, 0);
    sim_config cfg;
    cfg_defaults(&cfg);
    cfg.evo_mode = true;
    cfg.epochs = 20;
    unsigned seed = 7;
    bool log = false, cluster = false, hunter_birth_check = false, mate_sync_check = false, hunter_birth_in_late_run = false;
    for(int i = 1; i < argc; i++){
        if(strncmp(argv[i], "seed=", 5) == 0){ seed = (unsigned)atoi(argv[i] + 5); continue; }
        if(strcmp(argv[i], "log") == 0){ log = true; continue; }
        if(strcmp(argv[i], "cluster") == 0){ cluster = true; continue; }
        if(strcmp(argv[i], "hunter_birth_check") == 0){ hunter_birth_check = true; continue; }
        if(strcmp(argv[i], "mate_sync_check") == 0){ mate_sync_check = true; hunter_birth_check = true; continue; }
        if(strncmp(argv[i], "auto=", 5) == 0){
            char key[40];
            double max_value, bend;
            int end_epoch;
            if(cfg.auto_count >= CFG_AUTO_MAX
               || sscanf(argv[i] + 5, "%39[^,],%lf,%d,%lf", key, &max_value, &end_epoch, &bend) != 4
               || !cfg_automatable(cfg_param_find(key))){
                fprintf(stderr, "Ungueltige Automatisierung: %s\n", argv[i]);
                return 2;
            }
            for(int k = 0; k < cfg.auto_count; k++){
                if(strcmp(cfg.autos[k].key, key) == 0){
                    fprintf(stderr, "Doppelte Automatisierung: %s\n", key);
                    return 2;
                }
            }
            cfg_automation* au = &cfg.autos[cfg.auto_count++];
            snprintf(au->key, sizeof(au->key), "%s", key);
            au->max_value = max_value;
            au->end_epoch = end_epoch < 2 ? 2 : end_epoch;
            au->bend = bend;
            continue;
        }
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
    if(mate_sync_check){
        cfg.evo_mate_output = true;
        cfg.evo_sexual_start = 1.0;
    }
    cfg_validate(&cfg);
    sim_config initial_cfg = cfg;
    evo_world* w = evo_create(&cfg, seed);
    if(w == NULL){ printf("evo_create fehlgeschlagen\n"); return 1; }
    if(!verify_default_input_genomes(w)){ evo_destroy(w); return 1; }
    if(log) evo_open_log(w, "network_persistent", seed);
    double agent_steps = 0.0;
    double t0 = omp_get_wtime();
    for(int e = 1; e <= cfg.epochs; e++){
        double te = omp_get_wtime();
        evo_epoch_begin(w, e);
        int hunter_births_before_epoch = w->st[EVO_HUNTER].births;
        for(int s = 0; s < w->cfg.evo_epoch_steps; s++){
            evo_step(w);
            agent_steps += w->alive_n[0] + w->alive_n[1];
        }
        evo_epoch_end(w, e, omp_get_wtime() - te);
        if(hunter_birth_check && e > cfg.epochs / 2
           && w->st[EVO_HUNTER].births > hunter_births_before_epoch) hunter_birth_in_late_run = true;
        if(getenv("STAG_DIAG")) printf("  Stagnation %.2f (H %.2f = %.0f Steps je Ereignis, P %.2f = %.0f), Drift %.3f\n", w->stagnation, w->stag_species[0], w->stag_steps[0], w->stag_species[1], w->stag_steps[1], w->stag_drift);
    }
    evo_update_stats(w);
    if(hunter_birth_check && !hunter_birth_in_late_run){
        fprintf(stderr, "Hunter haben in der zweiten Laufhaelfte keine Geburt\n");
        evo_destroy(w);
        return 1;
    }
    if(!verify_evolution_invariants(w, &initial_cfg)){ evo_destroy(w); return 1; }
    for(int s = 0; s < 2; s++){
        const evo_species_stats* st = &w->st[s];
        printf("%s: lebend %d | Gene: Groesse %.2f Muskel %.2f Sicht %.2f Schwelle %.2f Invest %.2f Fruchtbar %.0f Mutation %.3f sexuell %.0f%% Inputs %.2f | Netz %.1f x %.1f, GRU %.1f, Verbindungen %.0f%%, Verdrahtung %.2f | Hebb %.4f (A %.2f B %.2f C %.2f D %.2f) | Energie %.2f | Alter %.0f\n",
               s == 0 ? "Hunter" : "Preys", st->alive, st->mean[0], st->mean[1], st->mean[2], st->mean[3], st->mean[4], st->mean[5],
               st->mean[6], 100.0 * st->mean[7], st->mean[29], st->mean_hidden, st->mean_layers, st->mean_memory, 100.0 * st->mean_density, st->mean[8],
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
