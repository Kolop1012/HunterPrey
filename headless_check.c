#include <omp.h>
// Headless-Lerncheck (kein Fenster, keine Prompts):
//   gcc -O3 -march=native -fopenmp headless_check.c Simulation.c Training.c NeuralLogic.c Config.c Persistence.c -o headless_check.exe
// Argumente: everything (Everything-Mode, cap 100), epochs=N, grow=N (Wachstum alle N Epochen, 0 = aus),
// split=N (Prey-Teilung nach N ungesehenen Steps, 0 = aus), arch (PBT der Netz-Architektur, Sippen ab 4 Agenten),
// sowie jeder Config-Schluessel als key=value (z. B. anchor_eval_every=2).
// Misst am Ende den mittleren Cosinus zwischen Bewegung und Richtung zum naechsten
// Gegner (Hunter: hin, Prey: weg). Positive Werte zeigen, dass gelernt wird.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "Model/Config.h"
#include "Model/NeuralLogic.h"
#include "Model/Simulation.h"
#include "Model/Population.h"
#include "Model/Training.h"
#include "Model/Persistence.h"

static double benchmark(arena* a, int scripted_group, int episodes){
    return arena_benchmark(a, scripted_group, episodes);
}

// PBT ueber Arenen (pop_size > 1): alle Arenen lernen, alle pop_every Epochen Auswahl je Rolle.
static int run_population(const sim_config* cfg){
    double t_start = omp_get_wtime();
    population* p = pop_create(cfg);
    if(p == NULL){
        printf("pop_create fehlgeschlagen\n");
        return 1;
    }
    printf("Population: %d Arenen, Auswahl alle %d Epochen\n", p->size, cfg->pop_every);
    for(int e = 0; e < cfg->epochs; e++){
        pop_run_epoch(p, e + 1);
        if(pop_maybe_select(p, e + 1, 3)){
            printf("Epoche %d Auswahl:\n", e + 1);
            for(int k = 0; k < p->size; k++){
                arena* a = p->arenas[k];
                printf("  Arena %d: Hunter %.3f%s | Preys %.3f%s | LR H %.2g P %.2g | STD H %.3f P %.3f | gamma H %.4f\n", k,
                       p->fitness[k][0], p->copied_from[k][0] >= 0 ? " (kopiert)" : "",
                       p->fitness[k][1], p->copied_from[k][1] >= 0 ? " (kopiert)" : "",
                       a->tribe_hp[0].actor_lr, a->tribe_hp[SIPPEN_MAX].actor_lr,
                       a->tribe_hp[0].action_std, a->tribe_hp[SIPPEN_MAX].action_std, a->tribe_hp[0].rl_gamma);
            }
        }
    }
    double best[2] = {0.0, 0.0};
    for(int k = 0; k < p->size; k++){
        double h = 1.0 - benchmark(p->arenas[k], 1, 5), q = benchmark(p->arenas[k], 0, 5);
        printf("Ende Arena %d: Benchmark Hunter %.3f | Preys %.3f\n", k, h, q);
        if(h > best[0]) best[0] = h;
        if(q > best[1]) best[1] = q;
    }
    printf("Beste Arena: Hunter %.3f | Preys %.3f\n", best[0], best[1]);
    printf("Laufzeit: %.0f s\n", omp_get_wtime() - t_start);
    pop_destroy(p);
    return 0;
}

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
        if(strncmp(argv[i], "split=", 6) == 0) cfg.prey_split_steps = atoi(argv[i] + 6);
        // Automatisierung: auto=<key>,<max>,<end_epoch>,<bend>
        if(strncmp(argv[i], "auto=", 5) == 0 && cfg.auto_count < CFG_AUTO_MAX){
            cfg_automation* au = &cfg.autos[cfg.auto_count];
            if(sscanf(argv[i] + 5, "%39[^,],%lf,%d,%lf", au->key, &au->max_value, &au->end_epoch, &au->bend) == 4) cfg.auto_count++;
            continue;
        }
        // Jeder andere Registry-Schluessel als key=value, z. B. anchor_eval_every=2
        const char* eq = strchr(argv[i], '=');
        if(eq != NULL){
            char key[64];
            size_t len = (size_t)(eq - argv[i]) < sizeof(key) - 1 ? (size_t)(eq - argv[i]) : sizeof(key) - 1;
            memcpy(key, argv[i], len);
            key[len] = '\0';
            const cfg_param* p = cfg_param_find(key);
            if(p != NULL) cfg_set(&cfg, p, atof(eq + 1));
        }
        if(strcmp(argv[i], "arch") == 0){
            cfg.pbt_architecture = true;
            cfg.sippen_min_agents = 4;   // mehrere Sippen je Gruppe, sonst gibt es nichts zu vergleichen
        }
        if(strncmp(argv[i], "grow=", 5) == 0) cfg.grow_every_epochs = atoi(argv[i] + 5);
    }
    unsigned seed = 7;
    bool persist = false;   // persist: Session-Ordner + Logs in network_persistent/ wie die GUI (fuer tools/analyze_sessions.py)
    for(int i = 1; i < argc; i++){
        if(strncmp(argv[i], "seed=", 5) == 0) seed = (unsigned)atoi(argv[i] + 5);
        if(strcmp(argv[i], "persist") == 0) persist = true;
    }
    srand(seed);
    if(cfg.pop_size > 1) return run_population(&cfg);
    double t_start = omp_get_wtime();
    double last_catch = 0.0, last_born = 0.0, last_steps = 0.0, last_hunter = 0.0, last_hborn = 0.0, last_hstarved = 0.0;
    int last_n = 0;
    arena* a = arena_create(&cfg);
    if(a == NULL){
        printf("arena_create fehlgeschlagen\n");
        return 1;
    }
    printf("Netz: %d -> Encoder %dx%d -> GRU %d -> %d (%d Parameter)\n",
           a->layout.input, a->layout.hidden, a->layout.layers, a->layout.memory, a->layout.output, a->layout.param_count);
    int crossovers = 0;
    if(persist) persistence_begin_session(a, seed, NULL);
    for(int e = 0; e < cfg.epochs; e++){
        double t_epoch = omp_get_wtime();
        if(arena_epoch_begin(a, e + 1)){
            while(arena_epoch_running(a)) arena_epoch_step(a);
        }
        arena_epoch_end(a, e + 1);
        if(persist) persistence_log_epoch(a, e + 1, omp_get_wtime() - t_epoch, false);
        if(getenv("AUTO_DIAG") != NULL){
            for(int k = 0; k < a->cfg.auto_count; k++){
                const cfg_param* p = cfg_param_find(a->cfg.autos[k].key);
                if(p != NULL) printf("E%3d %s = %g\n", e + 1, p->key, cfg_get(&a->cfg, p));
            }
        }
        if(getenv("CRITIC_DIAG") != NULL){
            // je Gruppe: Explained Variance, mittleres V, Mittel/Streuung der Ziele, mittlerer |Advantage|
            for(int g = 0; g < 2; g++){
                double err2 = 0, sum = 0, sq = 0, vs = 0, aa = 0; long long n = 0;
                for(int i = 0; i < a->count_agents; i++){
                    if(sim_is_hunter(a, i) != (g == 0)) continue;
                    err2 += a->train_stats[i].value_err2; sum += a->train_stats[i].target_sum; sq += a->train_stats[i].target_sq;
                    vs += a->train_stats[i].value_sum; aa += a->train_stats[i].adv_abs; n += a->train_stats[i].updates;
                }
                if(n == 0) continue;
                double mean = sum / n, var = sq / n - mean * mean;
                printf("E%3d %s kind=%d EV=%6.2f V=%7.3f Ziel=%7.3f sd=%6.3f |A|=%6.3f rmse=%6.3f\n", e + 1, g == 0 ? "H" : "P",
                       (int)a->last_epoch_kind, 1.0 - (err2 / n) / var, vs / n, mean, sqrt(var > 0 ? var : 0), aa / n, sqrt(err2 / n));
            }
        }
        if(e >= cfg.epochs - 50 && a->last_epoch_kind == EPOCH_NORMAL){
            last_catch += a->last_epoch_catch_fraction;
            last_born += a->last_epoch_born_prey;
            last_steps += a->last_epoch_steps;
            last_hunter += a->last_epoch_hunter_avg;
            last_hborn += a->last_epoch_born_hunters;
            last_hstarved += a->last_epoch_starved_hunters;
            last_n++;
        }
        for(int k = 0; k < a->evolution_event_count; k++){
            if(a->evolution_events[k].type == 'X') crossovers++;
        }
        for(int g = 0; g < 2; g++){
            if(a->last_epoch_plateau[g]) printf("  Epoche %d: Plateau %s (Anker-Ergebnis %.3f)\n", e + 1, g == 0 ? "Hunter" : "Preys", a->last_anchor_score[g]);
        }
        if((e + 1) % 25 == 0){
            printf("Epoche %d | Fangquote %.1f%% | Hunter-AVG %.3f | Prey-AVG %.3f | Updates %d | Netz %dx%d GRU %d | LR %.2g | N-Step %.1f | STD %.3f\n",
                   e + 1, 100.0 * a->last_epoch_catch_fraction, a->last_epoch_hunter_avg, a->last_epoch_prey_avg, a->last_epoch_rl_updates,
                   (int)a->mean_hidden, (int)(a->mean_layers + 0.5), (int)a->mean_memory, a->mean_actor_lr, a->mean_n_step, a->current_action_std);
            printf("           Steps %d | Hunger-Grenze %d | Hunter geboren %d, verhungert %d | Preys geboren %d\n",
                   a->last_epoch_steps, a->starve_limit, a->last_epoch_born_hunters, a->last_epoch_starved_hunters, a->last_epoch_born_prey);
        }
    }

    if(last_n > 0){
        printf("Letzte 50 Epochen (normale, n=%d): Fangquote %.1f%% | Geborene Preys %.1f | Steps %.0f | Hunter-Score %.3f\n",
               last_n, 100.0 * last_catch / last_n, last_born / last_n, last_steps / last_n, last_hunter / last_n);
        printf("Letzte 50 Epochen: Hunter geboren %.1f, verhungert %.1f je Epoche\n", last_hborn / last_n, last_hstarved / last_n);
    }
    double hunter_bench = 1.0 - benchmark(a, 1, 5);
    double prey_bench = benchmark(a, 0, 5);
    printf("Benchmark Hunter vs. Skript-Preys (hoeher = besser): %.3f\n", hunter_bench);
    printf("Benchmark Preys vs. Skript-Hunter (hoeher = besser): %.3f\n", prey_bench);
    a->scripted[0] = true;
    printf("Referenz Skript vs. Skript: Hunter %.3f | Preys %.3f\n", 1.0 - benchmark(a, 1, 5), benchmark(a, 1, 5));
    a->scripted[0] = false;
    if(persist) persistence_end_session(a, cfg.epochs);
    printf("Laufzeit: %.0f s\n", omp_get_wtime() - t_start);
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
    printf("Crossover-Kinder (Sippen): %d | Hunter-Sippen: %d\n", crossovers, sim_hunter_sippen(&a->cfg));
    printf("Hunter letzte Epoche: %d geboren, %d verhungert (Plaetze %d)\n", a->last_epoch_born_hunters, a->last_epoch_starved_hunters, a->hunter_slots);
    printf("Geborene Preys letzte Epoche: %d | Critic: Expl. Var. %.3f, Lambda %.3f\n",
           a->last_epoch_born_prey, a->mean_critic_ev, a->mean_gae_lambda);
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        const tribe_hparams* hp = &a->tribe_hp[s];
        printf("Sippe %d: Netz %dx%d GRU %d | LR %.2e  Beta1 %.3f  Gamma %.4f  STD %.3f  N-Step %d  BPTT %d  Batch %d\n",
               s, a->brains[s].L.hidden, a->brains[s].L.layers, a->brains[s].L.memory,
               hp->actor_lr, hp->adam_beta1, hp->rl_gamma, hp->action_std, hp->rl_n_step, hp->bptt_steps, hp->adam_batch);
    }
    arena_destroy(a);
    return 0;
}
