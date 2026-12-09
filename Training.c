#include <stdlib.h>
#include <stdbool.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#include <omp.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"
#include "Training.h"

// ===== Population Based Training: Hyperparameter je Sippe =====

// HP_LOG: multiplikativ mutieren (Wert x Faktor). HP_LOG_ONE_MINUS: Werte nahe 1 (gamma, Adam-Betas) werden
// ueber 1 - Wert mutiert, sonst wuerde x1.25 sofort ueber 1 springen.
typedef enum { HP_LOG, HP_LOG_ONE_MINUS } hp_scale;

typedef struct hp_desc{
    size_t cfg_offset;
    size_t hp_offset;
    bool is_int;
    hp_scale scale;
    double min, max;
} hp_desc;

#define HP_D(field, scale_, lo, hi) {offsetof(sim_config, field), offsetof(tribe_hparams, field), false, scale_, lo, hi}
#define HP_I(field, lo, hi)         {offsetof(sim_config, field), offsetof(tribe_hparams, field), true, HP_LOG, lo, hi}

static const hp_desc hp_table[] = {
    HP_D(actor_lr,          HP_LOG,           1e-6,  0.1),
    HP_D(adam_beta1,        HP_LOG_ONE_MINUS, 0.0,   0.999),
    HP_D(adam_beta2,        HP_LOG_ONE_MINUS, 0.9,   0.99999),
    HP_D(rl_gamma,          HP_LOG_ONE_MINUS, 0.5,   0.9999),
    HP_D(action_std,        HP_LOG,           0.01,  1.0),
    HP_D(grad_clip,         HP_LOG,           0.1,   100.0),
    HP_D(advantage_ema,     HP_LOG,           1e-5,  0.1),
    HP_D(action_z_clip,     HP_LOG,           0.5,   10.0),
    HP_D(mutation_strength, HP_LOG,           1e-5,  0.1),
    HP_I(adam_batch,        8,                512),
    HP_I(rl_n_step,         1,                PBT_N_STEP_MAX),
    HP_I(bptt_steps,        1,                PBT_BPTT_MAX),
};
#define HP_COUNT ((int)(sizeof(hp_table) / sizeof(hp_table[0])))

static double hp_from_cfg(const sim_config* cfg, const hp_desc* d){
    const char* base = (const char*)cfg + d->cfg_offset;
    return d->is_int ? (double)*(const int*)base : *(const double*)base;
}

static double hp_get(const tribe_hparams* hp, const hp_desc* d){
    const char* base = (const char*)hp + d->hp_offset;
    return d->is_int ? (double)*(const int*)base : *(const double*)base;
}

static void hp_set(tribe_hparams* hp, const hp_desc* d, double value){
    value = clamp(value, d->min, d->max);
    char* base = (char*)hp + d->hp_offset;
    if(d->is_int) *(int*)base = (int)lround(value);
    else *(double*)base = value;
}

// Wert x Faktor im passenden Raum. Ganzzahlen bewegen sich mindestens um 1, sonst blieben kleine Werte
// (z. B. N-Step 2 x 1.25 = 2.5 -> 2) fuer immer stehen.
static double hp_scaled(const hp_desc* d, double value, double factor){
    if(d->is_int){
        double scaled = round(value * factor);
        if(scaled == value) scaled = value + (factor > 1.0 ? 1.0 : -1.0);
        return scaled;
    }
    if(d->scale == HP_LOG_ONE_MINUS) return 1.0 - (1.0 - value) * factor;
    return value * factor;
}

// Startwerte einer Sippe: log-gleichverteilt in [Wert / spread, Wert * spread], damit die Population
// von Anfang an verschiedene Einstellungen ausprobiert.
static void hp_init_tribe(tribe_hparams* hp, const sim_config* cfg){
    double log_spread = log(cfg->pbt_init_spread);
    for(int k = 0; k < HP_COUNT; k++){
        const hp_desc* d = &hp_table[k];
        double factor = exp(rand_range(-1.0, 1.0) * log_spread);
        double value = hp_from_cfg(cfg, d);
        hp_set(hp, d, d->is_int ? round(value * factor) : hp_scaled(d, value, factor));
    }
}

// PBT-Explore: jeder Hyperparameter wird mit pbt_perturb multipliziert oder dadurch geteilt.
static void hp_perturb(tribe_hparams* hp, double perturb){
    for(int k = 0; k < HP_COUNT; k++){
        const hp_desc* d = &hp_table[k];
        double factor = rand01() < 0.5 ? perturb : 1.0 / perturb;
        hp_set(hp, d, hp_scaled(d, hp_get(hp, d), factor));
    }
}

// Wurde ein (PBT-Start)-Wert im GUI geaendert, uebernehmen ihn alle Sippen; sonst bleibt die Evolution unberuehrt.
static void hp_apply_center_edits(arena* a){
    for(int k = 0; k < HP_COUNT; k++){
        const hp_desc* d = &hp_table[k];
        double value = hp_from_cfg(&a->cfg, d);
        if(value == hp_from_cfg(&a->hp_center, d)) continue;
        for(int s = 0; s < 2 * SIPPEN_MAX; s++) hp_set(&a->tribe_hp[s], d, value);
    }
    a->hp_center = a->cfg;
}

static void update_hp_metrics(arena* a){
    int hunter_tribes = sim_sippen_count(&a->cfg, a->cfg.hunter_count);
    int prey_tribes = sim_sippen_count(&a->cfg, a->count_agents_base - a->cfg.hunter_count);
    double std_sum = 0.0, lr_sum = 0.0, n_sum = 0.0;
    int count = 0;
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        bool used = s < SIPPEN_MAX ? s < hunter_tribes : s - SIPPEN_MAX < prey_tribes;
        if(!used) continue;
        std_sum += a->tribe_hp[s].action_std;
        lr_sum += a->tribe_hp[s].actor_lr;
        n_sum += a->tribe_hp[s].rl_n_step;
        count++;
    }
    a->current_action_std = std_sum / count;
    a->mean_actor_lr = lr_sum / count;
    a->mean_n_step = n_sum / count;
}

// ===== Verlauf und Training =====

void arena_free_history(arena* a){
    free(a->hist_input);
    free(a->hist_h);
    free(a->hist_mean);
    free(a->hist_action);
    free(a->hist_reward);
    free(a->hist_terminal);
    a->hist_input = a->hist_h = a->hist_mean = a->hist_action = a->hist_reward = NULL;
    a->hist_terminal = NULL;
    a->hist_capacity = 0;
}

// Ring je Agent: Platz fuer ein volles BPTT-Fenster plus die N-1 Steps, deren Returns noch nicht komplett sind.
static bool alloc_history(arena* a){
    arena_free_history(a);
    int capacity = 0;
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        int need = a->tribe_hp[s].rl_n_step + a->tribe_hp[s].bptt_steps + 1;
        if(need > capacity) capacity = need;
    }
    size_t rows = (size_t)a->max_live_agents * (size_t)capacity;
    a->hist_capacity = capacity;
    a->hist_input = malloc(sizeof(double) * rows * (size_t)a->layout.input);
    a->hist_h = malloc(sizeof(double) * rows * (size_t)a->layout.memory);
    a->hist_mean = malloc(sizeof(double) * rows * NN_OUTPUT);
    a->hist_action = malloc(sizeof(double) * rows * NN_OUTPUT);
    a->hist_reward = malloc(sizeof(double) * rows);
    a->hist_terminal = malloc(rows);
    if(a->hist_input == NULL || a->hist_h == NULL || a->hist_mean == NULL || a->hist_action == NULL
       || a->hist_reward == NULL || a->hist_terminal == NULL){
        arena_free_history(a);
        return false;
    }
    return true;
}

static inline size_t hist_row(const arena* a, int agent, int t){
    return (size_t)agent * (size_t)a->hist_capacity + (size_t)(t % a->hist_capacity);
}

// Thread-lokaler Puffer fuer ein BPTT-Fenster (Inputs am Stueck + Output-Gradienten).
static _Thread_local double* chunk_buf = NULL;
static _Thread_local size_t chunk_size = 0;

static double* chunk_scratch(size_t count){
    if(chunk_size < count){
        free(chunk_buf);
        chunk_buf = malloc(count * sizeof(double));
        chunk_size = count;
    }
    return chunk_buf;
}

// Trainiert die count aeltesten gespeicherten Steps des Agenten in einem BPTT-Durchlauf.
// Lernsignal je Step: N-Step-Return G (ohne Bootstrap, es gibt keinen Critic) minus Baseline, normiert.
// Das Netz wird ab dem gespeicherten GRU-Zustand vor dem ersten Step neu durchgerechnet.
static void train_chunk(arena* a, int i, int count){
    int slot = sim_brain_slot(a, i);
    const tribe_hparams* hp = &a->tribe_hp[slot];
    if(a->actor_grad[i].g == NULL) grad_alloc(&a->layout, &a->actor_grad[i]);
    int I = a->layout.input;
    int t0 = a->hist_first[i];
    double* inputs = chunk_scratch((size_t)count * (size_t)(I + NN_OUTPUT));
    double* d_output = inputs + (size_t)count * (size_t)I;
    agent_advantage_scale* scale = &a->advantage_scale[i];

    for(int k = 0; k < count; k++){
        int t = t0 + k;
        double ret = 0.0, discount = 1.0;
        for(int j = 0; j < hp->rl_n_step && t + j < a->hist_next[i]; j++){
            size_t row = hist_row(a, i, t + j);
            ret += discount * a->hist_reward[row];
            if(a->hist_terminal[row]) break;
            discount *= hp->rl_gamma;
        }
        // Anfangs ein normales Mittel, danach gleitend: sonst haengt der Massstab tausende Steps am Startwert.
        double rate = 1.0 / (double)(++scale->count);
        if(rate < hp->advantage_ema) rate = hp->advantage_ema;
        double advantage = ret - scale->baseline;
        scale->baseline += rate * advantage;
        scale->mean_square += rate * (advantage * advantage - scale->mean_square);
        double adv = clamp(advantage / sqrt(scale->mean_square + 1e-8), -a->cfg.advantage_clip, a->cfg.advantage_clip);

        size_t row = hist_row(a, i, t);
        memcpy(inputs + (size_t)k * (size_t)I, a->hist_input + row * (size_t)I, sizeof(double) * (size_t)I);
        const double* mean = a->hist_mean + row * NN_OUTPUT;
        const double* action = a->hist_action + row * NN_OUTPUT;
        double* d = d_output + (size_t)k * NN_OUTPUT;
        // Policy-Gradient eines Gauss-Aktors, mit std^2 skaliert: -A * z, z = normierte Exploration.
        double std = a->agent_action_std[i];
        for(int o = 0; o < NN_OUTPUT; o++){
            double z = std > 0.0 ? clamp((action[o] - mean[o]) / std, -hp->action_z_clip, hp->action_z_clip) : 0.0;
            d[o] = -adv * z;
        }
        // (mean[0], mean[1]) ist die Wunschgeschwindigkeit, alles ueber Laenge 1 wird abgeschnitten. Jenseits davon
        // driftet die Laenge frei in die tanh-Saettigung, deshalb wird sie dort zurueck zu 1 gezogen.
        double radius = sqrt(mean[0] * mean[0] + mean[1] * mean[1]);
        if(radius > 1.0){
            d[0] += a->cfg.direction_reg * (radius - 1.0) * mean[0] / radius;
            d[1] += a->cfg.direction_reg * (radius - 1.0) * mean[1] / radius;
        }
        a->train_stats[i].actor_loss += fabs(adv);
        a->train_stats[i].updates++;
    }
    const double* h0 = a->hist_h + hist_row(a, i, t0) * (size_t)a->layout.memory;
    nn_bptt(&a->layout, &a->brains[slot], &a->actor_grad[i], count, inputs, h0, d_output, hp->grad_clip);
    a->hist_first[i] += count;
}

static void train_remaining(arena* a, int i){
    int window = a->tribe_hp[sim_brain_slot(a, i)].bptt_steps;
    while(a->hist_first[i] < a->hist_next[i]){
        int rest = a->hist_next[i] - a->hist_first[i];
        train_chunk(a, i, rest < window ? rest : window);
    }
}

// Traegt die Gradienten aller Agenten in die Netze ihrer Sippen ein und macht dort einen Adam-Schritt, sobald
// die Batch-Groesse der Sippe erreicht ist (flush_all: immer, damit am Epochenende nichts liegen bleibt).
// Laeuft ausserhalb der OpenMP-Schleifen: nur hier aendern sich die Gewichte.
static void apply_gradients(arena* a, bool flush_all){
    for(int i = 0; i < a->count_agents; i++){
        if(a->actor_grad[i].g != NULL) adam_collect(&a->layout, &a->actor_adam[sim_brain_slot(a, i)], &a->actor_grad[i]);
    }
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        const tribe_hparams* hp = &a->tribe_hp[s];
        if(flush_all || a->actor_adam[s].batch_count >= hp->adam_batch){
            adam_flush(&a->layout, &a->brains[s], &a->actor_adam[s], hp->actor_lr, hp->adam_beta1, hp->adam_beta2, a->cfg.adam_eps);
        }
    }
}

// In einer HOF-Epoche spielt eine Gruppe komplett mit eingefrorenen Champions aus ihrer Hall of Fame.
// Die andere Gruppe lernt so auch gegen alte Strategien und verlernt sie nicht wieder.
static void select_epoch_opponents(arena* a){
    a->last_epoch_kind = EPOCH_NORMAL;
    if(rand01() < a->cfg.hof_epoch_probability){
        bool hunters_possible = a->hunter_hof.count > 0;
        bool preys_possible = a->prey_hof.count > 0;
        if(hunters_possible && preys_possible) a->last_epoch_kind = (rand() % 2 == 0) ? EPOCH_HOF_HUNTERS : EPOCH_HOF_PREYS;
        else if(hunters_possible) a->last_epoch_kind = EPOCH_HOF_HUNTERS;
        else if(preys_possible) a->last_epoch_kind = EPOCH_HOF_PREYS;
    }
    for(int i = 0; i < a->count_agents; i++){
        hall_of_fame* hof = NULL;
        if(a->last_epoch_kind == EPOCH_HOF_HUNTERS && sim_is_hunter(a, i)) hof = &a->hunter_hof;
        if(a->last_epoch_kind == EPOCH_HOF_PREYS && sim_is_prey(a, i)) hof = &a->prey_hof;
        a->agent_frozen[i] = hof != NULL;
        if(hof != NULL){
            int champion = rand() % hof->count;
            a->agents[i].brain = &hof->brains[champion];
            a->agent_action_std[i] = hof->action_std[champion];
        } else {
            a->agents[i].brain = &a->brains[sim_brain_slot(a, i)];
            a->agent_action_std[i] = a->tribe_hp[sim_brain_slot(a, i)].action_std;
        }
    }
}

static bool begin_training_epoch(arena* a, int epoch){
    hp_apply_center_edits(a);
    update_hp_metrics(a);
    int start_steps = a->cfg.start_steps_per_epoch < a->cfg.max_steps_per_epoch ? a->cfg.start_steps_per_epoch : a->cfg.max_steps_per_epoch;
    if(a->cfg.step_ramp_epochs > 1 && epoch <= a->cfg.step_ramp_epochs){
        a->current_step_limit = start_steps + (int)((double)(a->cfg.max_steps_per_epoch - start_steps) * (double)(epoch - 1) / (double)(a->cfg.step_ramp_epochs - 1));
    } else {
        a->current_step_limit = a->cfg.max_steps_per_epoch;
    }

    a->last_epoch_actor_loss = 0.0;
    a->last_epoch_rl_updates = 0;
    a->last_epoch_culled = false;
    a->last_epoch_prey_culled = false;
    a->last_epoch_grew = false;
    a->evolution_event_count = 0;

    if(!alloc_history(a)) return false;
    memset(a->hist_first, 0, sizeof(a->hist_first));
    memset(a->hist_next, 0, sizeof(a->hist_next));
    memset(a->train_stats, 0, sizeof(a->train_stats));
    select_epoch_opponents(a);
    return true;
}

static void record_training_step(arena* a){
    int I = a->layout.input, M = a->layout.memory;
    #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(a->count_agents >= OMP_MIN_AGENTS)
    for(int i = 0; i < a->count_agents; i++){
        if(!a->step_active[i] || a->agent_frozen[i]) continue;
        bool terminal = (sim_is_prey(a, i) && a->agents[i].tot) || a->alive_prey <= 0;
        size_t row = hist_row(a, i, a->hist_next[i]);
        memcpy(a->hist_input + row * (size_t)I, a->step_input + (size_t)i * (size_t)I, sizeof(double) * (size_t)I);
        memcpy(a->hist_h + row * (size_t)M, a->step_h_prev + (size_t)i * (size_t)M, sizeof(double) * (size_t)M);
        memcpy(a->hist_mean + row * NN_OUTPUT, a->step_mean[i], sizeof(double) * NN_OUTPUT);
        memcpy(a->hist_action + row * NN_OUTPUT, a->step_action[i], sizeof(double) * NN_OUTPUT);
        a->hist_reward[row] = a->step_reward[i] + a->step_shaping[i];
        a->hist_terminal[row] = terminal;
        a->hist_next[i]++;

        if(terminal){
            train_remaining(a, i);
        } else {
            // Step t ist trainierbar, sobald seine N Rewards da sind; trainiert wird in vollen BPTT-Fenstern.
            const tribe_hparams* hp = &a->tribe_hp[sim_brain_slot(a, i)];
            while(a->hist_next[i] - hp->rl_n_step - a->hist_first[i] + 1 >= hp->bptt_steps) train_chunk(a, i, hp->bptt_steps);
        }
    }
    apply_gradients(a, false);
}

// Fitness einer Epoche = z-Score des Epochen-Scores innerhalb der eigenen Gruppe.
// Damit sind Epochen mit unterschiedlicher Laenge, Preyzahl und Gegnerstaerke vergleichbar.
static double score_group(arena* a, int first, int count, bool learned, bool with_offspring){
    double raw_sum = 0.0;
    double value[MAX_COUNT_AGENTS];
    double sum = 0.0;
    for(int i = first; i < first + count; i++){
        raw_sum += a->agents[i].score;
        value[i] = a->agents[i].score + (with_offspring ? a->cfg.prey_offspring_bonus * (double)a->lineage_offspring[i] : 0.0);
        sum += value[i];
    }
    double mean = sum / (double)count;
    double variance = 0.0;
    for(int i = first; i < first + count; i++) variance += (value[i] - mean) * (value[i] - mean);
    double deviation = sqrt(variance / (double)count);
    for(int i = first; i < first + count; i++){
        a->agent_fitness[i] = (learned && deviation > 1e-9) ? (value[i] - mean) / deviation : 0.0;
        if(learned) a->fitness_sum[i] += a->agent_fitness[i];
    }
    return raw_sum / (double)count;
}

static void add_evolution_event(arena* a, char group, char type, int target, int source, double target_fitness, double source_fitness){
    evolution_event* event = &a->evolution_events[a->evolution_event_count++];
    event->group = group;
    event->type = type;
    event->target = target;
    event->source = source;
    event->target_fitness = target_fitness;
    event->source_fitness = source_fitness;
}

// Ende einer Generation (PBT exploit + explore): die Fitness einer Sippe ist das Mittel ihrer Agenten. Die beste
// Sippe kommt in die Hall of Fame. Die schlechtesten (merz_faktor, mindestens eine, sobald es zwei Sippen gibt)
// werden durch Kopien guter Sippen ersetzt: Gewichte, Adam-Zustand und Hyperparameter. Danach werden die kopierten
// Hyperparameter mutiert, jede zweite Kopie bekommt zusaetzlich Rauschen auf die Gewichte.
// slot_base: 0 fuer Hunter-Sippen, SIPPEN_MAX fuer Prey-Sippen (kompakte Slots).
static bool evolve_group(arena* a, char group, int agent_first, int count, int slot_base, hall_of_fame* hof, int* generation_epochs, int* generation, int epoch){
    (*generation_epochs)++;
    if(*generation_epochs < a->cfg.stichproben_groesse) return false;

    int sippen = sim_sippen_count(&a->cfg, count);
    double sippen_fitness[SIPPEN_MAX] = {0.0};
    int members[SIPPEN_MAX] = {0};
    for(int i = agent_first; i < agent_first + count; i++){
        sippen_fitness[sim_brain_slot(a, i) - slot_base] += a->fitness_sum[i];
        members[sim_brain_slot(a, i) - slot_base]++;
    }
    // Sippen absteigend nach Fitness sortieren (Insertion-Sort, SIPPEN_MAX ist klein).
    int order[SIPPEN_MAX];
    double fit[SIPPEN_MAX];
    for(int s = 0; s < sippen; s++){
        order[s] = s;
        fit[s] = members[s] > 0 ? sippen_fitness[s] / (double)members[s] : 0.0;
    }
    for(int s = 1; s < sippen; s++){
        int o = order[s];
        double f = fit[s];
        int k = s - 1;
        while(k >= 0 && fit[k] < f){
            fit[k + 1] = fit[k];
            order[k + 1] = order[k];
            k--;
        }
        fit[k + 1] = f;
        order[k + 1] = o;
    }
    double samples = (double)*generation_epochs;

    int slot = hof->count < HOF_SIZE ? hof->count++ : rand() % HOF_SIZE;
    copy_brain(&a->layout, &hof->brains[slot], &a->brains[slot_base + order[0]]);
    hof->fitness[slot] = fit[0] / samples;
    hof->action_std[slot] = a->tribe_hp[slot_base + order[0]].action_std;
    hof->epoch[slot] = epoch;
    add_evolution_event(a, group, 'H', slot, slot_base + order[0], 0.0, hof->fitness[slot]);

    int replace_count = (int)((double)sippen * a->cfg.merz_faktor);
    if(replace_count < 1 && sippen >= 2 && a->cfg.merz_faktor > 0.0) replace_count = 1;
    if(replace_count > sippen - 1) replace_count = sippen - 1;
    for(int k = 0; k < replace_count; k++){
        int r = rand() % (sippen - replace_count);   // Quelle: eine der nicht ersetzten (besseren) Sippen
        int target = slot_base + order[sippen - 1 - k];
        int source = slot_base + order[r];
        bool mutate = (k % 2) == 1;
        copy_brain(&a->layout, &a->brains[target], &a->brains[source]);
        adam_copy(&a->layout, &a->actor_adam[target], &a->actor_adam[source]);
        a->tribe_hp[target] = a->tribe_hp[source];
        hp_perturb(&a->tribe_hp[target], a->cfg.pbt_perturb);
        if(mutate) mutate_brain(&a->layout, &a->brains[target], a->tribe_hp[target].mutation_strength);
        add_evolution_event(a, group, mutate ? 'M' : 'C', target, source, fit[sippen - 1 - k] / samples, fit[r] / samples);
    }

    for(int i = agent_first; i < agent_first + count; i++) a->fitness_sum[i] = 0.0;
    *generation_epochs = 0;
    (*generation)++;
    return replace_count > 0;
}

void arena_set_net_size(arena* a, int hidden, int memory, bool net2net){
    nn_layout to = a->layout;
    to.hidden = hidden;
    to.memory = memory;
    nn_update_layout(&to);
    if(hidden < a->layout.hidden || memory < a->layout.memory) net2net = false;   // Net2Net kann nur wachsen
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        if(net2net){
            nn_grow(&a->layout, &to, &a->brains[s], &a->actor_adam[s]);
        } else {
            nn_alloc(&to, &a->brains[s]);
            randomize_brain(&to, &a->brains[s], a->cfg.output_init_scale);
            adam_free(&a->actor_adam[s]);
            adam_alloc(&to, &a->actor_adam[s]);
        }
    }
    for(int s = 0; s < HOF_SIZE; s++){
        if(net2net && s < a->hunter_hof.count) nn_grow(&a->layout, &to, &a->hunter_hof.brains[s], NULL);
        else nn_alloc(&to, &a->hunter_hof.brains[s]);
        if(net2net && s < a->prey_hof.count) nn_grow(&a->layout, &to, &a->prey_hof.brains[s], NULL);
        else nn_alloc(&to, &a->prey_hof.brains[s]);
    }
    if(!net2net){
        a->hunter_hof.count = 0;
        a->prey_hof.count = 0;
    }
    // Private Klon-Gehirne werden bei der naechsten Teilung neu aus dem Eltern-Netz kopiert,
    // Gradienten-Puffer bei Bedarf neu angelegt.
    for(int i = 0; i < MAX_COUNT_AGENTS; i++){
        nn_free(&a->agent_own_brains[i]);
        grad_free(&a->actor_grad[i]);
    }
    arena_free_history(a);
    a->layout = to;
    arena_alloc_memory_state(a);
}

// Net2Net-Wachstum alle grow_every_epochs Epochen, bis grow_max_hidden / grow_max_memory erreicht sind.
static bool grow_if_due(arena* a, int epoch){
    if(a->cfg.grow_every_epochs <= 0 || epoch % a->cfg.grow_every_epochs != 0) return false;
    int hidden = a->layout.hidden, memory = a->layout.memory;
    if(hidden < a->cfg.grow_max_hidden){
        hidden += a->cfg.grow_hidden_step;
        if(hidden > a->cfg.grow_max_hidden) hidden = a->cfg.grow_max_hidden;
    }
    if(memory < a->cfg.grow_max_memory){
        memory += a->cfg.grow_memory_step;
        if(memory > a->cfg.grow_max_memory) memory = a->cfg.grow_max_memory;
    }
    if(hidden == a->layout.hidden && memory == a->layout.memory) return false;
    arena_set_net_size(a, hidden, memory, true);
    return true;
}

static void end_training_epoch(arena* a, int epoch){
    #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(a->count_agents >= OMP_MIN_AGENTS)
    for(int i = 0; i < a->count_agents; i++){
        if(!a->agent_frozen[i]) train_remaining(a, i);
    }
    arena_free_history(a);
    apply_gradients(a, true);
    for(int i = 0; i < a->count_agents; i++){
        a->last_epoch_actor_loss += a->train_stats[i].actor_loss;
        a->last_epoch_rl_updates += (int)a->train_stats[i].updates;
        a->agents[i].brain = &a->brains[sim_brain_slot(a, i)];
    }
    if(a->last_epoch_rl_updates > 0) a->last_epoch_actor_loss /= (double)a->last_epoch_rl_updates;

    int prey_count = a->count_agents_base - a->cfg.hunter_count;
    bool hunters_learned = a->last_epoch_steps > 0 && a->last_epoch_kind != EPOCH_HOF_HUNTERS;
    bool preys_learned = a->last_epoch_steps > 0 && a->last_epoch_kind != EPOCH_HOF_PREYS;
    a->last_epoch_catch_fraction = (double)a->caught_prey / (double)(a->initial_prey_count + a->born_prey);
    a->last_epoch_hunter_avg = score_group(a, 0, a->cfg.hunter_count, hunters_learned, false);
    a->last_epoch_prey_avg = score_group(a, a->cfg.hunter_count, prey_count, preys_learned, true);

    if(hunters_learned){
        a->best_hunter_score = a->agents[0].score;
        for(int h = 1; h < a->cfg.hunter_count; h++){
            if(a->agents[h].score > a->best_hunter_score) a->best_hunter_score = a->agents[h].score;
        }
        if(a->best_hunter_score > a->record_hunter_score) a->record_hunter_score = a->best_hunter_score;
        a->last_epoch_culled = evolve_group(a, 'H', 0, a->cfg.hunter_count, 0, &a->hunter_hof, &a->hunter_generation_epochs, &a->hunter_generation, epoch);
    }
    if(preys_learned){
        a->last_epoch_prey_culled = evolve_group(a, 'P', a->cfg.hunter_count, prey_count, SIPPEN_MAX, &a->prey_hof, &a->prey_generation_epochs, &a->prey_generation, epoch);
    }
    a->last_epoch_born_prey = a->born_prey;
    a->count_agents = a->count_agents_base;
    a->last_epoch_grew = grow_if_due(a, epoch);
    update_hp_metrics(a);
}

void arena_init_training(arena* a){
    for(int i = 0; i < MAX_COUNT_AGENTS; i++){
        a->advantage_scale[i].baseline = 0.0;
        a->advantage_scale[i].mean_square = 1.0;
        a->advantage_scale[i].count = 0;
        a->fitness_sum[i] = 0.0;
        a->agent_fitness[i] = 0.0;
        a->agent_frozen[i] = false;
    }
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        adam_alloc(&a->layout, &a->actor_adam[s]);
        hp_init_tribe(&a->tribe_hp[s], &a->cfg);
    }
    a->hp_center = a->cfg;
    for(int i = 0; i < MAX_COUNT_AGENTS; i++) a->agent_action_std[i] = a->tribe_hp[sim_brain_slot(a, i)].action_std;
    a->hunter_hof.count = 0;
    a->prey_hof.count = 0;
    update_hp_metrics(a);
}

bool arena_epoch_begin(arena* a, int epoch){
    a->epoch_step = 0;
    reset_simulation(a);
    return begin_training_epoch(a, epoch);
}

int arena_epoch_step(arena* a){
    simulation_step(a);
    record_training_step(a);
    return a->epoch_step++;
}

bool arena_epoch_running(const arena* a){
    return a->alive_prey > 0 && a->epoch_step < a->current_step_limit;
}

void arena_epoch_end(arena* a, int epoch){
    a->last_epoch_steps = a->epoch_step;
    end_training_epoch(a, epoch);
}
