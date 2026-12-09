#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <omp.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"
#include "Training.h"

#define TRANSITION_ACTIVE 1
#define TRANSITION_TERMINAL 2

static void train_n_step_transition(arena* a, int agent_index, int start, int count){
    size_t base = (size_t)agent_index * (size_t)a->cfg.rl_n_step;
    int slot = sim_brain_slot(a, agent_index);
    if(a->actor_grad[agent_index].g == NULL){
        grad_alloc(&a->layout, &a->actor_grad[agent_index]);
        grad_alloc(&a->layout, &a->critic_grad[agent_index]);
    }
    rl_transition* buffer = &a->n_step_buffer[base];
    const double* rewards = &a->n_step_rewards[base];
    unsigned char* flags = &a->n_step_flags[base];
    double target_value = 0.0;
    double discount = 1.0;
    int last_index = start;
    for(int k = 0; k < count; k++){
        int idx = (start + k) % a->cfg.rl_n_step;
        if(!(flags[idx] & TRANSITION_ACTIVE)) break;
        target_value += discount * rewards[idx];
        last_index = idx;
        if(flags[idx] & TRANSITION_TERMINAL) break;
        discount *= a->cfg.rl_gamma;
    }
    rl_transition* first = &buffer[start];
    rl_transition* last = &buffer[last_index];
    if(!(flags[last_index] & TRANSITION_TERMINAL)) target_value += discount * critic_value(&a->layout, &a->critics[slot], last->next_input, a->cfg.value_clip);
    double current_value;
    a->train_stats[agent_index].critic_loss += train_critic(&a->layout, &a->critics[slot], &a->critic_grad[agent_index], first->input, target_value, &current_value, a->cfg.value_clip, a->cfg.grad_clip);
    double advantage = target_value - current_value;
    double* mean_square = &a->advantage_scale[agent_index].mean_square;
    // Anfangs ein normales Mittel, erst danach gleitend: sonst haengt der Massstab tausende Steps am Startwert,
    // und Adam macht viel zu grosse Schritte, sobald er sich endlich anpasst.
    double rate = 1.0 / (double)(++a->advantage_scale[agent_index].count);
    *mean_square += (rate > a->cfg.advantage_ema ? rate : a->cfg.advantage_ema) * (advantage * advantage - *mean_square);
    train_actor(&a->layout, &a->brains[slot], &a->actor_grad[agent_index], first->input, first->mean, first->action, advantage / sqrt(*mean_square + 1e-8), &a->cfg, a->current_action_std);
    a->train_stats[agent_index].actor_loss += fabs(advantage);
    flags[start] = 0;
    a->train_stats[agent_index].updates++;
}

// Traegt die Gradienten aller Agenten in die Netze ihrer Sippen ein und macht dort einen Adam-Schritt, sobald
// ADAM_BATCH Samples beisammen sind (flush_all: immer, damit am Epochenende nichts liegen bleibt).
// Laeuft ausserhalb der OpenMP-Schleifen: nur hier aendern sich die Gewichte.
static void apply_gradients(arena* a, bool flush_all){
    for(int i = 0; i < a->count_agents; i++){
        int slot = sim_brain_slot(a, i);
        adam_collect(&a->layout, &a->actor_adam[slot], &a->actor_grad[i]);
        adam_collect(&a->layout, &a->critic_adam[slot], &a->critic_grad[i]);
    }
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        if(flush_all || a->actor_adam[s].batch_count >= a->cfg.adam_batch){
            adam_flush(&a->layout, &a->brains[s], &a->actor_adam[s], a->cfg.actor_lr, a->cfg.adam_beta1, a->cfg.adam_beta2, a->cfg.adam_eps);
        }
        if(flush_all || a->critic_adam[s].batch_count >= a->cfg.adam_batch){
            adam_flush(&a->layout, &a->critics[s], &a->critic_adam[s], a->cfg.critic_lr, a->cfg.adam_beta1, a->cfg.adam_beta2, a->cfg.adam_eps);
        }
    }
}

static void free_n_step_buffers(arena* a){
    free(a->n_step_buffer);
    free(a->n_step_rewards);
    free(a->n_step_flags);
    free(a->n_step_data);
    a->n_step_buffer = NULL;
    a->n_step_rewards = NULL;
    a->n_step_flags = NULL;
    a->n_step_data = NULL;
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
        a->agents[i].brain = hof != NULL ? &hof->brains[rand() % hof->count] : &a->brains[sim_brain_slot(a, i)];
    }
}

static bool begin_training_epoch(arena* a, int epoch){
    if(a->cfg.action_std_cutoff_epoch > 1 && epoch <= a->cfg.action_std_cutoff_epoch){
        a->current_action_std = a->cfg.action_std - (a->cfg.action_std - a->cfg.action_std_min) * (double)(epoch - 1) / (double)(a->cfg.action_std_cutoff_epoch - 1);
    } else {
        a->current_action_std = a->cfg.action_std_min;
    }
    int start_steps = a->cfg.start_steps_per_epoch < a->cfg.max_steps_per_epoch ? a->cfg.start_steps_per_epoch : a->cfg.max_steps_per_epoch;
    if(a->cfg.action_std_cutoff_epoch > 1 && epoch <= a->cfg.action_std_cutoff_epoch){
        a->current_step_limit = start_steps + (int)((double)(a->cfg.max_steps_per_epoch - start_steps) * (double)(epoch - 1) / (double)(a->cfg.action_std_cutoff_epoch - 1));
    } else {
        a->current_step_limit = a->cfg.max_steps_per_epoch;
    }

    a->last_epoch_actor_loss = 0.0;
    a->last_epoch_critic_loss = 0.0;
    a->last_epoch_rl_updates = 0;
    a->last_epoch_culled = false;
    a->last_epoch_prey_culled = false;
    a->evolution_event_count = 0;

    size_t transition_count = (size_t)a->max_live_agents * (size_t)a->cfg.rl_n_step;
    size_t input = (size_t)a->layout.input;
    a->n_step_buffer = malloc(transition_count * sizeof(rl_transition));
    a->n_step_rewards = malloc(transition_count * sizeof(double));
    a->n_step_flags = calloc(transition_count, 1);
    a->n_step_data = malloc(transition_count * 2 * input * sizeof(double));
    if(a->n_step_buffer == NULL || a->n_step_rewards == NULL || a->n_step_flags == NULL || a->n_step_data == NULL){
        free_n_step_buffers(a);
        return false;
    }
    for(size_t t = 0; t < transition_count; t++){
        a->n_step_buffer[t].input = a->n_step_data + t * 2 * input;
        a->n_step_buffer[t].next_input = a->n_step_buffer[t].input + input;
    }
    memset(a->n_step_head, 0, sizeof(a->n_step_head));
    memset(a->n_step_count, 0, sizeof(a->n_step_count));
    memset(a->train_stats, 0, sizeof(a->train_stats));
    select_epoch_opponents(a);
    return true;
}

static void record_training_step(arena* a){
    #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(a->count_agents >= OMP_MIN_AGENTS)
    for(int i = 0; i < a->count_agents; i++){
        if(!a->step_active[i] || a->agent_frozen[i]) continue;
        double reward = a->step_reward[i] + a->step_shaping[i];
        bool terminal = (sim_is_prey(a, i) && a->agents[i].tot) || a->alive_prey <= 0;
        double* next_input = a->step_next_input + (size_t)i * (size_t)a->layout.input;
        fill_input_for_agent_from_state(a, a->agents, i, next_input);
        a->step_next_input_valid[i] = true;
        for(int m = 0; m < 4; m++) next_input[a->layout.input - 4 + m] = a->agents[i].memory_state[m];
        if(a->n_step_count[i] == a->cfg.rl_n_step){
            train_n_step_transition(a, i, a->n_step_head[i], a->cfg.rl_n_step);
            a->n_step_count[i]--;
        }
        size_t slot = (size_t)i * (size_t)a->cfg.rl_n_step + (size_t)a->n_step_head[i];
        rl_transition* transition = &a->n_step_buffer[slot];
        a->n_step_flags[slot] = terminal ? (TRANSITION_ACTIVE | TRANSITION_TERMINAL) : TRANSITION_ACTIVE;
        a->n_step_rewards[slot] = reward;
        memcpy(transition->input, a->step_input + (size_t)i * (size_t)a->layout.input, sizeof(double) * (size_t)a->layout.input);
        memcpy(transition->mean, a->step_mean[i], sizeof(double) * NN_OUTPUT);
        memcpy(transition->action, a->step_action[i], sizeof(double) * NN_OUTPUT);
        memcpy(transition->next_input, a->step_next_input + (size_t)i * (size_t)a->layout.input, sizeof(double) * (size_t)a->layout.input);
        a->n_step_head[i] = (a->n_step_head[i] + 1) % a->cfg.rl_n_step;
        a->n_step_count[i]++;
        if(terminal){
            while(a->n_step_count[i] > 0){
                int oldest = (a->n_step_head[i] - a->n_step_count[i] + a->cfg.rl_n_step) % a->cfg.rl_n_step;
                train_n_step_transition(a, i, oldest, a->n_step_count[i]);
                a->n_step_count[i]--;
            }
        } else {
            forward_brain(&a->layout, a->agents[i].brain, next_input, a->step_next_mean[i]);
            a->step_next_mean_valid[i] = true;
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

// Ende einer Generation: die Fitness einer Sippe ist das Mittel ihrer Agenten. Die beste Sippe kommt in die
// Hall of Fame, die schlechtesten werden durch Kopien (Actor + Critic) der besten ersetzt. Alle anderen lernen weiter.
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
    hof->epoch[slot] = epoch;
    add_evolution_event(a, group, 'H', slot, slot_base + order[0], 0.0, hof->fitness[slot]);

    int replace_count = (int)((double)sippen * a->cfg.merz_faktor);
    for(int k = 0; k < replace_count; k++){
        int r = rand() % replace_count;
        int target = slot_base + order[sippen - 1 - k];
        int source = slot_base + order[r];
        bool mutate = (k % 2) == 1;
        copy_brain(&a->layout, &a->brains[target], &a->brains[source]);
        copy_brain(&a->layout, &a->critics[target], &a->critics[source]);
        adam_copy(&a->layout, &a->actor_adam[target], &a->actor_adam[source]);
        adam_copy(&a->layout, &a->critic_adam[target], &a->critic_adam[source]);
        if(mutate) mutate_brain(&a->layout, &a->brains[target], a->cfg.mutation_strength);
        add_evolution_event(a, group, mutate ? 'M' : 'C', target, source, fit[sippen - 1 - k] / samples, fit[r] / samples);
    }

    for(int i = agent_first; i < agent_first + count; i++) a->fitness_sum[i] = 0.0;
    *generation_epochs = 0;
    (*generation)++;
    return replace_count > 0;
}

static void end_training_epoch(arena* a, int epoch){
    #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(a->count_agents >= OMP_MIN_AGENTS)
    for(int i = 0; i < a->count_agents; i++){
        while(a->n_step_count[i] > 0){
            int oldest = (a->n_step_head[i] - a->n_step_count[i] + a->cfg.rl_n_step) % a->cfg.rl_n_step;
            train_n_step_transition(a, i, oldest, a->n_step_count[i]);
            a->n_step_count[i]--;
        }
    }
    free_n_step_buffers(a);
    apply_gradients(a, true);
    for(int i = 0; i < a->count_agents; i++){
        a->last_epoch_actor_loss += a->train_stats[i].actor_loss;
        a->last_epoch_critic_loss += a->train_stats[i].critic_loss;
        a->last_epoch_rl_updates += (int)a->train_stats[i].updates;
        a->agents[i].brain = &a->brains[sim_brain_slot(a, i)];
    }
    if(a->last_epoch_rl_updates > 0){
        a->last_epoch_actor_loss /= (double)a->last_epoch_rl_updates;
        a->last_epoch_critic_loss /= (double)a->last_epoch_rl_updates;
    }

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
}

void arena_init_training(arena* a){
    for(int i = 0; i < MAX_COUNT_AGENTS; i++){
        a->advantage_scale[i].mean_square = 1.0;
        a->advantage_scale[i].count = 0;
        a->fitness_sum[i] = 0.0;
        a->agent_fitness[i] = 0.0;
        a->agent_frozen[i] = false;
    }
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        randomize_brain(&a->layout, &a->critics[s], a->cfg.output_init_scale);
        adam_alloc(&a->layout, &a->actor_adam[s]);
        adam_alloc(&a->layout, &a->critic_adam[s]);
    }
    a->hunter_hof.count = 0;
    a->prey_hof.count = 0;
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
