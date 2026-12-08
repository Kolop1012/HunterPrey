#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"
#include "Render.h"
#include "Training.h"

neural_net critics[MAX_COUNT_AGENTS];
static adam_state actor_adam[MAX_COUNT_AGENTS];
static adam_state critic_adam[MAX_COUNT_AGENTS];
static grad_buffer actor_grad[MAX_COUNT_AGENTS];
static grad_buffer critic_grad[MAX_COUNT_AGENTS];
hall_of_fame hunter_hof;
hall_of_fame prey_hof;
bool agent_frozen[MAX_COUNT_AGENTS];
double agent_fitness[MAX_COUNT_AGENTS];

epoch_kind last_epoch_kind = EPOCH_NORMAL;
int last_epoch_steps = 0;
int last_epoch_born_prey = 0;
int current_step_limit = MAX_STEPS_PER_EPOCH;
int last_epoch_rl_updates = 0;
double last_epoch_actor_loss = 0.0;
double last_epoch_critic_loss = 0.0;
double last_epoch_catch_fraction = 0.0;
double last_epoch_hunter_avg = 0.0;
double last_epoch_prey_avg = 0.0;
double best_hunter_score = 0.0;
double record_hunter_score = 0.0;
bool last_epoch_culled = false;
bool last_epoch_prey_culled = false;
int hunter_generation = 0;
int prey_generation = 0;
evolution_event evolution_events[2 * MAX_COUNT_AGENTS];
int evolution_event_count = 0;

static double fitness_sum[MAX_COUNT_AGENTS];
static int hunter_generation_epochs = 0;
static int prey_generation_epochs = 0;

#define TRANSITION_ACTIVE 1
#define TRANSITION_TERMINAL 2

static rl_transition* n_step_buffer = NULL;
static double* n_step_rewards = NULL;
static unsigned char* n_step_flags = NULL;
static int n_step_head[MAX_COUNT_AGENTS];
static int n_step_count[MAX_COUNT_AGENTS];

typedef struct agent_train_stats{
    double actor_loss;
    double critic_loss;
    long long updates;
    char padding[40];
} agent_train_stats;

static agent_train_stats train_stats[MAX_COUNT_AGENTS];

// Gleitendes Mittel von Advantage^2 je Agent. Der Actor lernt mit dem normierten Advantage,
// seine Schrittweite haengt damit nicht von der Groesse der Rewards ab.
typedef struct agent_advantage_scale{
    double mean_square;
    long long count;
    char padding[48];
} agent_advantage_scale;

static agent_advantage_scale advantage_scale[MAX_COUNT_AGENTS];

static void train_n_step_transition(int agent_index, int start, int count){
    size_t base = (size_t)agent_index * (size_t)RL_N_STEP;
    int slot = brain_slot(agent_index);
    if(actor_grad[agent_index].g == NULL){
        grad_alloc(&actor_grad[agent_index]);
        grad_alloc(&critic_grad[agent_index]);
    }
    rl_transition* buffer = &n_step_buffer[base];
    const double* rewards = &n_step_rewards[base];
    unsigned char* flags = &n_step_flags[base];
    double target_value = 0.0;
    double discount = 1.0;
    int last_index = start;
    for(int k = 0; k < count; k++){
        int idx = (start + k) % RL_N_STEP;
        if(!(flags[idx] & TRANSITION_ACTIVE)) break;
        target_value += discount * rewards[idx];
        last_index = idx;
        if(flags[idx] & TRANSITION_TERMINAL) break;
        discount *= RL_GAMMA;
    }
    rl_transition* first = &buffer[start];
    rl_transition* last = &buffer[last_index];
    if(!(flags[last_index] & TRANSITION_TERMINAL)) target_value += discount * critic_value(&critics[slot], last->next_input);
    double current_value;
    train_stats[agent_index].critic_loss += train_critic(&critics[slot], &critic_grad[agent_index], first->input, target_value, &current_value);
    double advantage = target_value - current_value;
    double* mean_square = &advantage_scale[agent_index].mean_square;
    // Anfangs ein normales Mittel, erst danach gleitend: sonst haengt der Massstab tausende Steps am Startwert,
    // und Adam macht viel zu grosse Schritte, sobald er sich endlich anpasst.
    double rate = 1.0 / (double)(++advantage_scale[agent_index].count);
    *mean_square += (rate > ADVANTAGE_EMA ? rate : ADVANTAGE_EMA) * (advantage * advantage - *mean_square);
    train_actor(&brains[slot], &actor_grad[agent_index], first->input, first->mean, first->action, advantage / sqrt(*mean_square + 1e-8));
    train_stats[agent_index].actor_loss += fabs(advantage);
    flags[start] = 0;
    train_stats[agent_index].updates++;
}

// Traegt die Gradienten aller Agenten in die Netze ihrer Sippen ein und macht dort einen Adam-Schritt, sobald
// ADAM_BATCH Samples beisammen sind (flush_all: immer, damit am Epochenende nichts liegen bleibt).
// Laeuft ausserhalb der OpenMP-Schleifen: nur hier aendern sich die Gewichte.
static void apply_gradients(bool flush_all){
    for(int i = 0; i < COUNT_AGENTS; i++){
        int slot = brain_slot(i);
        adam_collect(&actor_adam[slot], &actor_grad[i]);
        adam_collect(&critic_adam[slot], &critic_grad[i]);
    }
    for(int i = 0; i < COUNT_AGENTS; i++){
        if(brain_slot(i) != i) continue;
        if(flush_all || actor_adam[i].batch_count >= ADAM_BATCH) adam_flush(&brains[i], &actor_adam[i], ACTOR_LR);
        if(flush_all || critic_adam[i].batch_count >= ADAM_BATCH) adam_flush(&critics[i], &critic_adam[i], CRITIC_LR);
    }
}

static void free_n_step_buffers(void){
    free(n_step_buffer);
    free(n_step_rewards);
    free(n_step_flags);
    n_step_buffer = NULL;
    n_step_rewards = NULL;
    n_step_flags = NULL;
}

// In einer HOF-Epoche spielt eine Gruppe komplett mit eingefrorenen Champions aus ihrer Hall of Fame.
// Die andere Gruppe lernt so auch gegen alte Strategien und verlernt sie nicht wieder.
static void select_epoch_opponents(void){
    last_epoch_kind = EPOCH_NORMAL;
    if(!prey_only_mode && rand01() < HOF_EPOCH_PROBABILITY){
        bool hunters_possible = hunter_hof.count > 0;
        bool preys_possible = prey_hof.count > 0;
        if(hunters_possible && preys_possible) last_epoch_kind = (rand() % 2 == 0) ? EPOCH_HOF_HUNTERS : EPOCH_HOF_PREYS;
        else if(hunters_possible) last_epoch_kind = EPOCH_HOF_HUNTERS;
        else if(preys_possible) last_epoch_kind = EPOCH_HOF_PREYS;
    }
    for(int i = 0; i < COUNT_AGENTS; i++){
        hall_of_fame* hof = NULL;
        if(last_epoch_kind == EPOCH_HOF_HUNTERS && is_hunter(i)) hof = &hunter_hof;
        if(last_epoch_kind == EPOCH_HOF_PREYS && is_prey(i)) hof = &prey_hof;
        agent_frozen[i] = hof != NULL;
        agents[i].brain = hof != NULL ? &hof->brains[rand() % hof->count] : &brains[brain_slot(i)];
    }
}

static bool begin_training_epoch(int epoch){
    if(ACTION_STD_CUTOFF_EPOCH > 1 && epoch <= ACTION_STD_CUTOFF_EPOCH){
        current_action_std = ACTION_STD - (ACTION_STD - ACTION_STD_MIN) * (double)(epoch - 1) / (double)(ACTION_STD_CUTOFF_EPOCH - 1);
    } else {
        current_action_std = ACTION_STD_MIN;
    }
    int start_steps = START_STEPS_PER_EPOCH < MAX_STEPS_PER_EPOCH ? START_STEPS_PER_EPOCH : MAX_STEPS_PER_EPOCH;
    if(ACTION_STD_CUTOFF_EPOCH > 1 && epoch <= ACTION_STD_CUTOFF_EPOCH){
        current_step_limit = start_steps + (int)((double)(MAX_STEPS_PER_EPOCH - start_steps) * (double)(epoch - 1) / (double)(ACTION_STD_CUTOFF_EPOCH - 1));
    } else {
        current_step_limit = MAX_STEPS_PER_EPOCH;
    }

    last_epoch_actor_loss = 0.0;
    last_epoch_critic_loss = 0.0;
    last_epoch_rl_updates = 0;
    last_epoch_culled = false;
    last_epoch_prey_culled = false;
    evolution_event_count = 0;

    size_t transition_count = (size_t)MAX_COUNT_AGENTS * (size_t)RL_N_STEP;
    n_step_buffer = malloc(transition_count * sizeof(rl_transition));
    n_step_rewards = malloc(transition_count * sizeof(double));
    n_step_flags = calloc(transition_count, 1);
    if(n_step_buffer == NULL || n_step_rewards == NULL || n_step_flags == NULL){
        free_n_step_buffers();
        return false;
    }
    memset(n_step_head, 0, sizeof(n_step_head));
    memset(n_step_count, 0, sizeof(n_step_count));
    memset(train_stats, 0, sizeof(train_stats));
    select_epoch_opponents();
    return true;
}

static void record_training_step(void){
    #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(COUNT_AGENTS >= OMP_MIN_AGENTS)
    for(int i = 0; i < COUNT_AGENTS; i++){
        if(!step_active[i] || agent_frozen[i]) continue;
        double reward = step_reward[i] + step_shaping[i];
        bool terminal = (is_prey(i) && agents[i].tot) || alive_prey <= 0;
        double* next_input = step_next_input[i];
        fill_input_for_agent_from_state(agents, i, next_input);
        step_next_input_valid[i] = true;
        for(int m = 0; m < 4; m++) next_input[NN_INPUT - 4 + m] = agents[i].memory_state[m];
        if(n_step_count[i] == RL_N_STEP){
            train_n_step_transition(i, n_step_head[i], RL_N_STEP);
            n_step_count[i]--;
        }
        size_t slot = (size_t)i * (size_t)RL_N_STEP + (size_t)n_step_head[i];
        rl_transition* transition = &n_step_buffer[slot];
        n_step_flags[slot] = terminal ? (TRANSITION_ACTIVE | TRANSITION_TERMINAL) : TRANSITION_ACTIVE;
        n_step_rewards[slot] = reward;
        memcpy(transition->input, step_input[i], sizeof(double) * NN_INPUT);
        memcpy(transition->mean, step_mean[i], sizeof(double) * NN_OUTPUT);
        memcpy(transition->action, step_action[i], sizeof(double) * NN_OUTPUT);
        memcpy(transition->next_input, step_next_input[i], sizeof(double) * NN_INPUT);
        n_step_head[i] = (n_step_head[i] + 1) % RL_N_STEP;
        n_step_count[i]++;
        if(terminal){
            while(n_step_count[i] > 0){
                int oldest = (n_step_head[i] - n_step_count[i] + RL_N_STEP) % RL_N_STEP;
                train_n_step_transition(i, oldest, n_step_count[i]);
                n_step_count[i]--;
            }
        } else {
            forward_brain(agents[i].brain, step_next_input[i], step_next_mean[i]);
            step_next_mean_valid[i] = true;
        }
    }
    apply_gradients(false);
}

// Fitness einer Epoche = z-Score des Epochen-Scores innerhalb der eigenen Gruppe.
// Damit sind Epochen mit unterschiedlicher Laenge, Preyzahl und Gegnerstaerke vergleichbar.
static double score_group(int first, int count, bool learned, bool with_offspring){
    double raw_sum = 0.0;
    double value[MAX_COUNT_AGENTS];
    double sum = 0.0;
    for(int i = first; i < first + count; i++){
        raw_sum += agents[i].score;
        value[i] = agents[i].score + (with_offspring ? PREY_OFFSPRING_BONUS * (double)lineage_offspring[i] : 0.0);
        sum += value[i];
    }
    double mean = sum / (double)count;
    double variance = 0.0;
    for(int i = first; i < first + count; i++) variance += (value[i] - mean) * (value[i] - mean);
    double deviation = sqrt(variance / (double)count);
    for(int i = first; i < first + count; i++){
        agent_fitness[i] = (learned && deviation > 1e-9) ? (value[i] - mean) / deviation : 0.0;
        if(learned) fitness_sum[i] += agent_fitness[i];
    }
    return raw_sum / (double)count;
}

static void add_evolution_event(char group, char type, int target, int source, double target_fitness, double source_fitness){
    evolution_event* event = &evolution_events[evolution_event_count++];
    event->group = group;
    event->type = type;
    event->target = target;
    event->source = source;
    event->target_fitness = target_fitness;
    event->source_fitness = source_fitness;
}

static int compare_fitness_descending(const void* a, const void* b){
    double fa = fitness_sum[*(const int*)a];
    double fb = fitness_sum[*(const int*)b];
    return (fa < fb) - (fa > fb);
}

// Ende einer Generation: die Fitness einer Sippe ist das Mittel ihrer Agenten. Die beste Sippe kommt in die
// Hall of Fame, die schlechtesten werden durch Kopien (Actor + Critic) der besten ersetzt. Alle anderen lernen weiter.
static bool evolve_group(char group, int first, int count, hall_of_fame* hof, int* generation_epochs, int* generation, int epoch){
    (*generation_epochs)++;
    if(*generation_epochs < STICHPROBEN_GROESSE) return false;

    int sippen = sippen_count(count);
    int order[SIPPEN_MAX];
    double sippen_fitness[SIPPEN_MAX] = {0.0};
    int members[SIPPEN_MAX] = {0};
    for(int i = first; i < first + count; i++){
        sippen_fitness[brain_slot(i) - first] += fitness_sum[i];
        members[brain_slot(i) - first]++;
    }
    for(int s = 0; s < sippen; s++){
        order[s] = first + s;
        fitness_sum[first + s] = sippen_fitness[s] / (double)members[s];
    }
    qsort(order, (size_t)sippen, sizeof(int), compare_fitness_descending);
    double samples = (double)*generation_epochs;

    int slot = hof->count < HOF_SIZE ? hof->count++ : rand() % HOF_SIZE;
    copy_brain(&hof->brains[slot], &brains[order[0]]);
    hof->fitness[slot] = fitness_sum[order[0]] / samples;
    hof->epoch[slot] = epoch;
    add_evolution_event(group, 'H', slot, order[0], 0.0, hof->fitness[slot]);

    int replace_count = (int)((double)sippen * MERZ_FAKTOR);
    for(int k = 0; k < replace_count; k++){
        int target = order[sippen - 1 - k];
        int source = order[rand() % replace_count];
        bool mutate = (k % 2) == 1;
        copy_brain(&brains[target], &brains[source]);
        copy_brain(&critics[target], &critics[source]);
        adam_copy(&actor_adam[target], &actor_adam[source]);
        adam_copy(&critic_adam[target], &critic_adam[source]);
        if(mutate) mutate_brain(&brains[target], MUTATION_STRENGTH);
        add_evolution_event(group, mutate ? 'M' : 'C', target, source, fitness_sum[target] / samples, fitness_sum[source] / samples);
    }

    for(int i = first; i < first + count; i++) fitness_sum[i] = 0.0;
    *generation_epochs = 0;
    (*generation)++;
    return replace_count > 0;
}

static void end_training_epoch(int epoch){
    #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(COUNT_AGENTS >= OMP_MIN_AGENTS)
    for(int i = 0; i < COUNT_AGENTS; i++){
        while(n_step_count[i] > 0){
            int oldest = (n_step_head[i] - n_step_count[i] + RL_N_STEP) % RL_N_STEP;
            train_n_step_transition(i, oldest, n_step_count[i]);
            n_step_count[i]--;
        }
    }
    free_n_step_buffers();
    apply_gradients(true);
    for(int i = 0; i < COUNT_AGENTS; i++){
        last_epoch_actor_loss += train_stats[i].actor_loss;
        last_epoch_critic_loss += train_stats[i].critic_loss;
        last_epoch_rl_updates += (int)train_stats[i].updates;
        agents[i].brain = &brains[brain_slot(i)];
    }
    if(last_epoch_rl_updates > 0){
        last_epoch_actor_loss /= (double)last_epoch_rl_updates;
        last_epoch_critic_loss /= (double)last_epoch_rl_updates;
    }

    int prey_count = COUNT_AGENTS_BASE - HUNTER_COUNT;
    bool hunters_learned = last_epoch_steps > 0 && last_epoch_kind != EPOCH_HOF_HUNTERS && !prey_only_mode;
    bool preys_learned = last_epoch_steps > 0 && last_epoch_kind != EPOCH_HOF_PREYS;
    last_epoch_catch_fraction = (double)caught_prey / (double)(initial_prey_count + born_prey);
    last_epoch_hunter_avg = score_group(0, HUNTER_COUNT, hunters_learned, false);
    last_epoch_prey_avg = score_group(HUNTER_COUNT, prey_count, preys_learned, true);

    if(hunters_learned){
        best_hunter_score = agents[0].score;
        for(int h = 1; h < HUNTER_COUNT; h++){
            if(agents[h].score > best_hunter_score) best_hunter_score = agents[h].score;
        }
        if(best_hunter_score > record_hunter_score) record_hunter_score = best_hunter_score;
        last_epoch_culled = evolve_group('H', 0, HUNTER_COUNT, &hunter_hof, &hunter_generation_epochs, &hunter_generation, epoch);
    }
    if(preys_learned){
        last_epoch_prey_culled = evolve_group('P', HUNTER_COUNT, prey_count, &prey_hof, &prey_generation_epochs, &prey_generation, epoch);
    }
    last_epoch_born_prey = born_prey;
    COUNT_AGENTS = COUNT_AGENTS_BASE;
}

void init_training(void){
    for(int i = 0; i < MAX_COUNT_AGENTS; i++){
        advantage_scale[i].mean_square = 1.0;
        advantage_scale[i].count = 0;
    }
    for(int i = 0; i < COUNT_AGENTS; i++){
        randomize_brain(&critics[i]);
        adam_alloc(&actor_adam[i]);
        adam_alloc(&critic_adam[i]);
        grad_alloc(&actor_grad[i]);
        grad_alloc(&critic_grad[i]);
        advantage_scale[i].mean_square = 1.0;
        advantage_scale[i].count = 0;
        fitness_sum[i] = 0.0;
        agent_fitness[i] = 0.0;
        agent_frozen[i] = false;
    }
    hunter_hof.count = 0;
    prey_hof.count = 0;
}

void epoche(int epoch, bool render){
    skip_current_epoch = false;
    reset_simulation();
    if(!begin_training_epoch(epoch)) return;

    int step = 0;
    while(alive_prey > 0 && step < current_step_limit && (!render || !skip_current_epoch)){
        process_global_hotkeys();
        if(force_render && !render) break;

        simulation_step();
        record_training_step();

        if(render){
            render_agents(epoch, step);
        }

        step++;
    }

    last_epoch_steps = step;
    end_training_epoch(epoch);
}
