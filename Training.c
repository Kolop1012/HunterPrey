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
neural_net all_time_best_hunter_brain;
static neural_net recent_hunter_brains[RECENT_HUNTER_HISTORY];
static double recent_hunter_scores[RECENT_HUNTER_HISTORY];
static int recent_hunter_count = 0;
static int recent_hunter_index = 0;
double agents_per_time = 0.0;
double capt = 0.0;
double capt_history[MAX_EPOCH_HISTORY];
double hof_avg_history[MAX_EPOCH_HISTORY];
double prey_hof_avg_history[MAX_EPOCH_HISTORY];
double prey_hof_graph_scale = 1.0;
static bool prey_hof_graph_scale_ready = false;
int capt_history_count = 0;
static double next_mutation_strength = 0.05;
bool all_time_best_hunter_brain_valid = false;
static neural_net epoch_worst_hunter_brain;
static bool epoch_worst_hunter_brain_valid = false;
static neural_net epoch_worst_prey_brain;
static bool epoch_worst_prey_brain_valid = false;

hunter_hof_entry hunter_hof[HOF_SIZE];
hunter_hof_entry prey_hof[HOF_SIZE];
static neural_net worst_hunter_hof[HOF_SIZE];
static neural_net worst_prey_hof[HOF_SIZE];
static int hof_fill_count = 0;
static int prey_hof_fill_count = 0;
neural_net hunter_hof_queue[HOF_QUEUE_SIZE];
double hunter_hof_queue_scores[HOF_QUEUE_SIZE];
char   hunter_hof_queue_origins[HOF_QUEUE_SIZE];
neural_net prey_hof_queue[HOF_QUEUE_SIZE];
double prey_hof_queue_scores[HOF_QUEUE_SIZE];
char   prey_hof_queue_origins[HOF_QUEUE_SIZE];
static double last_epoch_fresh_elite_scores[HOF_SIZE];
static char   last_epoch_fresh_elite_origins[HOF_SIZE];
static char   last_epoch_queue_sub_origins[HOF_SIZE];
static double last_epoch_prey_fresh_elite_scores[HOF_SIZE];
static char   last_epoch_prey_fresh_elite_origins[HOF_SIZE];
static char   last_epoch_prey_queue_sub_origins[HOF_SIZE];
int hof_queue_write = 0;
int hof_queue_count = 0;
int prey_hof_queue_write = 0;
int prey_hof_queue_count = 0;
static int worst_hunter_hof_count = 0;
static int worst_hunter_hof_index = 0;
static int worst_prey_hof_count = 0;
static int worst_prey_hof_index = 0;
bool last_epoch_culled = false;
static int last_epoch_fresh_elites = 0;
double last_epoch_hof_avg = 0.0;
static bool last_epoch_beat_avg = false;
bool last_epoch_prey_culled = false;
static bool PUSH_AWAY = true;
static int last_epoch_prey_fresh_elites = 0;
double last_epoch_prey_hof_avg = 0.0;
static bool last_epoch_prey_beat_avg = false;
int last_epoch_rl_updates = 0;
int last_epoch_steps = 0;
int current_step_limit = MAX_STEPS_PER_EPOCH;
double last_epoch_actor_loss = 0.0;
double last_epoch_critic_loss = 0.0;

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

static void average_brains_by_indices(neural_net* dest, int* indices, int count){
    memset(dest, 0, sizeof(neural_net));
    if(count <= 0) return;
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int w = 0; w < count; w++){
        const neural_net* src = agents[indices[w]].brain;
        for(int h = 0; h < H; h++){
            NN_B_H(dest, 0, h) += NN_B_H(src, 0, h);
            for(int i = 0; i < NN_INPUT; i++) NN_W_IN(dest, h, i) += NN_W_IN(src, h, i);
        }
        for(int l = 0; l < L-1; l++){
            for(int h = 0; h < H; h++){
                NN_B_H(dest, l+1, h) += NN_B_H(src, l+1, h);
                for(int prev = 0; prev < H; prev++) NN_W_H(dest, l, h, prev) += NN_W_H(src, l, h, prev);
            }
        }
        for(int o = 0; o < NN_OUTPUT; o++){
            NN_B_OUT(dest, o) += NN_B_OUT(src, o);
            for(int h = 0; h < H; h++) NN_W_OUT(dest, o, h) += NN_W_OUT(src, o, h);
        }
    }
    double inv = 1.0 / (double)count;
    for(int h = 0; h < H; h++){
        NN_B_H(dest, 0, h) *= inv;
        for(int i = 0; i < NN_INPUT; i++) NN_W_IN(dest, h, i) *= inv;
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            NN_B_H(dest, l+1, h) *= inv;
            for(int prev = 0; prev < H; prev++) NN_W_H(dest, l, h, prev) *= inv;
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        NN_B_OUT(dest, o) *= inv;
        for(int h = 0; h < H; h++) NN_W_OUT(dest, o, h) *= inv;
    }
}

static void update_recent_hunter_history(int hunter_index, double score){
    recent_hunter_brains[recent_hunter_index] = *agents[hunter_index].brain;
    recent_hunter_scores[recent_hunter_index] = score;
    recent_hunter_index = (recent_hunter_index + 1) % RECENT_HUNTER_HISTORY;
    if(recent_hunter_count < RECENT_HUNTER_HISTORY){
        recent_hunter_count++;
    }
}

static void build_hunter_base_brain(neural_net* dest){
    if(!all_time_best_hunter_brain_valid || recent_hunter_count == 0){
        *dest = *agents[HUNTER_INDEX].brain;
        return;
    }

    int best_index = 0;
    int second_best_index = 0;

    for(int i = 1; i < recent_hunter_count; i++){
        if(recent_hunter_scores[i] > recent_hunter_scores[best_index]){
            best_index = i;
        }
    }

    second_best_index = best_index;
    for(int i = 0; i < recent_hunter_count; i++){
        if(i == best_index) continue;
        if(second_best_index == best_index || recent_hunter_scores[i] > recent_hunter_scores[second_best_index]){
            second_best_index = i;
        }
    }

    //weighted_average_brain(dest, &all_time_best_hunter_brain, &recent_hunter_brains[best_index], &recent_hunter_brains[second_best_index]);
    weighted_average_brain(dest, &all_time_best_hunter_brain, &all_time_best_hunter_brain, &all_time_best_hunter_brain);
}

static void train_n_step_transition(int agent_index, int start, int count){
    size_t base = (size_t)agent_index * (size_t)RL_N_STEP;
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
    if(!(flags[last_index] & TRANSITION_TERMINAL)) target_value += discount * critic_value(&critics[agent_index], last->next_input);
    double current_value;
    train_stats[agent_index].critic_loss += train_critic(&critics[agent_index], first->input, target_value, &current_value);
    double advantage = target_value - current_value;
    train_stats[agent_index].actor_loss += train_actor(agents[agent_index].brain, first->input, first->mean, first->action, advantage);
    flags[start] = 0;
    train_stats[agent_index].updates++;
}

static double hof_avg_score(hunter_hof_entry* hof, int index){
    return hof[index].descendant_count > 0 ? hof[index].score_sum / (double)hof[index].descendant_count : -1e30;
}

static void clone_hof_to_agents(void){
    if(!prey_only_mode){
        for(int h = 0; h < HUNTER_COUNT; h++){
            int parent_idx = h % HOF_SIZE;
            agents[h].hof_parent_index = parent_idx;
            copy_brain(agents[h].brain, &hunter_hof[parent_idx].brain);
        }
    }
    for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
        int parent_idx = (i - HUNTER_COUNT) % HOF_SIZE;
        agents[i].hof_parent_index = parent_idx;
        copy_brain(agents[i].brain, &prey_hof[parent_idx].brain);
    }
}

static void sort_hof_worst_first(hunter_hof_entry* hof, int sorted[HOF_SIZE]){
    for(int i = 0; i < HOF_SIZE; i++) sorted[i] = i;
    for(int i = 0; i < HOF_SIZE - 1; i++){
        for(int j = 0; j < HOF_SIZE - 1 - i; j++){
            if(hof_avg_score(hof, sorted[j]) > hof_avg_score(hof, sorted[j + 1])){
                int tmp = sorted[j];
                sorted[j] = sorted[j + 1];
                sorted[j + 1] = tmp;
            }
        }
    }
}

static double hof_avg_all(const hunter_hof_entry* hof){
    double total_score = 0.0;
    int total_descendants = 0;
    for(int i = 0; i < HOF_SIZE; i++){
        total_score += hof[i].score_sum;
        total_descendants += hof[i].descendant_count;
    }
    return total_descendants > 0 ? total_score / (double)total_descendants : 0.0;
}

static void update_hunter_hof_from_rl(void){
    if(HUNTER_COUNT <= 0) return;
    double hof_total_score = 0.0;
    int hof_total_descendants = 0;
    for(int i = 0; i < HOF_SIZE; i++){
        hof_total_score += hunter_hof[i].score_sum;
        hof_total_descendants += hunter_hof[i].descendant_count;
    }
    double hof_avg = hof_total_descendants > 0 ? hof_total_score / (double)hof_total_descendants : -1e30;

    for(int h = 0; h < HUNTER_COUNT; h++){
        int parent_idx = agents[h].hof_parent_index;
        if(parent_idx >= 0 && parent_idx < HOF_SIZE){
            hunter_hof[parent_idx].score_sum += hunter_score[h];
            hunter_hof[parent_idx].descendant_count++;
        }
    }
    last_epoch_hof_avg = hof_avg_all(hunter_hof);

    int best_h = 0;
    for(int h = 1; h < HUNTER_COUNT; h++){
        if(hunter_score[h] > hunter_score[best_h]) best_h = h;
    }
    last_epoch_beat_avg = hof_total_descendants == 0 || hunter_score[best_h] > hof_avg;
    if(last_epoch_beat_avg){
        int best_pidx = agents[best_h].hof_parent_index;
        char best_origin = (best_pidx >= 0 && best_pidx < HOF_SIZE) ? hunter_hof[best_pidx].origin : 'R';
        hunter_hof_queue[hof_queue_write] = *agents[best_h].brain;
        hunter_hof_queue_scores[hof_queue_write] = hunter_score[best_h];
        hunter_hof_queue_origins[hof_queue_write] = best_origin;
        hof_queue_write = (hof_queue_write + 1) % HOF_QUEUE_SIZE;
        if(hof_queue_count < HOF_QUEUE_SIZE) hof_queue_count++;
    }

    int min_samples = hunter_hof[0].descendant_count;
    for(int i = 1; i < HOF_SIZE; i++){
        if(hunter_hof[i].descendant_count < min_samples) min_samples = hunter_hof[i].descendant_count;
    }
    last_epoch_culled = false;
    last_epoch_fresh_elites = 0;
    if(min_samples < STICHPROBEN_GROESSE) return;

    int sorted_hof[HOF_SIZE];
    for(int i = 0; i < HOF_SIZE; i++) sorted_hof[i] = i;
    for(int i = 0; i < HOF_SIZE - 1; i++){
        for(int j = 0; j < HOF_SIZE - 1 - i; j++){
            if(hof_avg_score(hunter_hof, sorted_hof[j]) < hof_avg_score(hunter_hof, sorted_hof[j + 1])){
                int tmp = sorted_hof[j]; sorted_hof[j] = sorted_hof[j + 1]; sorted_hof[j + 1] = tmp;
            }
        }
    }

    int kill_count = (int)(HOF_SIZE * MERZ_FAKTOR);
    if(kill_count < 1) kill_count = 1;
    int keep_count = HOF_SIZE - kill_count;
    int from_queue_n = kill_count / 2;
    int from_clones  = kill_count / 4;
    int from_mutated = kill_count - from_queue_n - from_clones;

    int queue_order[HOF_QUEUE_SIZE];
    for(int q = 0; q < hof_queue_count; q++)
        queue_order[q] = (hof_queue_write - hof_queue_count + q + HOF_QUEUE_SIZE) % HOF_QUEUE_SIZE;
    for(int a = 0; a < hof_queue_count - 1; a++)
        for(int b = 0; b < hof_queue_count - 1 - a; b++)
            if(hunter_hof_queue_scores[queue_order[b]] < hunter_hof_queue_scores[queue_order[b + 1]]){
                int tmp = queue_order[b]; queue_order[b] = queue_order[b + 1]; queue_order[b + 1] = tmp;
            }

    last_epoch_culled = true;
    last_epoch_fresh_elites = 0;
    int queue_used = 0;

    for(int i = 0; i < from_queue_n; i++){
        int slot = sorted_hof[keep_count + i];
        if(i < hof_queue_count){
            hunter_hof[slot].brain = hunter_hof_queue[queue_order[i]];
            hunter_hof[slot].origin = 'N';
            last_epoch_fresh_elite_scores[last_epoch_fresh_elites] = hunter_hof_queue_scores[queue_order[i]];
            last_epoch_fresh_elite_origins[last_epoch_fresh_elites] = 'N';
            last_epoch_queue_sub_origins[last_epoch_fresh_elites] = hunter_hof_queue_origins[queue_order[i]];
            queue_used++;
        } else {
            int src = sorted_hof[i % keep_count];
            hunter_hof[slot].brain = hunter_hof[src].brain;
            hunter_hof[slot].origin = 'E';
            last_epoch_fresh_elite_scores[last_epoch_fresh_elites] = hof_avg_score(hunter_hof, src);
            last_epoch_fresh_elite_origins[last_epoch_fresh_elites] = 'E';
            last_epoch_queue_sub_origins[last_epoch_fresh_elites] = 'E';
        }
        hunter_hof[slot].score_sum = 0.0;
        hunter_hof[slot].descendant_count = 0;
        last_epoch_fresh_elites++;
    }

    for(int i = 0; i < from_clones; i++){
        int slot = sorted_hof[keep_count + from_queue_n + i];
        int src = sorted_hof[i % keep_count];
        hunter_hof[slot].brain = hunter_hof[src].brain;
        hunter_hof[slot].origin = 'E';
        hunter_hof[slot].score_sum = 0.0;
        hunter_hof[slot].descendant_count = 0;
        last_epoch_fresh_elite_scores[last_epoch_fresh_elites] = hof_avg_score(hunter_hof, src);
        last_epoch_fresh_elite_origins[last_epoch_fresh_elites] = 'E';
        last_epoch_queue_sub_origins[last_epoch_fresh_elites] = 'E';
        last_epoch_fresh_elites++;
    }

    for(int i = 0; i < from_mutated; i++){
        int slot = sorted_hof[keep_count + from_queue_n + from_clones + i];
        if(queue_used > 0){
            int qi = queue_order[i % queue_used];
            hunter_hof[slot].brain = hunter_hof_queue[qi];
            mutate_brain(&hunter_hof[slot].brain, 0.05);
            hunter_hof[slot].origin = 'M';
            last_epoch_fresh_elite_scores[last_epoch_fresh_elites] = hunter_hof_queue_scores[qi];
            last_epoch_queue_sub_origins[last_epoch_fresh_elites] = hunter_hof_queue_origins[qi];
        } else {
            int src = sorted_hof[i % keep_count];
            hunter_hof[slot].brain = hunter_hof[src].brain;
            mutate_brain(&hunter_hof[slot].brain, 0.05);
            hunter_hof[slot].origin = 'M';
            last_epoch_fresh_elite_scores[last_epoch_fresh_elites] = hof_avg_score(hunter_hof, src);
            last_epoch_queue_sub_origins[last_epoch_fresh_elites] = 'E';
        }
        hunter_hof[slot].score_sum = 0.0;
        hunter_hof[slot].descendant_count = 0;
        last_epoch_fresh_elite_origins[last_epoch_fresh_elites] = 'M';
        last_epoch_fresh_elites++;
    }

    for(int i = 0; i < HOF_SIZE; i++){
        hunter_hof[i].score_sum = 0.0;
        hunter_hof[i].descendant_count = 0;
    }
    hof_queue_count = 0;
    hof_queue_write = 0;
}

static void update_prey_hof_from_rl(void){
    int prey_count = COUNT_AGENTS - HUNTER_COUNT;
    if(prey_count <= 0) return;
    double hof_total_score = 0.0;
    int hof_total_descendants = 0;
    for(int i = 0; i < HOF_SIZE; i++){
        hof_total_score += prey_hof[i].score_sum;
        hof_total_descendants += prey_hof[i].descendant_count;
    }
    double hof_avg = hof_total_descendants > 0 ? hof_total_score / (double)hof_total_descendants : -1e30;

    for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
        int parent_idx = agents[i].hof_parent_index;
        if(parent_idx >= 0 && parent_idx < HOF_SIZE){
            prey_hof[parent_idx].score_sum += agents[i].score;
            prey_hof[parent_idx].descendant_count++;
        }
    }
    last_epoch_prey_hof_avg = hof_avg_all(prey_hof);

    int best_p = HUNTER_COUNT;
    for(int i = HUNTER_COUNT + 1; i < COUNT_AGENTS; i++){
        if(agents[i].score > agents[best_p].score) best_p = i;
    }
    last_epoch_prey_beat_avg = hof_total_descendants == 0 || agents[best_p].score > hof_avg;
    if(last_epoch_prey_beat_avg){
        int best_pidx = agents[best_p].hof_parent_index;
        char best_origin = (best_pidx >= 0 && best_pidx < HOF_SIZE) ? prey_hof[best_pidx].origin : 'R';
        prey_hof_queue[prey_hof_queue_write] = *agents[best_p].brain;
        prey_hof_queue_scores[prey_hof_queue_write] = agents[best_p].score;
        prey_hof_queue_origins[prey_hof_queue_write] = best_origin;
        prey_hof_queue_write = (prey_hof_queue_write + 1) % HOF_QUEUE_SIZE;
        if(prey_hof_queue_count < HOF_QUEUE_SIZE) prey_hof_queue_count++;
    }

    int min_samples = prey_hof[0].descendant_count;
    for(int i = 1; i < HOF_SIZE; i++){
        if(prey_hof[i].descendant_count < min_samples) min_samples = prey_hof[i].descendant_count;
    }
    last_epoch_prey_culled = false;
    last_epoch_prey_fresh_elites = 0;
    if(min_samples < STICHPROBEN_GROESSE) return;

    int sorted_hof[HOF_SIZE];
    for(int i = 0; i < HOF_SIZE; i++) sorted_hof[i] = i;
    for(int i = 0; i < HOF_SIZE - 1; i++){
        for(int j = 0; j < HOF_SIZE - 1 - i; j++){
            if(hof_avg_score(prey_hof, sorted_hof[j]) < hof_avg_score(prey_hof, sorted_hof[j + 1])){
                int tmp = sorted_hof[j]; sorted_hof[j] = sorted_hof[j + 1]; sorted_hof[j + 1] = tmp;
            }
        }
    }

    int kill_count = (int)(HOF_SIZE * MERZ_FAKTOR);
    if(kill_count < 1) kill_count = 1;
    int keep_count = HOF_SIZE - kill_count;
    int from_queue_n = kill_count / 2;
    int from_clones  = kill_count / 4;
    int from_mutated = kill_count - from_queue_n - from_clones;

    int queue_order[HOF_QUEUE_SIZE];
    for(int q = 0; q < prey_hof_queue_count; q++)
        queue_order[q] = (prey_hof_queue_write - prey_hof_queue_count + q + HOF_QUEUE_SIZE) % HOF_QUEUE_SIZE;
    for(int a = 0; a < prey_hof_queue_count - 1; a++)
        for(int b = 0; b < prey_hof_queue_count - 1 - a; b++)
            if(prey_hof_queue_scores[queue_order[b]] < prey_hof_queue_scores[queue_order[b + 1]]){
                int tmp = queue_order[b]; queue_order[b] = queue_order[b + 1]; queue_order[b + 1] = tmp;
            }

    last_epoch_prey_culled = true;
    last_epoch_prey_fresh_elites = 0;
    int queue_used = 0;

    for(int i = 0; i < from_queue_n; i++){
        int slot = sorted_hof[keep_count + i];
        if(i < prey_hof_queue_count){
            prey_hof[slot].brain = prey_hof_queue[queue_order[i]];
            prey_hof[slot].origin = 'N';
            last_epoch_prey_fresh_elite_scores[last_epoch_prey_fresh_elites] = prey_hof_queue_scores[queue_order[i]];
            last_epoch_prey_fresh_elite_origins[last_epoch_prey_fresh_elites] = 'N';
            last_epoch_prey_queue_sub_origins[last_epoch_prey_fresh_elites] = prey_hof_queue_origins[queue_order[i]];
            queue_used++;
        } else {
            int src = sorted_hof[i % keep_count];
            prey_hof[slot].brain = prey_hof[src].brain;
            prey_hof[slot].origin = 'E';
            last_epoch_prey_fresh_elite_scores[last_epoch_prey_fresh_elites] = hof_avg_score(prey_hof, src);
            last_epoch_prey_fresh_elite_origins[last_epoch_prey_fresh_elites] = 'E';
            last_epoch_prey_queue_sub_origins[last_epoch_prey_fresh_elites] = 'E';
        }
        prey_hof[slot].score_sum = 0.0;
        prey_hof[slot].descendant_count = 0;
        last_epoch_prey_fresh_elites++;
    }

    for(int i = 0; i < from_clones; i++){
        int slot = sorted_hof[keep_count + from_queue_n + i];
        int src = sorted_hof[i % keep_count];
        prey_hof[slot].brain = prey_hof[src].brain;
        prey_hof[slot].origin = 'E';
        prey_hof[slot].score_sum = 0.0;
        prey_hof[slot].descendant_count = 0;
        last_epoch_prey_fresh_elite_scores[last_epoch_prey_fresh_elites] = hof_avg_score(prey_hof, src);
        last_epoch_prey_fresh_elite_origins[last_epoch_prey_fresh_elites] = 'E';
        last_epoch_prey_queue_sub_origins[last_epoch_prey_fresh_elites] = 'E';
        last_epoch_prey_fresh_elites++;
    }

    for(int i = 0; i < from_mutated; i++){
        int slot = sorted_hof[keep_count + from_queue_n + from_clones + i];
        if(queue_used > 0){
            int qi = queue_order[i % queue_used];
            prey_hof[slot].brain = prey_hof_queue[qi];
            mutate_brain(&prey_hof[slot].brain, 0.05);
            prey_hof[slot].origin = 'M';
            last_epoch_prey_fresh_elite_scores[last_epoch_prey_fresh_elites] = prey_hof_queue_scores[qi];
            last_epoch_prey_queue_sub_origins[last_epoch_prey_fresh_elites] = prey_hof_queue_origins[qi];
        } else {
            int src = sorted_hof[i % keep_count];
            prey_hof[slot].brain = prey_hof[src].brain;
            mutate_brain(&prey_hof[slot].brain, 0.05);
            prey_hof[slot].origin = 'M';
            last_epoch_prey_fresh_elite_scores[last_epoch_prey_fresh_elites] = hof_avg_score(prey_hof, src);
            last_epoch_prey_queue_sub_origins[last_epoch_prey_fresh_elites] = 'E';
        }
        prey_hof[slot].score_sum = 0.0;
        prey_hof[slot].descendant_count = 0;
        prey_hof[slot].origin = 'M';
        last_epoch_prey_fresh_elite_origins[last_epoch_prey_fresh_elites] = 'M';
        last_epoch_prey_fresh_elites++;
    }

    for(int i = 0; i < HOF_SIZE; i++){
        prey_hof[i].score_sum = 0.0;
        prey_hof[i].descendant_count = 0;
    }
    prey_hof_queue_count = 0;
    prey_hof_queue_write = 0;
}

static void free_n_step_buffers(void){
    free(n_step_buffer);
    free(n_step_rewards);
    free(n_step_flags);
    n_step_buffer = NULL;
    n_step_rewards = NULL;
    n_step_flags = NULL;
}

static bool begin_training_epoch(int epoch){
    if(ACTION_STD_CUTOFF_EPOCH > 1 && epoch <= ACTION_STD_CUTOFF_EPOCH){
        current_action_std = 0.20 - (0.20 - 0.01) * (double)(epoch - 1) / (double)(ACTION_STD_CUTOFF_EPOCH - 1);
    } else {
        current_action_std = 0.01;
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
    last_epoch_fresh_elites = 0;
    last_epoch_prey_fresh_elites = 0;

    size_t transition_count = (size_t)COUNT_AGENTS * (size_t)RL_N_STEP;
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
    return true;
}

static void record_training_step(void){
    #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(COUNT_AGENTS >= OMP_MIN_AGENTS)
    for(int i = 0; i < COUNT_AGENTS; i++){
        if(!step_active[i]) continue;
        double reward = is_hunter(i) ? -0.001 : 0.001;
        bool terminal = false;
        if(is_hunter(i)){
            if(!prey_only_mode){
                reward += hunter_score[i] - hunter_score_before[i];
            }
        } else {
            if(agents[i].tot){
                reward = prey_catch_reward[i];
                terminal = true;
            }
        }
        if(alive_prey <= 1) terminal = true;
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
}

static void end_training_epoch(void){
    #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(COUNT_AGENTS >= OMP_MIN_AGENTS)
    for(int i = 0; i < COUNT_AGENTS; i++){
        while(n_step_count[i] > 0){
            int oldest = (n_step_head[i] - n_step_count[i] + RL_N_STEP) % RL_N_STEP;
            train_n_step_transition(i, oldest, n_step_count[i]);
            n_step_count[i]--;
        }
    }
    free_n_step_buffers();
    for(int i = 0; i < COUNT_AGENTS; i++){
        last_epoch_actor_loss += train_stats[i].actor_loss;
        last_epoch_critic_loss += train_stats[i].critic_loss;
        last_epoch_rl_updates += (int)train_stats[i].updates;
    }

    int best_hunter_index = 0;
    double current_agents_per_time = hunter_score[0];
    for(int h = 1; h < HUNTER_COUNT; h++){
        if(hunter_score[h] > current_agents_per_time){
            current_agents_per_time = hunter_score[h];
            best_hunter_index = h;
        }
    }
    capt = current_agents_per_time;
    if(capt_history_count < MAX_EPOCH_HISTORY){
        capt_history[capt_history_count++] = capt;
    }else{
        memmove(capt_history, capt_history + 1, sizeof(double) * (MAX_EPOCH_HISTORY - 1));
        memmove(hof_avg_history, hof_avg_history + 1, sizeof(double) * (MAX_EPOCH_HISTORY - 1));
        memmove(prey_hof_avg_history, prey_hof_avg_history + 1, sizeof(double) * (MAX_EPOCH_HISTORY - 1));
        capt_history[MAX_EPOCH_HISTORY - 1] = capt;
        hof_avg_history[MAX_EPOCH_HISTORY - 1] = last_epoch_hof_avg;
        prey_hof_avg_history[MAX_EPOCH_HISTORY - 1] = last_epoch_prey_hof_avg;
    }
    if(current_agents_per_time > agents_per_time){
        agents_per_time = current_agents_per_time;
        all_time_best_hunter_brain = *agents[best_hunter_index].brain;
        all_time_best_hunter_brain_valid = true;
    }
    if(!prey_only_mode){
        update_hunter_hof_from_rl();
    } else {
        last_epoch_hof_avg = 0.0;
        last_epoch_beat_avg = false;
    }
    update_prey_hof_from_rl();
    if(capt_history_count > 0){
        hof_avg_history[capt_history_count - 1] = last_epoch_hof_avg;
        prey_hof_avg_history[capt_history_count - 1] = last_epoch_prey_hof_avg;
    }
    if(last_epoch_rl_updates > 0){
        last_epoch_actor_loss /= (double)last_epoch_rl_updates;
        last_epoch_critic_loss /= (double)last_epoch_rl_updates;
    }
    if(!prey_hof_graph_scale_ready && capt_history_count >= 10){
        double hunter_peak = 0.0;
        double prey_peak = 0.0;
        for(int i = 0; i < 10; i++){
            if(hof_avg_history[i] > hunter_peak) hunter_peak = hof_avg_history[i];
            if(prey_hof_avg_history[i] > prey_peak) prey_peak = prey_hof_avg_history[i];
        }
        if(prey_peak > 0.000001 && hunter_peak > 0.000001) prey_hof_graph_scale = hunter_peak / prey_peak;
        prey_hof_graph_scale_ready = true;
    }
}

void init_training(void){
    for(int i = 0; i < COUNT_AGENTS; i++){
        randomize_brain(&critics[i]);
    }
    for(int i = 0; i < HOF_SIZE; i++){
        randomize_brain(&hunter_hof[i].brain);
        hunter_hof[i].score_sum = 0.0;
        hunter_hof[i].descendant_count = 0;
        hunter_hof[i].origin = 'E';
        randomize_brain(&prey_hof[i].brain);
        prey_hof[i].score_sum = 0.0;
        prey_hof[i].descendant_count = 0;
        prey_hof[i].origin = 'E';
    }
}

void epoche(int epoch, bool render){ //parameter gegebenenfalls anpassen
    skip_current_epoch = false;
    reset_simulation();
    clone_hof_to_agents();
    if(!begin_training_epoch(epoch)) return;

    int step = 0;
    while(alive_prey > 1 && step < current_step_limit && (!render || !skip_current_epoch)){
        process_global_hotkeys();
        if(force_render && !render) break;

        simulation_step(step);
        record_training_step();

        if(render){
            render_agents(epoch, step);
        }

        step++;
    }

    last_epoch_steps = step;
    finish_simulation(step);
    end_training_epoch();
}
