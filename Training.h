#ifndef TRAINING_H
#define TRAINING_H

#include <stdbool.h>
#include "Config.h"
#include "NeuralLogic.h"

typedef struct hunter_hof_entry {
    neural_net brain;
    double score_sum;
    int descendant_count;
    char origin;
} hunter_hof_entry;

typedef struct rl_transition{
    double input[NN_INPUT];
    double mean[NN_OUTPUT];
    double action[NN_OUTPUT];
    double next_input[NN_INPUT];
} rl_transition;

extern double agents_per_time;
extern double capt_history[MAX_EPOCH_HISTORY];
extern double hof_avg_history[MAX_EPOCH_HISTORY];
extern double prey_hof_avg_history[MAX_EPOCH_HISTORY];
extern double prey_hof_graph_scale;
extern int capt_history_count;

extern bool last_epoch_culled;
extern bool last_epoch_prey_culled;
extern double last_epoch_hof_avg;
extern double last_epoch_prey_hof_avg;
extern int last_epoch_rl_updates;
extern double last_epoch_actor_loss;
extern double last_epoch_critic_loss;

extern int last_epoch_steps;
extern int current_step_limit;
extern double capt;

extern neural_net critics[MAX_COUNT_AGENTS];
extern hunter_hof_entry hunter_hof[HOF_SIZE];
extern hunter_hof_entry prey_hof[HOF_SIZE];
extern neural_net hunter_hof_queue[HOF_QUEUE_SIZE];
extern double hunter_hof_queue_scores[HOF_QUEUE_SIZE];
extern char hunter_hof_queue_origins[HOF_QUEUE_SIZE];
extern int hof_queue_write;
extern int hof_queue_count;
extern neural_net prey_hof_queue[HOF_QUEUE_SIZE];
extern double prey_hof_queue_scores[HOF_QUEUE_SIZE];
extern char prey_hof_queue_origins[HOF_QUEUE_SIZE];
extern int prey_hof_queue_write;
extern int prey_hof_queue_count;
extern neural_net all_time_best_hunter_brain;
extern bool all_time_best_hunter_brain_valid;

void init_training(void);
void epoche(int epoch, bool render);

#endif
