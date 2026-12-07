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
    bool active;
    bool terminal;
    double input[NN_INPUT];
    double mean[NN_OUTPUT];
    double action[NN_OUTPUT];
    double reward;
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

void init_training(void);
void epoche(int epoch, bool render);

#endif
