#ifndef TRAINING_H
#define TRAINING_H

#include <stdbool.h>
#include "Config.h"
#include "NeuralLogic.h"

typedef struct rl_transition{
    double input[NN_INPUT];
    double mean[NN_OUTPUT];
    double action[NN_OUTPUT];
    double next_input[NN_INPUT];
} rl_transition;

typedef struct hall_of_fame{
    neural_net brains[HOF_SIZE];
    double fitness[HOF_SIZE];
    int epoch[HOF_SIZE];
    int count;
} hall_of_fame;

typedef enum { EPOCH_NORMAL, EPOCH_HOF_HUNTERS, EPOCH_HOF_PREYS } epoch_kind;

typedef struct evolution_event{
    char group;
    char type;
    int target;
    int source;
    double target_fitness;
    double source_fitness;
} evolution_event;

extern neural_net critics[MAX_COUNT_AGENTS];
extern hall_of_fame hunter_hof;
extern hall_of_fame prey_hof;
extern bool agent_frozen[MAX_COUNT_AGENTS];
extern double agent_fitness[MAX_COUNT_AGENTS];

extern epoch_kind last_epoch_kind;
extern int last_epoch_steps;
extern int last_epoch_born_prey;
extern int current_step_limit;
extern int last_epoch_rl_updates;
extern double last_epoch_actor_loss;
extern double last_epoch_critic_loss;
extern double last_epoch_catch_fraction;
extern double last_epoch_hunter_avg;
extern double last_epoch_prey_avg;
extern double best_hunter_score;
extern double record_hunter_score;
extern bool last_epoch_culled;
extern bool last_epoch_prey_culled;
extern int hunter_generation;
extern int prey_generation;
extern evolution_event evolution_events[2 * MAX_COUNT_AGENTS];
extern int evolution_event_count;

void init_training(void);
void epoche(int epoch, bool render);

#endif
