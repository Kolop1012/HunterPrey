#ifndef TRAINING_H
#define TRAINING_H

#include <stdbool.h>
#include "Config.h"
#include "NeuralLogic.h"

// input/next_input zeigen in a->n_step_data (Slab je Ring-Slot, Groesse = layout.input).
typedef struct rl_transition{
    double* input;
    double* next_input;
    double mean[NN_OUTPUT];
    double action[NN_OUTPUT];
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

// Gleitendes Mittel von Advantage^2 je Agent. Der Actor lernt mit dem normierten Advantage,
// seine Schrittweite haengt damit nicht von der Groesse der Rewards ab.
typedef struct agent_advantage_scale{
    double mean_square;
    long long count;
    char padding[48];
} agent_advantage_scale;

typedef struct agent_train_stats{
    double actor_loss;
    double critic_loss;
    long long updates;
    char padding[40];
} agent_train_stats;

struct arena;

// Eine Arena wird komplett neu initialisiert (Netze, Optimierer, HOF, Metriken).
// Laeuft bei arena_create und wenn CFG_RESTART-Parameter angewendet werden.
void arena_init_training(struct arena* a);

// Epochen-Lebenszyklus (der Controller faehrt den Step-Loop):
// begin: Positionen, Zeitplaene, Epochenart (HOF), n-step-Puffer.
// step: ein simulation_step + record_training_step; a->epoch_step zaehlt mit.
// running: noch Preys leben und Step-Limit nicht erreicht.
// end: Rest-Puffer trainieren, Fitness, Evolution, Metriken.
bool arena_epoch_begin(struct arena* a, int epoch);
int  arena_epoch_step(struct arena* a);
bool arena_epoch_running(const struct arena* a);
void arena_epoch_end(struct arena* a, int epoch);

#endif
