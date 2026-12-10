#ifndef TRAINING_H
#define TRAINING_H

#include <stdbool.h>
#include "Config.h"
#include "NeuralLogic.h"

typedef struct hall_of_fame{
    neural_net brains[HOF_SIZE];
    double fitness[HOF_SIZE];
    double action_std[HOF_SIZE];   // Exploration der Sippe, aus der der Champion stammt
    int epoch[HOF_SIZE];
    int count;
} hall_of_fame;

// ANCHOR_HUNTERS: eingefrorene Anker-Hunter gegen die aktuellen Preys (misst die Preys), ANCHOR_PREYS umgekehrt.
typedef enum { EPOCH_NORMAL, EPOCH_HOF_HUNTERS, EPOCH_HOF_PREYS, EPOCH_ANCHOR_HUNTERS, EPOCH_ANCHOR_PREYS } epoch_kind;

#define PLATEAU_HISTORY_MAX 64
#define ANCHOR_SATURATION 0.9   // ab hier ist der Anker zu schwach und wird durch den aktuellen Besten ersetzt

typedef struct evolution_event{
    char group;
    char type;
    int target;
    int source;
    double target_fitness;
    double source_fitness;
    int hidden, layers, memory;   // Netzform des Ziels nach dem Ereignis
} evolution_event;

// Hyperparameter einer Sippe (Population Based Training). Startwerte kommen aus sim_config (gestreut um
// pbt_init_spread), danach kopiert die Evolution sie mit den Gewichten und mutiert sie (pbt_perturb).
// Rewards werden bewusst nicht mutiert: der Score muss fuer alle Sippen dasselbe Ziel messen.
typedef struct tribe_hparams{
    double actor_lr;
    double adam_beta1;
    double adam_beta2;
    double rl_gamma;
    double action_std;
    double grad_clip;
    double advantage_ema;
    double action_z_clip;
    double mutation_strength;
    double gae_lambda;
    int adam_batch;
    int rl_n_step;
    int bptt_steps;
} tribe_hparams;

// Der Actor lernt mit Advantage / RMS (gleitend je Agent): seine Schrittweite haengt so nicht von der Groesse
// der Rewards ab. Die Baseline ist der Critic (baseline ist nur noch ein Rest des alten Formats).
typedef struct agent_advantage_scale{
    double baseline;
    double mean_square;
    long long count;
    char padding[40];
} agent_advantage_scale;

typedef struct agent_train_stats{
    double actor_loss;
    long long updates;
    double value_err2;     // Summe (Ziel - V)^2
    double target_sum;     // Summe Ziel
    double target_sq;      // Summe Ziel^2
    double value_sum;      // Summe V (Diagnose)
    double adv_abs;        // Summe |Advantage| vor Normierung (Diagnose)
    double norm_sum;       // PopArt: Summe/Quadrate/Anzahl der Ziele seit dem letzten Gradienten-Sammeln
    double norm_sq;
    double norm_n;
    char padding[40];
} agent_train_stats;

struct arena;

// Eine Arena wird komplett neu initialisiert (Netze, Optimierer, Sippen-Hyperparameter, HOF, Metriken).
// Laeuft bei arena_create und wenn CFG_RESTART-Parameter angewendet werden.
void arena_init_training(struct arena* a);

// Bringt alle Netze der Arena (Sippen, Adam-Zustaende, Hall of Fame, Anker) auf eine gemeinsame Form.
// net2net = true: Formaenderung per nn_reshape (Wachsen exakt); false: neue Zufallsnetze, HOF und Anker leer
// (z. B. bevor ein Checkpoint mit anderer Form geladen wird). Nur zwischen Epochen aufrufen.
void arena_set_net_shape(struct arena* a, int hidden, int layers, int memory, bool net2net);

// Gibt die Verlaufs-Puffer (N-Step/BPTT) frei; sie werden zu jedem Epochenbeginn neu angelegt.
void arena_free_history(struct arena* a);

// Epochen-Lebenszyklus (der Controller faehrt den Step-Loop):
// begin: Positionen, Zeitplaene, Epochenart (HOF), Verlaufs-Puffer fuer N-Step/BPTT.
// step: ein simulation_step + record_training_step; a->epoch_step zaehlt mit.
// running: noch Preys leben und Step-Limit nicht erreicht.
// end: Rest-Puffer trainieren, Fitness, Evolution (PBT), ggf. Wachstum, Metriken.
bool arena_epoch_begin(struct arena* a, int epoch);
int  arena_epoch_step(struct arena* a);
bool arena_epoch_running(const struct arena* a);
void arena_epoch_end(struct arena* a, int epoch);
double arena_benchmark(struct arena* a, int scripted_group, int episodes);
void arena_copy_role(struct arena* dst, const struct arena* src, int group);
void arena_perturb_role(struct arena* a, int group);

#endif
