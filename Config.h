#ifndef CONFIG_H
#define CONFIG_H

#include <stdbool.h>

#define START_COUNT_AGENTS 10 // = count prey + hunter
#define SIGHT_RADIUS 50.0 //sichtweite (kreisförmiger sichtbereich)
#define BODY_RADIUS 2.0 //radius des körpers (agenten sind kreisförmig)
#define START_MAX_SPEED_HUNTER 500.0
#define START_MAX_SPEED_PREY 500.0
#define BORDER_LENGTH 300.0 // quadratische arena mit dieser kantenlänge
#define START_EPOCHS 500
#define MAX_COUNT_AGENTS 500
#define HUNTER_INDEX 0

#define MAX_STEPS_PER_EPOCH 5000
#define START_STEPS_PER_EPOCH 100 // Schrittlimit in Epoche 1, steigt bis zur Action-STD Cutoff Epoche linear auf MAX_STEPS_PER_EPOCH

#define DT 0.01


#define EAT_TOLERANCE (1.0 * BODY_RADIUS)
#define START_RENDER_AFTER_EPOCH 100
#define WINDOW_WIDTH 2100
#define WINDOW_HEIGHT 1100
#define ARENA_SIZE 800
#define WINDOW_PADDING 50
#define MAX_EPOCH_HISTORY 10000
#define RECENT_HUNTER_HISTORY 5
#define HOF_SIZE 16

#define STICHPROBEN_GROESSE 4
#define MERZ_FAKTOR 0.5
#define HOF_QUEUE_SIZE 100
#define MUT_RATE 0.005

// INPUT-Dimensionen (28 total):
// Hunter: 3 nächste Preys + 2 nächste Hunter-Kollegen (je dist, relX, relY, speed) = 20
// Prey:   1 nächster Hunter + bis zu 4 Teammates               (je dist, relX, relY, speed) = 20
// Wandabstände (oben, unten, links, rechts) normiert auf SIGHT_RADIUS              =  4
// Recurrent memory state (letzte 4 Outputs des vorherigen Frames)                  =  4
#define NN_INPUT       28
#define NN_HIDDEN      28  // Standardwert Neuronen pro Hidden Layer
#define NN_OUTPUT       7  // normed_direction[2] + speed[1] + memory[4]
#define NN_MAX_HIDDEN  64  // Max Neuronen pro Hidden Layer (Struct-Groesse)
#define NN_MAX_LAYERS   5  // Max Anzahl Hidden Layer (Struct-Groesse)
#define RL_GAMMA 0.99
#define ACTOR_LR 0.0004
#define CRITIC_LR 0.0010
#define ACTION_STD 0.20
#define VALUE_CLIP 20.0
#define GRAD_CLIP 5.0

#define OMP_MIN_AGENTS 16
#define OMP_CHUNK 4
#define OMP_MIN_PAIRS 20000

#define START_HUNTER_COUNT 1
#define START_PREYS_ARE_TEAM 0
#define NN_LAYERS 3
#define START_RL_N_STEP 100
#define START_ACTION_STD_CUTOFF_EPOCH 500

#define CONFIG_FILE "last_config.cfg"
#define PERSIST_DIR "network_persistent"
#define SAVE_EVERY_EPOCHS 20

extern int COUNT_AGENTS;
extern int EPOCHS;
extern int HUNTER_COUNT;
extern int RL_N_STEP;
extern int ACTION_STD_CUTOFF_EPOCH;
extern int render_start_epoch;
extern double MAX_SPEED_HUNTER;
extern double MAX_SPEED_PREY;
extern bool preys_are_team;

void config_set_defaults(void);
bool config_load(const char* path);
bool config_save(const char* path);
void config_setup(void);

#endif
