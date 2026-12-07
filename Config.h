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

#define MAX_STEPS_PER_EPOCH 1000
#define START_STEPS_PER_EPOCH 100 // Schrittlimit in Epoche 1, steigt bis zur Action-STD Cutoff Epoche linear auf MAX_STEPS_PER_EPOCH

#define DT 0.01


#define EAT_TOLERANCE (0.05 * BODY_RADIUS)
#define START_RENDER_AFTER_EPOCH 100
#define WINDOW_WIDTH 2100
#define WINDOW_HEIGHT 1100
#define ARENA_SIZE 800
#define WINDOW_PADDING 50
#define MAX_EPOCH_HISTORY 10000
#define HOF_SIZE 16               // Hall of Fame: gespeicherte Champions pro Gruppe, Gegner in HOF-Epochen

#define STICHPROBEN_GROESSE 3     // Epochen pro Generation (Fitness-Stichproben je Agent vor der Selektion)
#define MERZ_FAKTOR 0.75          // Anteil der schlechtesten Agenten einer Gruppe, der pro Generation ersetzt wird
#define MUTATION_STRENGTH 0.01    // jede zweite Kopie wird mit dieser Staerke mutiert
#define HOF_EPOCH_PROBABILITY 0.2 // Anteil der Epochen, in denen eine Gruppe komplett aus HOF-Netzen besteht

// Rewards (alle in der Groessenordnung 1, damit sie in den Wertebereich des Critics passen)
#define STEP_REWARD 0.001         // pro Step: Prey +, Hunter -
#define CATCH_REWARD 1.0          // Grundwert eines Fangs (Hunter +, Prey -)
#define RARITY_BONUS 1.0          // Hunter: spaete Faenge zaehlen mehr; Prey: frueh gefangen werden kostet mehr
#define FIRST_CONTACT_BONUS 1.0   // Fang beim ersten Sichtkontakt des Faengers
#define ASSIST_BONUS 0.25         // pro Sichtkontakt (Hunter: der anderen Hunter, Prey: aller Hunter), max ASSIST_CAP
#define ASSIST_CAP 4
#define HUNTER_MOVE_REWARD 0.002  // Hunter pro Step, anteilig zur tatsaechlich zurueckgelegten Strecke: stehen bleiben
                                  // oder gegen die Wand laufen bringt nichts, freie Bewegung gleicht die Step-Kosten aus
#define SHAPING_REWARD 0.5        // Lernhilfe: Hunter fuer Annaeherung an das naechste sichtbare Prey, Prey fuer Abstand zum
                                  // naechsten sichtbaren Hunter (potentialbasiert, zaehlt nicht zum Score; 0 = aus)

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
#define ACTOR_LR 0.001           // Adam-Schrittweite
#define ADAM_BATCH 16            // Samples je Adam-Schritt (Mini-Batch pro Agent)
#define ADAM_BETA1 0.9
#define ADAM_BETA2 0.999
#define ADAM_EPS 1e-8
#define CRITIC_LR 0.001          // der Critic-Fehler wird in Einheiten von VALUE_CLIP gemessen
#define ACTION_STD 0.20          // Exploration in Epoche 1
#define ACTION_STD_MIN 0.10      // Exploration ab der Action-STD Cutoff Epoche
#define VALUE_CLIP 5.0
#define GRAD_CLIP 5.0
#define OUTPUT_INIT_SCALE 0.1    // Skalierung der Startgewichte der Ausgabeschicht
#define DIRECTION_RADIUS 0.5     // Soll-Laenge des Richtungsvektors (Ausgaenge 0 und 1)
#define DIRECTION_REG 0.5        // Staerke, mit der die Laenge dorthin gezogen wird
#define MEMORY_REG 0.02          // leichter Zug der Memory-Ausgaenge zu 0
#define ADVANTAGE_EMA 0.001     // Glaettung der Advantage-Normierung
#define ACTION_Z_CLIP 3.0      // Begrenzung der normierten Exploration (action - mean) / std im Actor-Gradienten

#define OMP_MIN_AGENTS 16
#define OMP_CHUNK 4
#define OMP_MIN_PAIRS 20000

#define START_HUNTER_COUNT 1
#define START_PREYS_ARE_TEAM 0
#define NN_LAYERS 3
#define START_RL_N_STEP 10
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
