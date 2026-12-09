#ifndef CONFIG_H
#define CONFIG_H

#include <stdbool.h>

#define START_COUNT_AGENTS 10 // = count prey + hunter
#define SIGHT_RADIUS 80.0 //sichtweite (kreisförmiger sichtbereich); muss ein Vielfaches der Strecke pro Step (MAX_SPEED * DT) sein,
                          // sonst ist ein Gegner schon da, bevor man auf ihn reagieren kann
#define BODY_RADIUS 3.0 //radius des körpers (agenten sind kreisförmig)
#define START_HUNTER_SIGHT_FACTOR 1.2 // Hunter sehen SIGHT_RADIUS * dieser Faktor weit, Preys SIGHT_RADIUS
#define PREY_OFFSPRING_BONUS 0.25 // nur Fitness (Selektion), nicht RL-Reward: Aufschlag auf den Epochen-Score eines urspruenglichen Preys je Nachkomme
                                  // (Kinder, Enkel, ...). Sippen, deren Preys sich viel vermehren, werden so oefter kopiert.
#define START_PREY_SPLIT_STEPS 150 // Prey, das so viele Steps von keinem Hunter gesehen wurde, dupliziert sich (0 = aus)
#define START_MAX_SPEED_HUNTER 600.0 // Hunter: schneller, aber traege (HUNTER_AGILITY)
#define START_MAX_SPEED_PREY 500.0   // Prey: langsamer, aber wendig (PREY_AGILITY)
#define BORDER_LENGTH 300.0 // quadratische arena mit dieser kantenlänge
#define START_EPOCHS 500
#define MAX_COUNT_AGENTS 1900

#define MAX_STEPS_PER_EPOCH 10000
#define START_STEPS_PER_EPOCH 50 // Schrittlimit in Epoche 1, steigt bis zur Action-STD Cutoff Epoche linear auf MAX_STEPS_PER_EPOCH

#define DT 0.07

// Traegheit: pro Step darf sich die Geschwindigkeit hoechstens um AGILITY * eigene Maximalgeschwindigkeit aendern.
// Der Hunter ist schneller, kann aber bei vollem Tempo nur weite Kurven fahren; das Prey kann Haken schlagen.
#define HUNTER_AGILITY 0.2
#define PREY_AGILITY 0.7


#define EAT_TOLERANCE (2 * BODY_RADIUS)
#define START_RENDER_AFTER_EPOCH 100
#define WINDOW_WIDTH 2100
#define WINDOW_HEIGHT 1100
#define ARENA_SIZE 800
#define WINDOW_PADDING 50
#define MAX_EPOCH_HISTORY 10000
#define HOF_SIZE 32               // Hall of Fame: gespeicherte Champions pro Gruppe, Gegner in HOF-Epochen

// Sippen: die Agenten einer Gruppe teilen sich reihum SIPPEN_MAX Netze (Actor + Critic) und lernen gemeinsam daran.
// Ein eigenes Netz pro Agent bekommt viel zu wenig Daten. Evolution und Hall of Fame arbeiten auf den Sippen.
#define SIPPEN_MAX 4              // hoechstens so viele Sippen pro Gruppe
#define SIPPEN_MIN_AGENTS 8       // eine Sippe hat mindestens so viele Agenten (kleine Gruppen: weniger Sippen)

#define STICHPROBEN_GROESSE 8     // Epochen pro Generation (Fitness-Stichproben je Agent vor der Selektion)
#define MERZ_FAKTOR 0.25         // Anteil der schlechtesten Sippen einer Gruppe, der pro Generation ersetzt wird
#define MUTATION_STRENGTH 0.005    // jede zweite Kopie wird mit dieser Staerke mutiert
#define HOF_EPOCH_PROBABILITY 0.25// Anteil der Epochen, in denen eine Gruppe komplett aus HOF-Netzen besteht

// Rewards (alle in der Groessenordnung 1, damit sie in den Wertebereich des Critics passen)
#define STEP_REWARD 0.001         // pro Step: Prey +, Hunter -
#define CATCH_REWARD 1.0          // Grundwert eines Fangs (Hunter +, Prey -)
#define RARITY_BONUS 1.0          // Hunter: spaete Faenge zaehlen mehr; Prey: frueh gefangen werden kostet mehr
#define FIRST_CONTACT_BONUS 1.0   // Fang beim ersten Sichtkontakt des Faengers
#define ASSIST_BONUS 0.25         // pro Sichtkontakt (Hunter: der anderen Hunter, Prey: aller Hunter), max ASSIST_CAP
#define ASSIST_CAP 4
#define WALL_PENALTY 0.01         // pro Step, anteilig zur Strecke, die die Wand verhindert hat (volle Fahrt senkrecht in die Wand = 1)
#define SHAPING_REWARD 0.5        // Lernhilfe: Hunter fuer Annaeherung an das naechste sichtbare Prey, Prey fuer Abstand zum
                                  // naechsten sichtbaren Hunter (potentialbasiert, zaehlt nicht zum Score; 0 = aus)

// INPUT-Dimensionen (30 total):
// Hunter: 3 nächste Preys + 2 nächste Hunter-Kollegen (je Naehe-Vektor x/y, Geschwindigkeit x/y) = 20
// Prey:   2 nächste Hunter + bis zu 3 Teammates       (je Naehe-Vektor x/y, Geschwindigkeit x/y) = 20
// Wandabstände (oben, unten, links, rechts) normiert auf SIGHT_RADIUS              =  4
// Eigene Geschwindigkeit x/y                                                       =  2
// Recurrent memory state (letzte 4 Outputs des vorherigen Frames)                  =  4
#define NN_INPUT       30
#define NN_HIDDEN      28  // Standardwert Neuronen pro Hidden Layer
#define NN_OUTPUT       6  // Wunschgeschwindigkeit x/y [2] + memory[4]
#define NN_MAX_HIDDEN  64  // Max Neuronen pro Hidden Layer (Struct-Groesse)
#define NN_MAX_LAYERS   5  // Max Anzahl Hidden Layer (Struct-Groesse)
#define RL_GAMMA 0.99
#define ACTOR_LR 0.001           // Adam-Schrittweite
#define ADAM_BATCH 64            // Samples je Adam-Schritt (Mini-Batch pro Sippe, gesammelt ueber alle ihre Agenten)
#define ADAM_BETA1 0.9
#define ADAM_BETA2 0.999
#define ADAM_EPS 1e-8
#define CRITIC_LR 0.001
#define ACTION_STD 0.20          // Exploration in Epoche 1
#define ACTION_STD_MIN 0.20      // Exploration ab der Action-STD Cutoff Epoche (kleiner als 0.2 lernt deutlich schlechter)
#define VALUE_CLIP 5.0           // Massstab des (linearen) Critic-Ausgangs und Grenze des normierten Advantage
#define GRAD_CLIP 5.0
#define OUTPUT_INIT_SCALE 0.1    // Skalierung der Startgewichte der Ausgabeschicht
#define DIRECTION_REG 0.5        // zieht die Laenge der Wunschgeschwindigkeit (Ausgaenge 0 und 1) zurueck auf 1, wenn sie darueber liegt
#define MEMORY_REG 0.02          // leichter Zug der Memory-Ausgaenge zu 0
#define ADVANTAGE_EMA 0.001     // Glaettung der Advantage-Normierung
#define ACTION_Z_CLIP 3.0      // Begrenzung der normierten Exploration (action - mean) / std im Actor-Gradienten

#define OMP_MIN_AGENTS 16
#define OMP_CHUNK 4
#define OMP_MIN_PAIRS 20000

#define START_HUNTER_COUNT 1
#define START_PREYS_ARE_TEAM 0
#define NN_LAYERS 3
#define START_RL_N_STEP 3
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
extern int PREY_SPLIT_STEPS;
extern double HUNTER_SIGHT_FACTOR;
extern double MAX_SPEED_HUNTER;
extern double MAX_SPEED_PREY;
extern bool preys_are_team;

void config_set_defaults(void);
bool config_load(const char* path);
bool config_save(const char* path);
void config_setup(void);

#endif
