#ifndef SIMULATION_H
#define SIMULATION_H

#include <stdbool.h>
#include <math.h>
#include <stdint.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Training.h"

// Zeilenlaenge der GRU-Zustaende je Agent (a->h_stride): die groesste GRU-Breite, die eine Sippe erreichen kann,
// damit Sippen verschieden grosse GRUs haben koennen.
static inline int sim_h_stride_cfg(const sim_config* cfg){
    return cfg->grow_max_memory > cfg->nn_memory ? cfg->grow_max_memory : cfg->nn_memory;
}

typedef struct agent{
    bool tot; //true wenn gegessen. für hunter agenten immer true
    double pos[2]; //position in der arena
    double normed_direction[2]; //normierter richtungsvektor
    double speed; //geschwindigkeit 0 bis MAX_SPEED
    double vel[2]; //geschwindigkeitsvektor (= normed_direction * speed)
    double energy; //Regel Energie: 0..1, nur Hunter verbrauchen sie beim Sprint
    neural_net* brain; //neurales netz bzw gehirn des agenten

    double score; //Summe aller Rewards der Epoche
}agent;

// Eine Arena ist ein kompletter, unabhaengiger Simulations- und Trainingszustand
// (Model im MVC). Spaeter koennen mehrere Arenen mit eigenen Regeln (cfg.rule_*)
// parallel in einem Fenster laufen. Die Struct liegt auf dem Heap (arena_create).
typedef struct arena{
    sim_config cfg;
    nn_layout layout;

    int count_agents;       // waechst waehrend einer Epoche durch Prey-Teilung
    int count_agents_base;  // Agentenzahl zu Epochenbeginn
    int h_stride;           // Zeilenlaenge von agent_h/step_h_prev/hist_h (siehe sim_h_stride_cfg)
    int max_live_agents;    // Puffergroesse: MAX_COUNT_AGENTS, im Everything-Mode agent_input_cap
    int initial_prey_count;
    int alive_prey;
    int caught_prey;        // in dieser Epoche gefangene Preys
    int born_prey;          // in dieser Epoche durch Teilung entstandene Preys
    // Hunter haben feste Plaetze 0..hunter_slots-1 (Start-Hunter + Platz fuer Nachwuchs); tote/leere Plaetze sind tot.
    int hunter_slots;
    double auto_start[CFG_AUTO_MAX];   // Startwerte der automatisierten Parameter (Wert bei Trainingsbeginn)
    int starve_limit;       // Steps ohne Fang bis zum Verhungern in dieser Epoche (0 = aus), siehe begin_training_epoch
    int alive_hunters;
    int born_hunters, starved_hunters;      // in dieser Epoche
    int hunger[MAX_COUNT_AGENTS];           // Steps seit dem letzten Fang (Hunter)
    int hunter_catches[MAX_COUNT_AGENTS];   // Faenge seit der letzten Teilung (Hunter)
    int life_steps[MAX_COUNT_AGENTS];       // Steps am Leben in dieser Epoche (Fitness nur fuer Agenten, die lebten)
    int epoch_step;         // laufender Step der Epoche (Controller-Loop)

    // Regeln: Gelaende je Epoche (Hoehenkarte = Summe weicher Gauss-Huegel, Hoehlen = Kreise)
    int hill_count;
    double hill_pos[MAX_HILLS][2], hill_sigma[MAX_HILLS], hill_amp[MAX_HILLS];
    int cave_count;
    double cave_pos[MAX_CAVES][2], cave_radius[MAX_CAVES];
    bool scripted[2];       // Benchmark: Gruppe (0 Hunter, 1 Preys) handelt nach fester Regel statt Netz
    // Action Repeat: jeder Agent entscheidet alle action_repeat Steps neu (act_timer zaehlt herunter); die Rewards
    // dazwischen werden aufsummiert und als ein Uebergang gespeichert. has_decision: seit der letzten Aufzeichnung
    // gab es eine Entscheidung (frisch Geborene erst ab ihrer ersten).
    int act_timer[MAX_COUNT_AGENTS];
    bool has_decision[MAX_COUNT_AGENTS];
    double acc_reward[MAX_COUNT_AGENTS];
    int hist_agents;        // Agenten-Indizes mit Platz im Trainingsverlauf (Geburten nur darunter)
    int role_samples[2];    // PPO: gesammelte Entscheidungen je Rolle seit dem letzten Update
    int terrain_version;    // zaehlt bei jedem neuen Gelaende hoch (die Ansicht baut ihr Bild dann neu)

    agent agents[MAX_COUNT_AGENTS];
    int slot_agent[MAX_COUNT_AGENTS][NN_NEIGHBOURS];  // Nachbar-Slots (nach Abstand, oder fest mit sticky_slots)
    int agent_tribe[MAX_COUNT_AGENTS];      // kompakter Sippen-Index (siehe unten)
    int agent_lineage[MAX_COUNT_AGENTS];    // Index des urspruenglichen Preys
    int lineage_offspring[MAX_COUNT_AGENTS];// Nachkommen je urspruenglichem Prey

    // Sippen-Netze, kompakt: Hunter-Sippen in [0, s_h), Prey-Sippen in [SIPPEN_MAX, SIPPEN_MAX+s_p).
    neural_net brains[2 * SIPPEN_MAX];
    // Eigener Critic je Sippe (eigene Gewichte, eigener GRU). Input = Beobachtung + GRU-Zustand des Actors
    // (die ersten critic_mem_in Werte), Ausgang NN_VALUE = geschaetzter Return. Kein Gradient fliesst in den Actor.
    neural_net critics[2 * SIPPEN_MAX];
    // PopArt je Sippe: der Critic lernt (Return - mu) / sigma; V = mu + sigma * Ausgang. nu = gleitendes Mittel der
    // Quadrate. Aendern sich mu/sigma, wird die Ausgabeschicht so umgerechnet, dass V gleich bleibt.
    double critic_mu[2 * SIPPEN_MAX], critic_nu[2 * SIPPEN_MAX];
    nn_layout critic_layout;
    int critic_mem_in;
    tribe_hparams tribe_hp[2 * SIPPEN_MAX];   // PBT: Hyperparameter je Sippe
    sim_config hp_center;                     // Startwerte, auf die tribe_hp zuletzt gesetzt wurden
    // Anker: eingefrorene Gegner, an denen echter Fortschritt gemessen wird (0 = Hunter, 1 = Preys).
    neural_net anchor[2];
    double anchor_std[2];
    bool anchor_valid[2];
    int hof_last[2];                          // HOF-Slot des zuletzt eingetragenen Champions
    double plateau_history[2][PLATEAU_HISTORY_MAX];
    int plateau_count[2];
    bool arch_pending[2];                     // Plateau erkannt: naechste Generation bekommt Formmutationen
    int global_grow_kind;                     // ohne PBT-Architektur: reihum breiter / GRU / tiefer
    double alive_integral;                    // Summe des lebenden Prey-Anteils ueber die Steps der Epoche
    hall_of_fame hunter_hof;
    hall_of_fame prey_hof;
    bool agent_frozen[MAX_COUNT_AGENTS];
    double agent_action_std[MAX_COUNT_AGENTS];   // Exploration in dieser Epoche (Sippe oder HOF-Champion)
    double agent_fitness[MAX_COUNT_AGENTS];

    // Step-Puffer (vor/waehrend/nach einem simulation_step)
    bool step_active[MAX_COUNT_AGENTS];
    double* step_input;      // [max_live_agents * layout.input] Zeile i: +i*layout.input
    double* step_h_prev;     // [max_live_agents * h_stride] GRU-Zustand vor dem Step
    double* agent_h;         // [max_live_agents * h_stride] GRU-Zustand (Gedaechtnis) je Agent
    double step_mean[MAX_COUNT_AGENTS][NN_OUTPUT];
    double step_action[MAX_COUNT_AGENTS][NN_OUTPUT];
    double step_reward[MAX_COUNT_AGENTS];
    double step_shaping[MAX_COUNT_AGENTS];

    // Simulations-Interna
    agent previous_agents[MAX_COUNT_AGENTS];
    bool eaten[MAX_COUNT_AGENTS];
    int eating_hunter[MAX_COUNT_AGENTS];
    uint64_t agent_rng[MAX_COUNT_AGENTS];
    double potential[MAX_COUNT_AGENTS];
    int unseen_steps[MAX_COUNT_AGENTS];
    double nearest_opponent[MAX_COUNT_AGENTS];
    bool potential_valid;
    bool* prey_in_hunter_sight_prev;   // [hunter * MAX + prey], Heap (MAX^2)
    int* hunter_prey_entry_count;      // [hunter * MAX + prey], Heap (MAX^2)

    // Trainings-Zustand
    adam_state actor_adam[2 * SIPPEN_MAX];
    grad_buffer actor_grad[MAX_COUNT_AGENTS];
    adam_state critic_adam[2 * SIPPEN_MAX];
    grad_buffer critic_grad[MAX_COUNT_AGENTS];
    double* critic_h;        // [max_live_agents * critic_layout.memory] GRU-Zustand des Critics je Agent
    double* critic_h_prev;   // dito vor dem Step (fuer BPTT)
    double* step_critic_input;   // [max_live_agents * critic_layout.input]
    double step_value[MAX_COUNT_AGENTS];   // Critic-Schaetzung dieses Steps
    // Verlauf je Agent fuer N-Step-Returns und BPTT: Ring mit hist_capacity Steps, Step t liegt in Slot
    // t % hist_capacity. [hist_first, hist_next) = gespeicherte, noch nicht trainierte Steps.
    int hist_capacity;
    double* hist_input;      // [max_live_agents * cap * layout.input]
    double* hist_h;          // [max_live_agents * cap * h_stride] GRU-Zustand vor dem Step
    double* hist_mean;       // [max_live_agents * cap * NN_OUTPUT]
    double* hist_action;     // [max_live_agents * cap * NN_OUTPUT]
    double* hist_value;      // [max_live_agents * cap] Critic-Schaetzung beim Handeln
    double* hist_ch;         // [max_live_agents * cap * critic_layout.memory] Critic-GRU-Zustand vor dem Step
    double* hist_adv;        // PPO: normierter Advantage je Step des laufenden Rollouts
    double* hist_ret;        // PPO: Critic-Ziel (Return-Einheiten) je Step
    int ppo_len[MAX_COUNT_AGENTS];    // PPO: Entscheidungen des Agenten im laufenden Update
    double* hist_reward;     // [max_live_agents * cap]
    unsigned char* hist_terminal; // [max_live_agents * cap]
    int hist_first[MAX_COUNT_AGENTS];
    int hist_next[MAX_COUNT_AGENTS];
    agent_train_stats train_stats[MAX_COUNT_AGENTS];
    agent_advantage_scale advantage_scale[MAX_COUNT_AGENTS];
    double fitness_sum[MAX_COUNT_AGENTS];
    int hunter_generation_epochs;
    int prey_generation_epochs;

    // Metriken / Ergebnisse der letzten Epoche
    epoch_kind last_epoch_kind;
    int last_epoch_steps;
    int last_epoch_born_prey;
    int last_epoch_born_hunters, last_epoch_starved_hunters;
    int current_step_limit;
    int last_epoch_rl_updates;
    double last_epoch_actor_loss;
    bool last_epoch_grew;
    bool last_epoch_plateau[2];
    double last_anchor_score[2];   // Ergebnis des letzten Anker-Tests (NAN, wenn es keiner war)
    double last_epoch_catch_fraction;
    double last_epoch_hunter_avg;
    double last_epoch_prey_avg;
    double best_hunter_score;
    double record_hunter_score;
    bool last_epoch_culled;
    bool last_epoch_prey_culled;
    int hunter_generation;
    int prey_generation;
    evolution_event evolution_events[2 * MAX_COUNT_AGENTS];
    int evolution_event_count;
    double current_action_std;   // Mittel der Sippen-Exploration (Anzeige)
    double mean_actor_lr;        // Mittel der Sippen-Lernraten (Anzeige)
    double mean_n_step;          // Mittel der Sippen-N-Steps (Anzeige)
    double mean_gae_lambda;      // Mittel der Sippen-Lambdas (Anzeige)
    double critic_ev[2 * SIPPEN_MAX];   // Explained Variance des Critics je Sippe (letzte Epoche mit Daten)
    double mean_critic_ev;       // Mittel ueber die benutzten Sippen (Anzeige)
    double mean_hidden, mean_layers, mean_memory;   // Mittel der Sippen-Netzformen (Anzeige)
} arena;

// Anzahl Sippen einer Gruppe mit count Agenten.
static inline int sim_sippen_count(const sim_config* cfg, int count){
    if(cfg->role_shared_nets) return 1;   // ein gemeinsames Netz je Rolle
    int sippen = count / cfg->sippen_min_agents;
    if(sippen > SIPPEN_MAX) sippen = SIPPEN_MAX;
    return sippen < 1 ? 1 : sippen;
}

static inline double sim_critic_sigma(const arena* a, int slot){
    double var = a->critic_nu[slot] - a->critic_mu[slot] * a->critic_mu[slot];
    return var > 1e-4 ? sqrt(var) : 1e-2;
}

// Hive-Mind: alle Hunter teilen ein Netz (eine Sippe).
// Hunter haben eine eigene Mindestgroesse (wenige Hunter sollen trotzdem mehrere Sippen bilden koennen).
static inline int sim_hunter_sippen(const sim_config* cfg){
    if(cfg->rule_hive_mind || cfg->role_shared_nets) return 1;
    int sippen = cfg_hunter_slots(cfg) / (cfg->hunter_sippen_min > 0 ? cfg->hunter_sippen_min : 1);
    if(sippen > SIPPEN_MAX) sippen = SIPPEN_MAX;
    return sippen < 1 ? 1 : sippen;
}

static inline bool sim_is_hunter(const arena* a, int index){
    return index >= 0 && index < a->hunter_slots;
}

static inline bool sim_is_prey(const arena* a, int index){
    return index >= a->hunter_slots && index < a->count_agents;
}

static inline double sim_max_speed(const arena* a, int index){
    return sim_is_hunter(a, index) ? a->cfg.max_speed_hunter : a->cfg.max_speed_prey;
}

// Index des Netzes (brains[], tribe_hp[]), das Agent index benutzt und trainiert.
static inline int sim_brain_slot(const arena* a, int index){
    return a->agent_tribe[index];
}

// Sichtweite: Preys sehen sight_radius weit, Hunter hunter_sight_factor mal so weit.
static inline double sim_sight_radius(const arena* a, int index){
    return sim_is_hunter(a, index) ? a->cfg.sight_radius * a->cfg.hunter_sight_factor : a->cfg.sight_radius;
}

static inline double sim_agility(const arena* a, int index){
    return sim_is_hunter(a, index) ? a->cfg.hunter_agility : a->cfg.prey_agility;
}

// Obergrenze der lebenden Agenten (Teilungs-Deckel): "Max. Agenten" (agent_input_cap), in jedem Modus.
static inline int sim_agent_limit(const arena* a){
    return a->cfg.agent_input_cap < MAX_COUNT_AGENTS ? a->cfg.agent_input_cap : MAX_COUNT_AGENTS;
}

// Groesse der Agenten-Puffer. Im Normalmodus immer das Maximum, damit "Max. Agenten" dort ohne Neustart
// geaendert werden kann; im Everything-Mode legt die Kappe auch die Input-Groesse fest.
static inline int sim_buffer_limit(const arena* a){
    return a->cfg.everything_mode ? sim_agent_limit(a) : MAX_COUNT_AGENTS;
}

// Hoehenkarte: Hoehe 0..1 an (x, y); gx/gy (optional) = Steigung je Welteinheit.
double sim_height(const arena* a, double x, double y, double* gx, double* gy);
// Hoehle, in der (x, y) liegt, sonst -1 (immer -1 ohne Regel).
int sim_cave_of(const arena* a, double x, double y);
// Sieht Agent i Agent j? Abstand d innerhalb der Sichtweite von i, und j steckt nicht in einer Hoehle,
// in der i nicht selbst ist (Hoehlen verbergen in beide Richtungen).
bool sim_can_see(const arena* a, const agent state[], int i, int j, double d);
// Faktor auf die Maximalgeschwindigkeit an einer Position (Hoehenkarte), 1 ohne Regel.
double sim_terrain_speed(const arena* a, double x, double y);

void sim_capture_auto_start(arena* a);
arena* arena_create(const sim_config* cfg);
void arena_destroy(arena* a);
void arena_reset_all(arena* a);   // Netze + Training neu (nach CFG_RESTART-Parametern)
bool arena_alloc_memory_state(arena* a);   // GRU-Zustaende je Agent passend zu layout.memory
void reset_simulation(arena* a);
void simulation_step(arena* a);

double distance_agents(const arena* a, int i, int j);
void fill_input_for_agent_from_state(const arena* a, const agent state[], int index, double input[]);
// Die bis zu 5 Nachbarn, die das Netz des Agenten tatsaechlich als Input bekommt
// (gleiche Auswahl wie fill_input); gibt die Anzahl gefuellter Slots zurueck.
// Feste Nachbar-Slots aus dem Zustand vor dem Step neu zuordnen (am Anfang von simulation_step).
void sim_update_slots(arena* a);
int sim_visible_neighbours(const arena* a, const agent state[], int index, int idx[NN_NEIGHBOURS], double dist[NN_NEIGHBOURS]);

#endif
