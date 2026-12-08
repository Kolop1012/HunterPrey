#ifndef SIMULATION_H
#define SIMULATION_H

#include <stdbool.h>
#include "Config.h"
#include "NeuralLogic.h"

typedef struct agent{
    bool tot; //true wenn gegessen. für hunter agenten immer true
    double pos[2]; //position in der arena
    double normed_direction[2]; //normierter richtungsvektor
    double speed; //geschwindigkeit 0 bis MAX_SPEED
    double vel[2]; //geschwindigkeitsvektor (= normed_direction * speed)
    neural_net* brain; //neurales netz bzw gehirn des agenten

    double score; //Summe aller Rewards der Epoche
    double memory_state[4];
}agent;

extern agent agents[MAX_COUNT_AGENTS];
extern neural_net brains[MAX_COUNT_AGENTS];
extern bool prey_only_mode;
extern int initial_prey_count;
extern int alive_prey;
extern int caught_prey;     // in dieser Epoche gefangene Preys
extern int born_prey;       // in dieser Epoche durch Teilung entstandene Preys
extern int COUNT_AGENTS_BASE; // Agentenzahl zu Epochenbeginn; COUNT_AGENTS waechst waehrend der Epoche durch Teilung
extern int agent_tribe[MAX_COUNT_AGENTS];
extern int agent_lineage[MAX_COUNT_AGENTS];     // Index des urspruenglichen Preys, von dem ein Agent abstammt
extern int lineage_offspring[MAX_COUNT_AGENTS]; // Nachkommen (alle Generationen) je urspruenglichem Prey in dieser Epoche

extern bool step_active[MAX_COUNT_AGENTS];
extern double step_input[MAX_COUNT_AGENTS][NN_INPUT];
extern double step_mean[MAX_COUNT_AGENTS][NN_OUTPUT];
extern double step_action[MAX_COUNT_AGENTS][NN_OUTPUT];
extern double step_reward[MAX_COUNT_AGENTS];
extern double step_shaping[MAX_COUNT_AGENTS];
extern double step_next_input[MAX_COUNT_AGENTS][NN_INPUT];
extern bool step_next_input_valid[MAX_COUNT_AGENTS];
extern double step_next_mean[MAX_COUNT_AGENTS][NN_OUTPUT];
extern bool step_next_mean_valid[MAX_COUNT_AGENTS];

static inline bool is_hunter(int index){
    return index >= 0 && index < HUNTER_COUNT;
}

static inline bool is_prey(int index){
    return index >= HUNTER_COUNT && index < COUNT_AGENTS;
}

static inline double max_speed_for_agent(int index){
    return is_hunter(index) ? MAX_SPEED_HUNTER : MAX_SPEED_PREY;
}

// Anzahl Sippen einer Gruppe mit count Agenten.
static inline int sippen_count(int count){
    int sippen = count / SIPPEN_MIN_AGENTS;
    if(sippen > SIPPEN_MAX) sippen = SIPPEN_MAX;
    return sippen < 1 ? 1 : sippen;
}

// Index des Netzes (brains[], critics[]), das Agent index benutzt und trainiert. Die Agenten einer Gruppe
// verteilen sich zu Epochenbeginn reihum auf die ersten sippen_count() Netze ihrer Gruppe (assign_tribes());
// ein durch Teilung entstandenes Prey erbt die Sippe seines Elters.
static inline int brain_slot(int index){
    return agent_tribe[index];
}

// Sichtweite: Preys sehen SIGHT_RADIUS weit, Hunter HUNTER_SIGHT_FACTOR mal so weit.
static inline double sight_radius_for_agent(int index){
    return is_hunter(index) ? SIGHT_RADIUS * HUNTER_SIGHT_FACTOR : SIGHT_RADIUS;
}

static inline double agility_for_agent(int index){
    return is_hunter(index) ? HUNTER_AGILITY : PREY_AGILITY;
}

double distance_agents(int a, int b);
void fill_input_for_agent_from_state(const agent state[], int index, double input[NN_INPUT]);

void init_agents(void);
void reset_simulation(void);
void simulation_step(void);

#endif
