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
    neural_net* brain; //neurales netz bzw gehirn des agenten

    double score;
    double memory_state[4];
    int hof_parent_index;
}agent;

extern agent agents[MAX_COUNT_AGENTS];
extern neural_net brains[MAX_COUNT_AGENTS];
extern bool prey_only_mode;
extern int initial_prey_count;
extern int alive_prey;
extern double hunter_score[MAX_COUNT_AGENTS];

extern bool step_active[MAX_COUNT_AGENTS];
extern double step_input[MAX_COUNT_AGENTS][NN_INPUT];
extern double step_mean[MAX_COUNT_AGENTS][NN_OUTPUT];
extern double step_action[MAX_COUNT_AGENTS][NN_OUTPUT];
extern double prey_catch_reward[MAX_COUNT_AGENTS];
extern double hunter_score_before[MAX_COUNT_AGENTS];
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

double distance_agents(int a, int b);
void fill_input_for_agent_from_state(const agent state[], int index, double input[NN_INPUT]);

void init_agents(void);
void reset_simulation(void);
void simulation_step(int step);
void finish_simulation(int step);

#endif
