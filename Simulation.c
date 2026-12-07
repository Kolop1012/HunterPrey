#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <omp.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"
#include "Render.h"

agent agents[MAX_COUNT_AGENTS];
neural_net brains[MAX_COUNT_AGENTS];
bool prey_only_mode = false;
int initial_prey_count = 0;
int alive_prey = 0;
static bool prey_in_hunter_sight_prev[MAX_COUNT_AGENTS][MAX_COUNT_AGENTS];
static int  hunter_prey_entry_count[MAX_COUNT_AGENTS][MAX_COUNT_AGENTS];
double hunter_score[MAX_COUNT_AGENTS];

bool step_active[MAX_COUNT_AGENTS];
double step_input[MAX_COUNT_AGENTS][NN_INPUT];
double step_mean[MAX_COUNT_AGENTS][NN_OUTPUT];
double step_action[MAX_COUNT_AGENTS][NN_OUTPUT];
double prey_catch_reward[MAX_COUNT_AGENTS];
double hunter_score_before[MAX_COUNT_AGENTS];
double step_next_input[MAX_COUNT_AGENTS][NN_INPUT];
bool step_next_input_valid[MAX_COUNT_AGENTS];
double step_next_mean[MAX_COUNT_AGENTS][NN_OUTPUT];
bool step_next_mean_valid[MAX_COUNT_AGENTS];

static agent previous_agents[MAX_COUNT_AGENTS];
static bool eaten[MAX_COUNT_AGENTS];
static int eating_hunter[MAX_COUNT_AGENTS];
static uint64_t agent_rng[MAX_COUNT_AGENTS];
static int hunter_catches[MAX_COUNT_AGENTS];
static double hunter_wall_penalty[MAX_COUNT_AGENTS];

static void reset_agent_positions(void){
    for(int i = 0; i < COUNT_AGENTS; i++){
        agents[i].tot = is_hunter(i);
        agents[i].pos[0] = rand_range(0.0, BORDER_LENGTH);
        agents[i].pos[1] = rand_range(0.0, BORDER_LENGTH);
        agents[i].normed_direction[0] = rand_range(-1.0, 1.0);
        agents[i].normed_direction[1] = rand_range(-1.0, 1.0);
        normalize2(agents[i].normed_direction);
        agents[i].speed = 0.0;
        agents[i].score = 0.0;
        for(int m = 0; m < 4; m++) agents[i].memory_state[m] = 0.0;
        agents[i].hof_parent_index = -1;
    }
}

static double distance_agents_in_state(const agent state[], int a, int b){
    double dx = state[a].pos[0] - state[b].pos[0];
    double dy = state[a].pos[1] - state[b].pos[1];
    return sqrt(dx * dx + dy * dy);
}

double distance_agents(int a, int b){
    return distance_agents_in_state(agents, a, b);
}

void fill_input_for_agent_from_state(const agent state[], int index, double input[NN_INPUT]){
    for(int i = 0; i < NN_INPUT; i++){
        input[i] = 0.0;
    }

    int input_index = 0;
    int nearest[5] = {-1, -1, -1, -1, -1};
    double nearest_dist[5] = {1e30, 1e30, 1e30, 1e30, 1e30};

    if(is_hunter(index)){
        // Slots 0-2: 3 nächste Preys
        for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
            if(state[i].tot) continue;
            double d = distance_agents_in_state(state, index, i);
            if(d > SIGHT_RADIUS) continue;
            for(int k = 0; k < 3; k++){
                if(d < nearest_dist[k]){
                    for(int s = 2; s > k; s--){
                        nearest_dist[s] = nearest_dist[s - 1];
                        nearest[s] = nearest[s - 1];
                    }
                    nearest_dist[k] = d;
                    nearest[k] = i;
                    break;
                }
            }
        }
        // Slots 3-4: 2 nächste Hunter-Kollegen
        for(int h = 0; h < HUNTER_COUNT; h++){
            if(h == index) continue;
            double d = distance_agents_in_state(state, index, h);
            if(d > SIGHT_RADIUS) continue;
            for(int k = 3; k < 5; k++){
                if(d < nearest_dist[k]){
                    for(int s = 4; s > k; s--){
                        nearest_dist[s] = nearest_dist[s - 1];
                        nearest[s] = nearest[s - 1];
                    }
                    nearest_dist[k] = d;
                    nearest[k] = h;
                    break;
                }
            }
        }
    } else {
        double nearest_hunter_dist = 1e30;
        int nearest_hunter = -1;
        for(int h = 0; h < HUNTER_COUNT; h++){
            double d = distance_agents_in_state(state, index, h);
            if(d <= SIGHT_RADIUS && d < nearest_hunter_dist){
                nearest_hunter_dist = d;
                nearest_hunter = h;
            }
        }
        nearest[0] = nearest_hunter;
        if(nearest_hunter >= 0) nearest_dist[0] = nearest_hunter_dist;

        if(preys_are_team){
            int team_count = 0;
            for(int i = HUNTER_COUNT; i < COUNT_AGENTS && team_count < 4; i++){
                if(i == index || state[i].tot) continue;
                double d = distance_agents_in_state(state, index, i);
                if(d > SIGHT_RADIUS) continue;
                for(int k = 1; k <= 4; k++){
                    if(d < nearest_dist[k]){
                        for(int s = 4; s > k; s--){
                            nearest_dist[s] = nearest_dist[s - 1];
                            nearest[s] = nearest[s - 1];
                        }
                        nearest_dist[k] = d;
                        nearest[k] = i;
                        team_count++;
                        break;
                    }
                }
            }
        }
    }

    // Inputs 0-19: 5 Nachbarn × 4 Werte (dist, rel_x, rel_y, speed)
    for(int k = 0; k < 5; k++){
        int other = nearest[k];
        if(other >= 0){
            input[input_index++] = clamp(nearest_dist[k] / SIGHT_RADIUS, 0.0, 1.0);
            input[input_index++] = clamp((state[other].pos[0] - state[index].pos[0]) / SIGHT_RADIUS, -1.0, 1.0);
            input[input_index++] = clamp((state[other].pos[1] - state[index].pos[1]) / SIGHT_RADIUS, -1.0, 1.0);
            input[input_index++] = state[other].speed / max_speed_for_agent(other);
        } else {
            input_index += 4;
        }
    }

    // Inputs 20-23: Wand-Abstände oben/unten/links/rechts normiert auf SIGHT_RADIUS
    input[input_index++] = clamp((BORDER_LENGTH - state[index].pos[1]) / SIGHT_RADIUS, 0.0, 1.0);
    input[input_index++] = clamp(state[index].pos[1]                   / SIGHT_RADIUS, 0.0, 1.0);
    input[input_index++] = clamp(state[index].pos[0]                   / SIGHT_RADIUS, 0.0, 1.0);
    input[input_index++] = clamp((BORDER_LENGTH - state[index].pos[0]) / SIGHT_RADIUS, 0.0, 1.0);
    // Inputs 24-27: Memory (wird extern befüllt)
}


void init_agents(void){
    for(int i = 0; i < COUNT_AGENTS; i++){
        agents[i].brain = &brains[i];
        randomize_brain(agents[i].brain);
        agent_rng[i] = rng_seed_from_rand();
    }
}

void reset_simulation(void){
    reset_agent_positions();
    initial_prey_count = COUNT_AGENTS - HUNTER_COUNT;
    alive_prey = initial_prey_count;
    memset(hunter_catches, 0, sizeof(hunter_catches));
    memset(hunter_wall_penalty, 0, sizeof(hunter_wall_penalty));
    memset(prey_in_hunter_sight_prev, 0, sizeof(prey_in_hunter_sight_prev));
    memset(hunter_prey_entry_count, 0, sizeof(hunter_prey_entry_count));
    memset(hunter_score, 0, sizeof(hunter_score));
    memset(step_next_input_valid, 0, sizeof(step_next_input_valid));
    memset(step_next_mean_valid, 0, sizeof(step_next_mean_valid));
}

void simulation_step(int step){
    memset(eaten, 0, sizeof(eaten));
    memset(prey_catch_reward, 0, sizeof(prey_catch_reward));
    memset(step_active, 0, sizeof(step_active));
    memcpy(previous_agents, agents, sizeof(agent) * COUNT_AGENTS);
    memcpy(hunter_score_before, hunter_score, sizeof(double) * COUNT_AGENTS);
    for(int i = 0; i < COUNT_AGENTS; i++){
        eating_hunter[i] = -1;
    }

    #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(COUNT_AGENTS >= OMP_MIN_AGENTS)
    for(int i = 0; i < COUNT_AGENTS; i++){
        if((is_prey(i) && agents[i].tot) || (prey_only_mode && is_hunter(i))){
            step_next_input_valid[i] = false;
            step_next_mean_valid[i] = false;
            continue;
        }

        if(step_next_input_valid[i]){
            memcpy(step_input[i], step_next_input[i], sizeof(double) * NN_INPUT);
            step_next_input_valid[i] = false;
        } else {
            fill_input_for_agent_from_state(previous_agents, i, step_input[i]);
        }
        double noise[NN_OUTPUT];
        rng_normal_fill(&agent_rng[i], noise, NN_OUTPUT, current_action_std);
        for(int m = 0; m < 4; m++) step_input[i][NN_INPUT - 4 + m] = agents[i].memory_state[m];
        if(step_next_mean_valid[i]){
            memcpy(step_mean[i], step_next_mean[i], sizeof(double) * NN_OUTPUT);
            step_next_mean_valid[i] = false;
        } else {
            forward_brain(agents[i].brain, step_input[i], step_mean[i]);
        }
        for(int o = 0; o < NN_OUTPUT; o++) step_action[i][o] = clamp(step_mean[i][o] + noise[o], -1.0, 1.0);
        step_active[i] = true;
        for(int m = 0; m < 4; m++) agents[i].memory_state[m] = clamp(step_action[i][3 + m], -1.0, 1.0);

        double angle = atan2(step_action[i][1], step_action[i][0]);
        agents[i].normed_direction[0] = cos(angle);
        agents[i].normed_direction[1] = sin(angle);
        agents[i].speed = ((step_action[i][2] + 1.0) * 0.5) * max_speed_for_agent(i);

        agents[i].pos[0] += agents[i].normed_direction[0] * agents[i].speed * DT;
        agents[i].pos[1] += agents[i].normed_direction[1] * agents[i].speed * DT;
        agents[i].pos[0] = clamp(agents[i].pos[0], BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
        agents[i].pos[1] = clamp(agents[i].pos[1], BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
    }

    if(prey_only_mode && mouse_left_held && controlled_prey_index >= HUNTER_COUNT && !agents[controlled_prey_index].tot){
        double wx = ((double)(mouse_screen_x - WINDOW_PADDING) / (double)ARENA_SIZE) * BORDER_LENGTH;
        double wy = ((double)(mouse_screen_y - WINDOW_PADDING) / (double)ARENA_SIZE) * BORDER_LENGTH;
        agents[controlled_prey_index].pos[0] = clamp(wx, BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
        agents[controlled_prey_index].pos[1] = clamp(wy, BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
    }

    if(prey_only_mode && mouse_right_held){
        double wx = ((double)(mouse_screen_x - WINDOW_PADDING) / (double)ARENA_SIZE) * BORDER_LENGTH;
        double wy = ((double)(mouse_screen_y - WINDOW_PADDING) / (double)ARENA_SIZE) * BORDER_LENGTH;
        for(int h = 0; h < HUNTER_COUNT; h++){
            agents[h].pos[0] = clamp(wx, BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
            agents[h].pos[1] = clamp(wy, BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
        }
    }

    if(!prey_only_mode){
        #pragma omp parallel for schedule(static) if(HUNTER_COUNT * COUNT_AGENTS >= OMP_MIN_PAIRS)
        for(int h = 0; h < HUNTER_COUNT; h++){
            for(int p = HUNTER_COUNT; p < COUNT_AGENTS; p++){
                if(agents[p].tot) continue;
                bool in_sight = distance_agents(h, p) <= SIGHT_RADIUS;
                if(in_sight && !prey_in_hunter_sight_prev[h][p]){
                    hunter_prey_entry_count[h][p]++;
                }
                prey_in_hunter_sight_prev[h][p] = in_sight;
            }
        }
    }

    if(!prey_only_mode || mouse_right_held){
    #pragma omp parallel for schedule(static) if(HUNTER_COUNT * COUNT_AGENTS >= OMP_MIN_PAIRS)
    for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
        if(agents[i].tot) continue;
        double best_distance = EAT_TOLERANCE;
        for(int h = 0; h < HUNTER_COUNT; h++){
            double d = distance_agents(h, i);
            if(d <= best_distance){
                eaten[i] = true;
                eating_hunter[i] = h;
                best_distance = d;
            }
        }
    }

    for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
        if(eaten[i] && !agents[i].tot){
            agents[i].tot = true;
            agents[i].score = (double)step * DT;
            if(eating_hunter[i] >= 0){
                int h = eating_hunter[i];
                hunter_catches[h]++;
                // Regel 1: Seltenheitsbonus (alive_prey noch vor Dekrement)
                hunter_score[h] += (1.0 / (double)alive_prey) * (double)initial_prey_count;
                // Regel 2: Bonus für Sichtkontakte anderer Jäger mit dieser Beute
                for(int j = 0; j < HUNTER_COUNT; j++){
                    if(j != h) hunter_score[h] += (double)hunter_prey_entry_count[j][i];
                }
                // Regel 3: Erstkontakt-Direktfang-Bonus
                if(hunter_prey_entry_count[h][i] == 1){
                    hunter_score[h] += (double)initial_prey_count;
                }
            }
            // Prey-Penalties (umgekehrtes Schema)
            double penalty = 0.0;
            // Regel 1: -alive_prey (früh gefangen = viele übrig = große Strafe)
            penalty -= (double)alive_prey;
            // Regel 2: +Gesamtsichtkontakte aller Jäger (viele Sichter = kleinere Strafe)
            for(int j = 0; j < HUNTER_COUNT; j++){
                penalty += (double)hunter_prey_entry_count[j][i];
            }
            // Regel 3: -initial_prey_count wenn Fänger direkt beim ersten Sichtkontakt fing
            if(eating_hunter[i] >= 0 && hunter_prey_entry_count[eating_hunter[i]][i] == 1){
                penalty -= (double)initial_prey_count;
            }
            prey_catch_reward[i] = penalty;
            agents[i].score = penalty;
            alive_prey--;
        }
    }

    for(int h = 0; h < HUNTER_COUNT; h++){
        double hunter_left = agents[h].pos[0];
        double hunter_right = BORDER_LENGTH - agents[h].pos[0];
        double hunter_bottom = agents[h].pos[1];
        double hunter_top = BORDER_LENGTH - agents[h].pos[1];
        double hunter_wall_dist = hunter_left;
        if(hunter_right < hunter_wall_dist) hunter_wall_dist = hunter_right;
        if(hunter_bottom < hunter_wall_dist) hunter_wall_dist = hunter_bottom;
        if(hunter_top < hunter_wall_dist) hunter_wall_dist = hunter_top;
        if(hunter_wall_dist <= BODY_RADIUS){
            hunter_wall_penalty[h] += DT*5.0;
        }
    }
    } // end if(!prey_only_mode)
}

void finish_simulation(int step){
    double time = (double)step * DT;
    if(time <= 0.0) time = DT;
    for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
        if(!agents[i].tot) agents[i].score = time;
    }
}
