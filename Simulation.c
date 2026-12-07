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

bool step_active[MAX_COUNT_AGENTS];
double step_input[MAX_COUNT_AGENTS][NN_INPUT];
double step_mean[MAX_COUNT_AGENTS][NN_OUTPUT];
double step_action[MAX_COUNT_AGENTS][NN_OUTPUT];
double step_reward[MAX_COUNT_AGENTS];
double step_shaping[MAX_COUNT_AGENTS];
double step_next_input[MAX_COUNT_AGENTS][NN_INPUT];
bool step_next_input_valid[MAX_COUNT_AGENTS];
double step_next_mean[MAX_COUNT_AGENTS][NN_OUTPUT];
bool step_next_mean_valid[MAX_COUNT_AGENTS];

static agent previous_agents[MAX_COUNT_AGENTS];
static bool eaten[MAX_COUNT_AGENTS];
static int eating_hunter[MAX_COUNT_AGENTS];
static uint64_t agent_rng[MAX_COUNT_AGENTS];
static double potential[MAX_COUNT_AGENTS];
static double nearest_opponent[MAX_COUNT_AGENTS];
static bool potential_valid;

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

static double closest_approach_in_step(int hunter, int prey){
    double rx = previous_agents[prey].pos[0] - previous_agents[hunter].pos[0];
    double ry = previous_agents[prey].pos[1] - previous_agents[hunter].pos[1];
    double dx = (agents[prey].pos[0] - agents[hunter].pos[0]) - rx;
    double dy = (agents[prey].pos[1] - agents[hunter].pos[1]) - ry;
    double length_sq = dx * dx + dy * dy;
    double t = length_sq > 1e-12 ? clamp(-(rx * dx + ry * dy) / length_sq, 0.0, 1.0) : 1.0;
    double cx = rx + dx * t;
    double cy = ry + dy * t;
    return sqrt(cx * cx + cy * cy);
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
    memset(prey_in_hunter_sight_prev, 0, sizeof(prey_in_hunter_sight_prev));
    memset(hunter_prey_entry_count, 0, sizeof(hunter_prey_entry_count));
    memset(step_next_input_valid, 0, sizeof(step_next_input_valid));
    memset(step_next_mean_valid, 0, sizeof(step_next_mean_valid));
    potential_valid = false;
}

void simulation_step(void){
    memset(eaten, 0, sizeof(eaten));
    memset(step_reward, 0, sizeof(step_reward));
    memset(step_shaping, 0, sizeof(step_shaping));
    for(int i = 0; i < COUNT_AGENTS; i++) nearest_opponent[i] = SIGHT_RADIUS;
    memset(step_active, 0, sizeof(step_active));
    memcpy(previous_agents, agents, sizeof(agent) * COUNT_AGENTS);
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
        step_reward[i] = is_hunter(i) ? -STEP_REWARD : STEP_REWARD;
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
                double d = distance_agents(h, p);
                bool in_sight = d <= SIGHT_RADIUS;
                if(d < nearest_opponent[h]) nearest_opponent[h] = d;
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
            double end_distance = distance_agents(h, i);
            if(end_distance < nearest_opponent[i]) nearest_opponent[i] = end_distance;
            double d = prey_only_mode ? end_distance : closest_approach_in_step(h, i);
            if(d <= best_distance){
                eaten[i] = true;
                eating_hunter[i] = h;
                best_distance = d;
            }
        }
    }

    for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
        if(!eaten[i] || agents[i].tot) continue;
        agents[i].tot = true;
        int h = eating_hunter[i];
        // Anteil der bereits gefangenen Preys (alive_prey noch vor Dekrement): spaete Faenge sind seltener
        double rarity = 1.0 - (double)alive_prey / (double)initial_prey_count;
        bool first_contact = hunter_prey_entry_count[h][i] <= 1;
        int contacts_all = 0;
        for(int j = 0; j < HUNTER_COUNT; j++) contacts_all += hunter_prey_entry_count[j][i];
        int contacts_others = contacts_all - hunter_prey_entry_count[h][i];
        if(contacts_all > ASSIST_CAP) contacts_all = ASSIST_CAP;
        if(contacts_others > ASSIST_CAP) contacts_others = ASSIST_CAP;

        // Hunter: Grundwert + Seltenheitsbonus + Sichtkontakte anderer Hunter + Direktfang beim ersten Sichtkontakt
        step_reward[h] += CATCH_REWARD + RARITY_BONUS * rarity + ASSIST_BONUS * (double)contacts_others
                        + (first_contact ? FIRST_CONTACT_BONUS : 0.0);
        // Prey (umgekehrtes Schema): frueh gefangen und beim ersten Kontakt gefangen kostet mehr, viele Sichtkontakte weniger
        step_reward[i] -= CATCH_REWARD + RARITY_BONUS * (1.0 - rarity) - ASSIST_BONUS * (double)contacts_all
                        + (first_contact ? FIRST_CONTACT_BONUS : 0.0);
        alive_prey--;
    }

    for(int h = 0; h < HUNTER_COUNT; h++){
        if(!step_active[h]) continue;
        double dx = agents[h].pos[0] - previous_agents[h].pos[0];
        double dy = agents[h].pos[1] - previous_agents[h].pos[1];
        step_reward[h] += HUNTER_MOVE_REWARD * sqrt(dx * dx + dy * dy) / (MAX_SPEED_HUNTER * DT);
    }
    } // end if(!prey_only_mode)

    // Potentialbasiertes Shaping: Phi = Naehe zum naechsten sichtbaren Gegner (Hunter +, Prey -).
    // Der Zusatzreward gamma * Phi(neu) - Phi(alt) aendert die optimale Strategie nicht.
    for(int i = 0; i < COUNT_AGENTS; i++){
        double closeness = 1.0 - nearest_opponent[i] / SIGHT_RADIUS;
        double new_potential = is_hunter(i) ? closeness : -closeness;
        if(potential_valid && step_active[i]) step_shaping[i] = SHAPING_REWARD * (RL_GAMMA * new_potential - potential[i]);
        potential[i] = new_potential;
    }
    potential_valid = true;

    for(int i = 0; i < COUNT_AGENTS; i++) agents[i].score += step_reward[i];
}
