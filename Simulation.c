#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <omp.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"
#include "Render.h"
#include "Training.h"

agent agents[MAX_COUNT_AGENTS];
neural_net brains[MAX_COUNT_AGENTS];
bool prey_only_mode = false;
int initial_prey_count = 0;
int alive_prey = 0;
int caught_prey = 0;
int born_prey = 0;
int COUNT_AGENTS_BASE = 0;
int agent_tribe[MAX_COUNT_AGENTS];
int agent_lineage[MAX_COUNT_AGENTS];
int lineage_offspring[MAX_COUNT_AGENTS];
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
static int unseen_steps[MAX_COUNT_AGENTS];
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
        agents[i].vel[0] = 0.0;
        agents[i].vel[1] = 0.0;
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

// Sortiert other mit Abstand d in die Slots first..last (aufsteigend nach Abstand) ein.
static void insert_nearest(int nearest[5], double nearest_dist[5], int first, int last, int other, double d){
    for(int k = first; k <= last; k++){
        if(d < nearest_dist[k]){
            for(int s = last; s > k; s--){
                nearest_dist[s] = nearest_dist[s - 1];
                nearest[s] = nearest[s - 1];
            }
            nearest_dist[k] = d;
            nearest[k] = other;
            return;
        }
    }
}

void fill_input_for_agent_from_state(const agent state[], int index, double input[NN_INPUT]){
    for(int i = 0; i < NN_INPUT; i++){
        input[i] = 0.0;
    }

    double sight = sight_radius_for_agent(index);
    int input_index = 0;
    int nearest[5] = {-1, -1, -1, -1, -1};
    double nearest_dist[5] = {1e30, 1e30, 1e30, 1e30, 1e30};

    if(is_hunter(index)){
        // Slots 0-2: 3 nächste Preys
        for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
            if(state[i].tot) continue;
            double d = distance_agents_in_state(state, index, i);
            if(d <= sight) insert_nearest(nearest, nearest_dist, 0, 2, i, d);
        }
        // Slots 3-4: 2 nächste Hunter-Kollegen
        for(int h = 0; h < HUNTER_COUNT; h++){
            if(h == index) continue;
            double d = distance_agents_in_state(state, index, h);
            if(d <= sight) insert_nearest(nearest, nearest_dist, 3, 4, h, d);
        }
    } else {
        // Slots 0-1: 2 nächste Hunter
        for(int h = 0; h < HUNTER_COUNT; h++){
            double d = distance_agents_in_state(state, index, h);
            if(d <= sight) insert_nearest(nearest, nearest_dist, 0, 1, h, d);
        }
        // Slots 2-4: 3 nächste Teammates (nur im Team-Modus)
        if(preys_are_team){
            for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
                if(i == index || state[i].tot) continue;
                double d = distance_agents_in_state(state, index, i);
                if(d <= sight) insert_nearest(nearest, nearest_dist, 2, 4, i, d);
            }
        }
    }

    // Inputs 0-19: 5 Nachbarn × 4 Werte. Naehe-Vektor = Richtung zum Nachbarn × (1 - Abstand / Sichtweite):
    // am Rand des Sichtbereichs 0, genau wie ein leerer Slot. Dazu die Geschwindigkeit des Nachbarn; nur daran ist
    // in einem einzelnen Bild zu erkennen, ob er naeher kommt oder sich entfernt. Bewusst nicht relativ zur eigenen
    // Geschwindigkeit: in der steckt das eigene Explorationsrauschen des letzten Steps, und ueber alle Slots
    // verteilt lernt das Netz damit vor allem, die eigene Bewegung fortzusetzen (geradeaus bis in die Wand).
    double speed_scale = MAX_SPEED_HUNTER > MAX_SPEED_PREY ? MAX_SPEED_HUNTER : MAX_SPEED_PREY;
    for(int k = 0; k < 5; k++){
        int other = nearest[k];
        if(other >= 0){
            double d = nearest_dist[k];
            double closeness = d > 1e-9 ? (1.0 - d / sight) / d : 0.0;
            input[input_index++] = (state[other].pos[0] - state[index].pos[0]) * closeness;
            input[input_index++] = (state[other].pos[1] - state[index].pos[1]) * closeness;
            input[input_index++] = state[other].vel[0] / speed_scale;
            input[input_index++] = state[other].vel[1] / speed_scale;
        } else {
            input_index += 4;
        }
    }

    // Inputs 20-23: Wand-Abstände oben/unten/links/rechts normiert auf die eigene Sichtweite
    input[input_index++] = clamp((BORDER_LENGTH - state[index].pos[1]) / sight, 0.0, 1.0);
    input[input_index++] = clamp(state[index].pos[1]                   / sight, 0.0, 1.0);
    input[input_index++] = clamp(state[index].pos[0]                   / sight, 0.0, 1.0);
    input[input_index++] = clamp((BORDER_LENGTH - state[index].pos[0]) / sight, 0.0, 1.0);
    // Inputs 24-25: eigene Geschwindigkeit (wegen der Traegheit Teil des Zustands)
    input[input_index++] = state[index].vel[0] / max_speed_for_agent(index);
    input[input_index++] = state[index].vel[1] / max_speed_for_agent(index);
    // Inputs 26-29: Memory (wird extern befüllt)
}


static void assign_tribes(void){
    int prey_tribes = sippen_count(COUNT_AGENTS_BASE - HUNTER_COUNT);
    for(int i = 0; i < COUNT_AGENTS_BASE; i++){
        agent_tribe[i] = is_hunter(i) ? i % sippen_count(HUNTER_COUNT) : HUNTER_COUNT + (i - HUNTER_COUNT) % prey_tribes;
    }
}

void init_agents(void){
    COUNT_AGENTS_BASE = COUNT_AGENTS;
    assign_tribes();
    for(int i = 0; i < MAX_COUNT_AGENTS; i++) agent_rng[i] = rng_seed_from_rand();
    for(int i = 0; i < COUNT_AGENTS; i++){
        agents[i].brain = &brains[brain_slot(i)];
        randomize_brain(&brains[i]);
    }
}

void reset_simulation(void){
    COUNT_AGENTS = COUNT_AGENTS_BASE;
    caught_prey = 0;
    born_prey = 0;
    memset(lineage_offspring, 0, sizeof(lineage_offspring));
    for(int i = 0; i < MAX_COUNT_AGENTS; i++) agent_lineage[i] = i;
    reset_agent_positions();
    initial_prey_count = COUNT_AGENTS - HUNTER_COUNT;
    alive_prey = initial_prey_count;
    memset(prey_in_hunter_sight_prev, 0, sizeof(prey_in_hunter_sight_prev));
    memset(hunter_prey_entry_count, 0, sizeof(hunter_prey_entry_count));
    memset(step_next_input_valid, 0, sizeof(step_next_input_valid));
    memset(step_next_mean_valid, 0, sizeof(step_next_mean_valid));
    potential_valid = false;
    memset(unseen_steps, 0, sizeof(unseen_steps));
}

void simulation_step(void){
    memset(eaten, 0, sizeof(eaten));
    memset(step_reward, 0, sizeof(step_reward));
    memset(step_shaping, 0, sizeof(step_shaping));
    for(int i = 0; i < COUNT_AGENTS; i++) nearest_opponent[i] = sight_radius_for_agent(i);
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
        for(int m = 0; m < 4; m++) agents[i].memory_state[m] = clamp(step_action[i][2 + m], -1.0, 1.0);

        // Die Aktion (Ausgaenge 0, 1) ist eine Wunschgeschwindigkeit als Vektor, Laenge 1 = Maximalgeschwindigkeit.
        // Die tatsaechliche Geschwindigkeit naehert sich ihr pro Step um hoechstens AGILITY * Maximalgeschwindigkeit
        // an (Traegheit).
        double max_speed = max_speed_for_agent(i);
        double wish_x = step_action[i][0];
        double wish_y = step_action[i][1];
        double wish_length = sqrt(wish_x * wish_x + wish_y * wish_y);
        if(wish_length > 1.0){
            wish_x /= wish_length;
            wish_y /= wish_length;
        }
        double dvx = wish_x * max_speed - agents[i].vel[0];
        double dvy = wish_y * max_speed - agents[i].vel[1];
        double dv = sqrt(dvx * dvx + dvy * dvy);
        double max_dv = agility_for_agent(i) * max_speed;
        if(dv > max_dv){
            dvx *= max_dv / dv;
            dvy *= max_dv / dv;
        }
        agents[i].vel[0] += dvx;
        agents[i].vel[1] += dvy;

        // An der Wand geht die Geschwindigkeit senkrecht zur Wand verloren.
        // Die verhinderte Strecke kostet WALL_PENALTY: wer mit Kraft in die Wand drueckt, steht, und ohne diese
        // Kosten aendert dort auch das Explorationsrauschen nichts mehr (kein Lernsignal, Agent bleibt kleben).
        double blocked = 0.0;
        for(int axis = 0; axis < 2; axis++){
            double p = agents[i].pos[axis] + agents[i].vel[axis] * DT;
            if(p < BODY_RADIUS || p > BORDER_LENGTH - BODY_RADIUS){
                double free_p = clamp(p, BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
                blocked += fabs(p - free_p);
                p = free_p;
                agents[i].vel[axis] = 0.0;
            }
            agents[i].pos[axis] = p;
        }
        step_reward[i] -= WALL_PENALTY * blocked / (max_speed * DT);
        agents[i].speed = sqrt(agents[i].vel[0] * agents[i].vel[0] + agents[i].vel[1] * agents[i].vel[1]);
        if(agents[i].speed > 1e-9){
            agents[i].normed_direction[0] = agents[i].vel[0] / agents[i].speed;
            agents[i].normed_direction[1] = agents[i].vel[1] / agents[i].speed;
        }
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
                bool in_sight = d <= sight_radius_for_agent(h);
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
        double rarity = (double)caught_prey / (double)(initial_prey_count + born_prey);
        bool first_contact = hunter_prey_entry_count[h][i] <= 1;
        int contacts_others = -hunter_prey_entry_count[h][i];
        for(int j = 0; j < HUNTER_COUNT; j++) contacts_others += hunter_prey_entry_count[j][i];
        if(contacts_others > ASSIST_CAP) contacts_others = ASSIST_CAP;

        // Hunter: Grundwert + Seltenheitsbonus + Sichtkontakte anderer Hunter + Direktfang beim ersten Sichtkontakt
        step_reward[h] += CATCH_REWARD + RARITY_BONUS * rarity + ASSIST_BONUS * (double)contacts_others
                        + (first_contact ? FIRST_CONTACT_BONUS : 0.0);
        // Prey (umgekehrtes Schema): frueh gefangen und beim ersten Kontakt gefangen kostet mehr. Sichtkontakte
        // zaehlen fuer das Prey nicht: sonst lohnt es sich, in den Sichtbereich moeglichst vieler Hunter zu laufen.
        step_reward[i] -= CATCH_REWARD + RARITY_BONUS * (1.0 - rarity) + (first_contact ? FIRST_CONTACT_BONUS : 0.0);
        alive_prey--;
        caught_prey++;
    }

    // Prey, das PREY_SPLIT_STEPS Steps lang von keinem Hunter gesehen wurde, vermehrt sich: ein neuer Agent wird
    // hinten angehaengt (COUNT_AGENTS waechst bis MAX_COUNT_AGENTS, am Epochenende zurueck auf COUNT_AGENTS_BASE).
    // Er entsteht 2 Koerperradien vom Elter entfernt in zufaelliger Richtung und erbt Geschwindigkeit, Gehirn, Sippe
    // und Memory des Elters.
    if(PREY_SPLIT_STEPS > 0 && !prey_only_mode){
        int count_before = COUNT_AGENTS;
        #pragma omp parallel for schedule(static) if(HUNTER_COUNT * COUNT_AGENTS >= OMP_MIN_PAIRS)
        for(int p = HUNTER_COUNT; p < count_before; p++){
            if(agents[p].tot) continue;
            bool seen = false;
            for(int h = 0; h < HUNTER_COUNT && !seen; h++) seen = distance_agents(h, p) <= sight_radius_for_agent(h);
            unseen_steps[p] = seen ? 0 : unseen_steps[p] + 1;
        }
        for(int p = HUNTER_COUNT; p < count_before && COUNT_AGENTS < MAX_COUNT_AGENTS; p++){
            if(agents[p].tot || unseen_steps[p] < PREY_SPLIT_STEPS) continue;
            int child = COUNT_AGENTS++;
            double angle = rand01() * 6.283185307179586;
            agents[child] = agents[p];
            agents[child].score = 0.0;
            agents[child].pos[0] = clamp(agents[p].pos[0] + 2.0 * BODY_RADIUS * cos(angle), BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
            agents[child].pos[1] = clamp(agents[p].pos[1] + 2.0 * BODY_RADIUS * sin(angle), BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
            agent_tribe[child] = agent_tribe[p];
            agent_lineage[child] = agent_lineage[p];
            lineage_offspring[agent_lineage[p]]++;
            agent_frozen[child] = agent_frozen[p];
            step_active[child] = false;
            step_next_input_valid[child] = false;
            step_next_mean_valid[child] = false;
            eaten[child] = false;
            eating_hunter[child] = -1;
            nearest_opponent[child] = sight_radius_for_agent(child);
            potential[child] = potential[p];
            unseen_steps[child] = 0;
            unseen_steps[p] = 0;
            for(int h = 0; h < HUNTER_COUNT; h++){
                prey_in_hunter_sight_prev[h][child] = false;
                hunter_prey_entry_count[h][child] = 0;
            }
            alive_prey++;
            born_prey++;
        }
    }

    } // end if(!prey_only_mode)

    // Potentialbasiertes Shaping: Phi = Naehe zum naechsten sichtbaren Gegner (Hunter +, Prey -).
    // Der Zusatzreward gamma * Phi(neu) - Phi(alt) aendert die optimale Strategie nicht.
    for(int i = 0; i < COUNT_AGENTS; i++){
        double closeness = 1.0 - nearest_opponent[i] / sight_radius_for_agent(i);
        double new_potential = is_hunter(i) ? closeness : -closeness;
        if(potential_valid && step_active[i]) step_shaping[i] = SHAPING_REWARD * (RL_GAMMA * new_potential - potential[i]);
        potential[i] = new_potential;
    }
    potential_valid = true;

    for(int i = 0; i < COUNT_AGENTS; i++) agents[i].score += step_reward[i];
}
