#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <omp.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"
#include "Movement.h"
#include "Training.h"

// O(n^2)-Sichtmatrizen liegen auf dem Heap, indexiert [hunter * MAX_COUNT_AGENTS + prey].
static inline int pair_index(int hunter, int prey){
    return hunter * MAX_COUNT_AGENTS + prey;
}

static void reset_agent_positions(arena* a){
    for(int i = 0; i < a->count_agents; i++){
        // Hunter-Plaetze ueber der Start-Anzahl bleiben leer (tot), bis ein Hunter sich teilt.
        a->agents[i].tot = sim_is_hunter(a, i) && i >= a->cfg.hunter_count;
        a->agents[i].pos[0] = rand_range(0.0, a->cfg.border_length);
        a->agents[i].pos[1] = rand_range(0.0, a->cfg.border_length);
        a->agents[i].normed_direction[0] = rand_range(-1.0, 1.0);
        a->agents[i].normed_direction[1] = rand_range(-1.0, 1.0);
        normalize2(a->agents[i].normed_direction);
        a->agents[i].speed = 0.0;
        a->agents[i].vel[0] = 0.0;
        a->agents[i].vel[1] = 0.0;
        a->agents[i].score = 0.0;
        a->agents[i].energy = 1.0;
    }
}

// ===== Regeln: Gelaende =====

// Neues Gelaende fuer die Epoche: weiche Huegel (Hoehenkarte) und Hoehlen, beide zufaellig.
static void generate_terrain(arena* a){
    double L = a->cfg.border_length;
    a->hill_count = a->cfg.rule_height_map ? a->cfg.hill_count : 0;
    for(int k = 0; k < a->hill_count; k++){
        a->hill_pos[k][0] = rand_range(0.0, L);
        a->hill_pos[k][1] = rand_range(0.0, L);
        a->hill_sigma[k] = rand_range(0.07, 0.18) * L;
        a->hill_amp[k] = rand_range(0.5, 1.0);
    }
    a->cave_count = a->cfg.rule_cave ? a->cfg.cave_count : 0;
    for(int k = 0; k < a->cave_count; k++){
        double r = a->cfg.cave_radius * L * rand_range(0.7, 1.3);
        a->cave_radius[k] = r;
        a->cave_pos[k][0] = rand_range(r, L - r);
        a->cave_pos[k][1] = rand_range(r, L - r);
    }
    a->terrain_version++;
}

double sim_height(const arena* a, double x, double y, double* gx, double* gy){
    double h = 0.0, dx_sum = 0.0, dy_sum = 0.0;
    for(int k = 0; k < a->hill_count; k++){
        double dx = x - a->hill_pos[k][0];
        double dy = y - a->hill_pos[k][1];
        double s2 = a->hill_sigma[k] * a->hill_sigma[k];
        double v = a->hill_amp[k] * exp(-(dx * dx + dy * dy) / (2.0 * s2));
        h += v;
        dx_sum -= v * dx / s2;
        dy_sum -= v * dy / s2;
    }
    if(h > 1.0){
        // Ueber 1 abgeschnitten (Plateau): dort ist das Gelaende flach.
        h = 1.0;
        dx_sum = dy_sum = 0.0;
    }
    if(gx != NULL) *gx = dx_sum;
    if(gy != NULL) *gy = dy_sum;
    return h;
}

double sim_terrain_speed(const arena* a, double x, double y){
    if(!a->cfg.rule_height_map) return 1.0;
    return 1.0 - a->cfg.hill_slowdown * sim_height(a, x, y, NULL, NULL);
}

int sim_cave_of(const arena* a, double x, double y){
    for(int k = 0; k < a->cave_count; k++){
        double dx = x - a->cave_pos[k][0];
        double dy = y - a->cave_pos[k][1];
        if(dx * dx + dy * dy <= a->cave_radius[k] * a->cave_radius[k]) return k;
    }
    return -1;
}

// j ist fuer i durch eine Hoehle verdeckt: j steckt in einer Hoehle, i nicht in derselben.
static bool cave_hidden(const arena* a, const agent state[], int i, int j){
    if(a->cave_count == 0) return false;
    int cj = sim_cave_of(a, state[j].pos[0], state[j].pos[1]);
    if(cj < 0) return false;
    return sim_cave_of(a, state[i].pos[0], state[i].pos[1]) != cj;
}

bool sim_can_see(const arena* a, const agent state[], int i, int j, double d){
    return d <= sim_sight_radius(a, i) && !cave_hidden(a, state, i, j);
}

static double distance_agents_in_state(const agent state[], int a_idx, int b_idx){
    double dx = state[a_idx].pos[0] - state[b_idx].pos[0];
    double dy = state[a_idx].pos[1] - state[b_idx].pos[1];
    return sqrt(dx * dx + dy * dy);
}

double distance_agents(const arena* a, int i, int j){
    return distance_agents_in_state(a->agents, i, j);
}

static double closest_approach_in_step(const arena* a, int hunter, int prey){
    double rx = a->previous_agents[prey].pos[0] - a->previous_agents[hunter].pos[0];
    double ry = a->previous_agents[prey].pos[1] - a->previous_agents[hunter].pos[1];
    double dx = (a->agents[prey].pos[0] - a->agents[hunter].pos[0]) - rx;
    double dy = (a->agents[prey].pos[1] - a->agents[hunter].pos[1]) - ry;
    double length_sq = dx * dx + dy * dy;
    double t = length_sq > 1e-12 ? clamp(-(rx * dx + ry * dy) / length_sq, 0.0, 1.0) : 1.0;
    double cx = rx + dx * t;
    double cy = ry + dy * t;
    return sqrt(cx * cx + cy * cy);
}

// Sortiert other mit Abstand d in die Slots first..last (aufsteigend nach Abstand) ein.
static void insert_nearest(int nearest[], double nearest_dist[], int first, int last, int other, double d){
    if(d >= nearest_dist[last]) return;
    int k = last;
    while(k > first && nearest_dist[k - 1] > d){
        nearest_dist[k] = nearest_dist[k - 1];
        nearest[k] = nearest[k - 1];
        k--;
    }
    nearest_dist[k] = d;
    nearest[k] = other;
}

// Slot-Bereiche je Kategorie: Hunter sehen Preys in 0..26 und Kollegen in 27..31,
// Preys sehen Hunter in 0..4 und Teammates in 5..31. Innerhalb eines Bereichs nach Abstand sortiert.
static void slot_ranges(const arena* a, int index, int ranges[2][2]){
    if(sim_is_hunter(a, index)){
        ranges[0][0] = 0; ranges[0][1] = NN_NEIGHBOURS - NN_SLOT_HUNTERS - 1;            // Preys
        ranges[1][0] = NN_NEIGHBOURS - NN_SLOT_HUNTERS; ranges[1][1] = NN_NEIGHBOURS - 1; // Kollegen
    } else {
        ranges[0][0] = 0; ranges[0][1] = NN_SLOT_HUNTERS - 1;                              // Hunter
        ranges[1][0] = NN_SLOT_HUNTERS; ranges[1][1] = NN_NEIGHBOURS - 1;                  // Teammates
    }
}

// Die sichtbaren Nachbarn, die das Netz sehen soll, je Kategorie die naechsten.
static void nearest_visible(const arena* a, const agent state[], int index, int idx[NN_NEIGHBOURS], double dist[NN_NEIGHBOURS]){
    double sight = sim_sight_radius(a, index);
    for(int k = 0; k < NN_NEIGHBOURS; k++){
        idx[k] = -1;
        dist[k] = 1e30;
    }
    int r[2][2];
    slot_ranges(a, index, r);
    bool hunter = sim_is_hunter(a, index);
    // Hunter in ihren Bereich (bei Huntern: Bereich 1, bei Preys: Bereich 0)
    int hr = hunter ? 1 : 0;
    for(int h = 0; h < a->hunter_slots; h++){
        if(h == index || state[h].tot) continue;
        double d = distance_agents_in_state(state, index, h);
        if(d <= sight && !cave_hidden(a, state, index, h)) insert_nearest(idx, dist, r[hr][0], r[hr][1], h, d);
    }
    // Preys in den anderen Bereich
    int pr = 1 - hr;
    for(int i = a->hunter_slots; i < a->count_agents; i++){
        if(i == index || state[i].tot) continue;
        double d = distance_agents_in_state(state, index, i);
        if(d <= sight && !cave_hidden(a, state, index, i)) insert_nearest(idx, dist, r[pr][0], r[pr][1], i, d);
    }
}

// Mit sticky_slots behaelt ein Nachbar, der ausgewaehlt bleibt, seinen Slot; Neue fuellen freie Slots ihrer
// Kategorie (naechster zuerst). Ohne: Slots einfach nach Abstand (Standard, hat sich im Test besser bewaehrt).
static void update_slots(arena* a, const agent state[], int index){
    int pick[NN_NEIGHBOURS];
    double pick_dist[NN_NEIGHBOURS];
    nearest_visible(a, state, index, pick, pick_dist);
    int* slot = a->slot_agent[index];
    if(!a->cfg.sticky_slots){
        for(int k = 0; k < NN_NEIGHBOURS; k++) slot[k] = pick[k];
        return;
    }
    int ranges[2][2];
    slot_ranges(a, index, ranges);
    for(int c = 0; c < 2; c++){
        int first = ranges[c][0], last = ranges[c][1];
        int next[NN_NEIGHBOURS];
        bool used[NN_NEIGHBOURS] = {false};
        for(int k = first; k <= last; k++){
            next[k] = -1;
            for(int q = first; q <= last; q++){
                if(!used[q] && pick[q] >= 0 && pick[q] == slot[k]){
                    next[k] = slot[k];
                    used[q] = true;
                    break;
                }
            }
        }
        for(int q = first; q <= last; q++){
            if(used[q] || pick[q] < 0) continue;
            for(int k = first; k <= last; k++){
                if(next[k] < 0){
                    next[k] = pick[q];
                    break;
                }
            }
        }
        for(int k = first; k <= last; k++) slot[k] = next[k];
    }
}

void sim_update_slots(arena* a){
    if(a->cfg.everything_mode) return;
    #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(a->count_agents >= OMP_MIN_AGENTS)
    for(int i = 0; i < a->count_agents; i++){
        if(a->previous_agents[i].tot) continue;
        update_slots(a, a->previous_agents, i);
    }
}

int sim_visible_neighbours(const arena* a, const agent state[], int index, int idx[NN_NEIGHBOURS], double dist[NN_NEIGHBOURS]){
    int count = 0;
    for(int k = 0; k < NN_NEIGHBOURS; k++){
        int o = a->slot_agent[index][k];
        if(o >= 0 && o < a->count_agents && !state[o].tot){
            idx[k] = o;
            dist[k] = distance_agents_in_state(state, index, o);
            count++;
        } else {
            idx[k] = -1;
            dist[k] = 1e30;
        }
    }
    return count;
}

// Beobachtung eines Agenten (cfg_agent_obs Werte ab input[0]; input muss genullt sein).
static void fill_obs(const arena* a, const agent state[], int index, double input[]){

    double sight = sim_sight_radius(a, index);
    int input_index = 0;
    double speed_scale = a->cfg.max_speed_hunter > a->cfg.max_speed_prey ? a->cfg.max_speed_hunter : a->cfg.max_speed_prey;

    if(a->cfg.everything_mode){
        // Everything-Mode: fester Slot je Agenten-Index (Hunter 0..hunter_count-1, Preys danach),
        // dieselben 4 Werte pro Agent. Keine Sichtgrenze: die Naehe wird auf die Arena-Diagonale
        // normiert, tote/eigene/noch nicht geborene Slots bleiben 0.
        double range = a->cfg.border_length * 1.4142135623730951;
        for(int o = 0; o < a->count_agents && o < a->cfg.agent_input_cap; o++){
            if(o == index || state[o].tot || cave_hidden(a, state, index, o)) continue;
            double dx = state[o].pos[0] - state[index].pos[0];
            double dy = state[o].pos[1] - state[index].pos[1];
            double d = sqrt(dx * dx + dy * dy);
            double closeness = d > 1e-9 ? (1.0 - d / range) / d : 0.0;
            input[o * 4]     = dx * closeness;
            input[o * 4 + 1] = dy * closeness;
            input[o * 4 + 2] = state[o].vel[0] / speed_scale;
            input[o * 4 + 3] = state[o].vel[1] / speed_scale;
        }
        input_index = a->cfg.agent_input_cap * 4;
    } else {
    int nearest[NN_NEIGHBOURS];
    double nearest_dist[NN_NEIGHBOURS];
    sim_visible_neighbours(a, state, index, nearest, nearest_dist);

    // NN_NEIGHBOURS Nachbarn x 4 Werte. Naehe-Vektor = Richtung zum Nachbarn x (1 - Abstand / Sichtweite):
    // am Rand des Sichtbereichs 0, genau wie ein leerer Slot. Dazu die Geschwindigkeit des Nachbarn; nur daran ist
    // in einem einzelnen Bild zu erkennen, ob er naeher kommt oder sich entfernt. Bewusst nicht relativ zur eigenen
    // Geschwindigkeit: in der steckt das eigene Explorationsrauschen des letzten Steps, und ueber alle Slots
    // verteilt lernt das Netz damit vor allem, die eigene Bewegung fortzusetzen (geradeaus bis in die Wand).
    for(int k = 0; k < NN_NEIGHBOURS; k++){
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
    }

    // Wand-Abstaende oben/unten/links/rechts normiert auf die eigene Sichtweite
    input[input_index++] = clamp((a->cfg.border_length - state[index].pos[1]) / sight, 0.0, 1.0);
    input[input_index++] = clamp(state[index].pos[1]                            / sight, 0.0, 1.0);
    input[input_index++] = clamp(state[index].pos[0]                            / sight, 0.0, 1.0);
    input[input_index++] = clamp((a->cfg.border_length - state[index].pos[0]) / sight, 0.0, 1.0);
    // eigene Geschwindigkeit (wegen der Traegheit Teil des Zustands)
    input[input_index++] = state[index].vel[0] / sim_max_speed(a, index);
    input[input_index++] = state[index].vel[1] / sim_max_speed(a, index);
    // Ein Gedaechtnis steht nicht mehr im Input: es steckt im GRU-Zustand des Netzes (a->agent_h).

    // Regel-Inputs
    if(a->cfg.rule_energy){
        input[input_index++] = sim_is_hunter(a, index) ? state[index].energy : 0.0;
    }
    if(a->cfg.rule_height_map){
        double gx, gy;
        double h = sim_height(a, state[index].pos[0], state[index].pos[1], &gx, &gy);
        double slope_scale = 0.1 * a->cfg.border_length;   // typische Huegelbreite -> Steigung etwa 0..1
        input[input_index++] = h;
        input[input_index++] = clamp(gx * slope_scale, -1.0, 1.0);
        input[input_index++] = clamp(gy * slope_scale, -1.0, 1.0);
    }
    if(a->cfg.rule_cave){
        int inside = sim_cave_of(a, state[index].pos[0], state[index].pos[1]);
        input[input_index++] = inside >= 0 ? 1.0 : 0.0;
        // Naehe-Vektor zum Mittelpunkt der naechsten Hoehle (wie bei Nachbarn: 0 ausserhalb der Sichtweite)
        double best = 1e30, bx = 0.0, by = 0.0;
        for(int k = 0; k < a->cave_count; k++){
            double dx = a->cave_pos[k][0] - state[index].pos[0];
            double dy = a->cave_pos[k][1] - state[index].pos[1];
            double d = sqrt(dx * dx + dy * dy);
            if(d < best){ best = d; bx = dx; by = dy; }
        }
        double closeness = best <= sight && best > 1e-9 ? (1.0 - best / sight) / best : 0.0;
        input[input_index++] = bx * closeness;
        input[input_index++] = by * closeness;
    }
}

void fill_input_for_agent_from_state(const arena* a, const agent state[], int index, double input[]){
    for(int i = 0; i < a->layout.input; i++){
        input[i] = 0.0;
    }
    fill_obs(a, state, index, input);
    // Hive-Mind: das gemeinsame Hunter-Netz bekommt zusaetzlich die Beobachtungen aller anderen Hunter
    // (in Index-Reihenfolge) samt ihrer Position relativ zum handelnden Hunter.
    if(a->cfg.rule_hive_mind && sim_is_hunter(a, index)){
        int obs = cfg_agent_obs(&a->cfg);
        int offset = obs;
        for(int h = 0; h < a->hunter_slots; h++){
            if(h == index) continue;
            if(offset + obs + HIVE_INPUT_EXTRA > a->layout.input) break;
            if(state[h].tot){   // toter Platz: Eingaenge bleiben 0
                offset += obs + HIVE_INPUT_EXTRA;
                continue;
            }
            fill_obs(a, state, h, input + offset);
            input[offset + obs]     = (state[h].pos[0] - state[index].pos[0]) / a->cfg.border_length;
            input[offset + obs + 1] = (state[h].pos[1] - state[index].pos[1]) / a->cfg.border_length;
            offset += obs + HIVE_INPUT_EXTRA;
        }
    }
}


static void assign_tribes(arena* a){
    int prey_tribes = sim_sippen_count(&a->cfg, a->count_agents_base - a->hunter_slots);
    for(int i = 0; i < a->count_agents_base; i++){
        a->agent_tribe[i] = sim_is_hunter(a, i)
            ? i % sim_hunter_sippen(&a->cfg)
            : SIPPEN_MAX + (i - a->hunter_slots) % prey_tribes;
    }
}

void arena_init_agents(arena* a){
    // Feste Hunter-Plaetze, danach die Preys (count_agents - hunter_count Stueck)
    a->hunter_slots = cfg_hunter_slots(&a->cfg);
    a->count_agents_base = a->hunter_slots + (a->cfg.count_agents - a->cfg.hunter_count);
    if(a->count_agents_base > a->max_live_agents) a->count_agents_base = a->max_live_agents;
    a->count_agents = a->count_agents_base;
    assign_tribes(a);
    for(int i = 0; i < MAX_COUNT_AGENTS; i++) a->agent_rng[i] = rng_seed_from_rand();
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        randomize_brain(&a->brains[s], a->cfg.output_init_scale);
        randomize_brain(&a->critics[s], a->cfg.output_init_scale);
    }
    for(int i = 0; i < a->count_agents; i++){
        a->agents[i].brain = &a->brains[sim_brain_slot(a, i)];
    }
}

void reset_simulation(arena* a){
    a->count_agents = a->count_agents_base;
    a->caught_prey = 0;
    a->born_prey = 0;
    memset(a->lineage_offspring, 0, sizeof(a->lineage_offspring));
    for(int i = 0; i < MAX_COUNT_AGENTS; i++) a->agent_lineage[i] = i;
    generate_terrain(a);
    reset_agent_positions(a);
    a->initial_prey_count = a->count_agents - a->hunter_slots;
    a->alive_hunters = a->cfg.hunter_count < a->hunter_slots ? a->cfg.hunter_count : a->hunter_slots;
    a->born_hunters = a->starved_hunters = 0;
    memset(a->hunger, 0, sizeof(a->hunger));
    memset(a->hunter_catches, 0, sizeof(a->hunter_catches));
    memset(a->life_steps, 0, sizeof(a->life_steps));
    a->alive_prey = a->initial_prey_count;
    memset(a->prey_in_hunter_sight_prev, 0, sizeof(bool) * MAX_COUNT_AGENTS * MAX_COUNT_AGENTS);
    memset(a->hunter_prey_entry_count, 0, sizeof(int) * MAX_COUNT_AGENTS * MAX_COUNT_AGENTS);
    memset(a->agent_h, 0, sizeof(double) * (size_t)a->max_live_agents * (size_t)a->h_stride);
    memset(a->critic_h, 0, sizeof(double) * (size_t)a->max_live_agents * (size_t)a->critic_layout.memory);
    memset(a->hist_first, 0, sizeof(a->hist_first));
    memset(a->hist_next, 0, sizeof(a->hist_next));
    a->potential_valid = false;
    memset(a->act_timer, 0, sizeof(a->act_timer));
    memset(a->has_decision, 0, sizeof(a->has_decision));
    memset(a->acc_reward, 0, sizeof(a->acc_reward));
    a->role_samples[0] = a->role_samples[1] = 0;
    memset(a->unseen_steps, 0, sizeof(a->unseen_steps));
    memset(a->slot_agent, 0xff, sizeof(a->slot_agent));   // -1 = leer
}

// Feste Vergleichsgegner (nur fuer Benchmarks): Hunter laufen auf das naechste sichtbare Prey zu, Preys vom
// naechsten sichtbaren Hunter weg (mit Abstossung von den Waenden); ohne Sichtkontakt geradeaus weiter.
static void scripted_action(const arena* a, int i, double mean[], double action[]){
    const agent* s = a->previous_agents;
    bool hunter = sim_is_hunter(a, i);
    int first = hunter ? a->hunter_slots : 0;
    int last = hunter ? a->count_agents : a->hunter_slots;
    int best = -1;
    double bd = 1e30;
    for(int j = first; j < last; j++){
        if(s[j].tot) continue;
        double d = distance_agents_in_state(s, i, j);
        if(d < bd && sim_can_see(a, s, i, j, d)){ bd = d; best = j; }
    }
    double wx = s[i].normed_direction[0], wy = s[i].normed_direction[1];
    if(best >= 0 && bd > 1e-9){
        double dx = (s[best].pos[0] - s[i].pos[0]) / bd;
        double dy = (s[best].pos[1] - s[i].pos[1]) / bd;
        wx = hunter ? dx : -dx;
        wy = hunter ? dy : -dy;
    }
    // Wand-Abstossung (innerhalb von 15 % der Arena)
    double L = a->cfg.border_length, margin = 0.15 * L;
    if(s[i].pos[0] < margin) wx += (margin - s[i].pos[0]) / margin;
    if(s[i].pos[0] > L - margin) wx -= (s[i].pos[0] - (L - margin)) / margin;
    if(s[i].pos[1] < margin) wy += (margin - s[i].pos[1]) / margin;
    if(s[i].pos[1] > L - margin) wy -= (s[i].pos[1] - (L - margin)) / margin;
    double l = sqrt(wx * wx + wy * wy);
    if(l > 1e-9){ wx /= l; wy /= l; }
    mean[0] = action[0] = wx;
    mean[1] = action[1] = wy;
}

// Hunter: wer hunter_starve_factor x prey_split_steps Steps nichts gefangen hat, verhungert (Strafe, terminal).
// Wer hunter_birth_catches mal gefangen hat, teilt sich in einen freien Hunter-Platz (dessen Verlauf trainiert ist).
// Der Platz gehoert zu einer festen Sippe: lebt dort sonst niemand, bekommt die Sippe eine mutierte Kopie des
// Eltern-Netzes (samt Adam, Critic und Hyperparametern) - das Kind lernt so on-policy mit seinem eigenen Gehirn.
// Lebt dort noch ein Hunter, teilt das Kind dessen Netz (ohne Mutation, sonst aenderte es den anderen mit).
static void hunters_starve_and_breed(arena* a){
    int limit = a->starve_limit;
    for(int h = 0; h < a->hunter_slots; h++){
        if(a->agents[h].tot) continue;
        a->hunger[h]++;
        if(limit > 0 && a->hunger[h] > limit){
            a->agents[h].tot = true;
            a->step_reward[h] -= a->cfg.hunter_starve_penalty;
            a->alive_hunters--;
            a->starved_hunters++;
        }
    }
    if(a->cfg.hunter_birth_catches <= 0) return;
    for(int h = 0; h < a->hunter_slots; h++){
        if(a->agents[h].tot || a->hunter_catches[h] < a->cfg.hunter_birth_catches) continue;
        int child = -1;
        for(int c = 0; c < a->hunter_slots; c++){
            if(a->agents[c].tot && (a->hist_capacity == 0 || a->hist_first[c] == a->hist_next[c])){
                child = c;
                break;
            }
        }
        if(child < 0) continue;   // kein freier Platz: teilt sich, sobald einer frei wird
        a->hunter_catches[h] = 0;
        double angle = rand_range(0.0, 2.0 * M_PI);
        a->agents[child] = a->agents[h];
        a->agents[child].pos[0] = clamp(a->agents[h].pos[0] + 2.0 * a->cfg.body_radius * cos(angle), 0.0, a->cfg.border_length);
        a->agents[child].pos[1] = clamp(a->agents[h].pos[1] + 2.0 * a->cfg.body_radius * sin(angle), 0.0, a->cfg.border_length);
        a->agents[child].tot = false;
        a->agents[child].score = 0.0;
        int ps = sim_brain_slot(a, h), cs = a->agent_tribe[child];
        if(a->agent_frozen[h]){
            a->agent_frozen[child] = true;   // Gegner aus Hall of Fame / Anker: gleiches eingefrorenes Netz
            a->agent_action_std[child] = a->agent_action_std[h];
        } else {
            bool tribe_used = false;
            for(int o = 0; o < a->hunter_slots; o++){
                if(o != child && !a->agents[o].tot && a->agent_tribe[o] == cs) tribe_used = true;
            }
            if(cs != ps && !tribe_used){
                copy_brain(&a->brains[cs], &a->brains[ps]);
                mutate_brain(&a->brains[cs], a->tribe_hp[ps].mutation_strength);
                adam_copy(&a->actor_adam[cs], &a->actor_adam[ps]);
                copy_brain(&a->critics[cs], &a->critics[ps]);
                adam_copy(&a->critic_adam[cs], &a->critic_adam[ps]);
                a->critic_mu[cs] = a->critic_mu[ps];
                a->critic_nu[cs] = a->critic_nu[ps];
                a->tribe_hp[cs] = a->tribe_hp[ps];
            }
            a->agents[child].brain = &a->brains[cs];
            a->agent_frozen[child] = false;
            a->agent_action_std[child] = a->tribe_hp[cs].action_std;
        }
        memcpy(a->agent_h + (size_t)child * (size_t)a->h_stride, a->agent_h + (size_t)h * (size_t)a->h_stride, sizeof(double) * (size_t)a->h_stride);
        memcpy(a->critic_h + (size_t)child * a->critic_layout.memory, a->critic_h + (size_t)h * a->critic_layout.memory,
               sizeof(double) * (size_t)a->critic_layout.memory);
        a->advantage_scale[child] = a->advantage_scale[h];
        a->hunger[child] = 0;
        a->hunter_catches[child] = 0;
        a->hist_first[child] = a->hist_next[child] = 0;
        a->act_timer[child] = 0;
        a->has_decision[child] = false;
        a->acc_reward[child] = 0.0;
        a->step_active[child] = false;
        a->nearest_opponent[child] = sim_sight_radius(a, child);
        a->potential[child] = a->potential[h];
        for(int k = 0; k < NN_NEIGHBOURS; k++) a->slot_agent[child][k] = -1;
        for(int p = a->hunter_slots; p < MAX_COUNT_AGENTS; p++){
            a->prey_in_hunter_sight_prev[pair_index(child, p)] = false;
            a->hunter_prey_entry_count[pair_index(child, p)] = 0;
        }
        a->alive_hunters++;
        a->born_hunters++;
    }
}

void simulation_step(arena* a){
    memset(a->eaten, 0, sizeof(a->eaten));
    memset(a->step_reward, 0, sizeof(a->step_reward));
    memset(a->step_shaping, 0, sizeof(a->step_shaping));
    for(int i = 0; i < a->count_agents; i++) a->nearest_opponent[i] = sim_sight_radius(a, i);
    memset(a->step_active, 0, sizeof(a->step_active));
    memcpy(a->previous_agents, a->agents, sizeof(agent) * (size_t)a->count_agents);
    if(a->cfg.rule_energy){
        #pragma omp parallel for schedule(static) if(a->count_agents >= OMP_MIN_AGENTS)
        for(int i = 0; i < a->count_agents; i++){
            agent* p = &a->previous_agents[i];
            if(p->tot) continue;
            double full_speed = sim_max_speed(a, i) * sim_terrain_speed(a, p->pos[0], p->pos[1]);
            if(sim_is_hunter(a, i)) full_speed *= a->cfg.energy_dash_factor;
            limit_velocity(p->vel, full_speed * energy_fraction(p->energy, 1.0));
            p->speed = sqrt(p->vel[0] * p->vel[0] + p->vel[1] * p->vel[1]);
        }
    }
    for(int i = 0; i < a->count_agents; i++){
        a->eating_hunter[i] = -1;
    }
    sim_update_slots(a);

    #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(a->count_agents >= OMP_MIN_AGENTS)
    for(int i = 0; i < a->count_agents; i++){
        if(a->agents[i].tot) continue;

        double* step_in = a->step_input + (size_t)i * (size_t)a->layout.input;
        if(a->act_timer[i] <= 0){
        a->act_timer[i] = a->cfg.action_repeat;
        a->has_decision[i] = true;
        fill_input_for_agent_from_state(a, a->previous_agents, i, step_in);
        // GRU: der Zustand vor dem Step wird fuer BPTT gemerkt, agent_h bekommt den neuen.
        double* h = a->agent_h + (size_t)i * (size_t)a->h_stride;
        double* h_prev = a->step_h_prev + (size_t)i * (size_t)a->h_stride;
        memcpy(h_prev, h, sizeof(double) * (size_t)a->h_stride);
        nn_step(a->agents[i].brain, step_in, h_prev, h, a->step_mean[i]);
        a->step_value[i] = 0.0;
        if(a->cfg.use_critic && !a->agent_frozen[i]){
            // Critic sieht dieselbe Beobachtung und, was der Actor vor dem Step im Gedaechtnis hatte.
            int CM = a->critic_layout.memory;
            double* cin = a->step_critic_input + (size_t)i * (size_t)a->critic_layout.input;
            memcpy(cin, step_in, sizeof(double) * (size_t)a->layout.input);
            memcpy(cin + a->layout.input, h_prev, sizeof(double) * (size_t)a->critic_mem_in);
            double* ch = a->critic_h + (size_t)i * CM;
            double* ch_prev = a->critic_h_prev + (size_t)i * CM;
            memcpy(ch_prev, ch, sizeof(double) * (size_t)CM);
            double cout[NN_NET_OUTPUT];
            int cs = sim_brain_slot(a, i);
            nn_step(&a->critics[cs], cin, ch_prev, ch, cout);
            a->step_value[i] = a->critic_mu[cs] + sim_critic_sigma(a, cs) * cout[NN_VALUE];
        }
        double noise[NN_OUTPUT];
        rng_normal_fill(&a->agent_rng[i], noise, NN_OUTPUT, a->agent_action_std[i]);
        for(int o = 0; o < NN_OUTPUT; o++) a->step_action[i][o] = clamp(a->step_mean[i][o] + noise[o], -1.0, 1.0);
        if(a->scripted[sim_is_hunter(a, i) ? 0 : 1]) scripted_action(a, i, a->step_mean[i], a->step_action[i]);
        }
        a->step_active[i] = true;
        a->step_reward[i] = sim_is_hunter(a, i) ? -a->cfg.step_reward : a->cfg.step_reward;

        // Die Aktion (Ausgaenge 0, 1) ist eine Wunschgeschwindigkeit als Vektor, Laenge 1 = Maximalgeschwindigkeit.
        // Die tatsaechliche Geschwindigkeit naehert sich ihr pro Step um hoechstens AGILITY * Maximalgeschwindigkeit
        // an (Traegheit).
        double max_speed = sim_max_speed(a, i);
        // Hoehenkarte und Sprint bestimmen das volle Tempo; der Fuellstand begrenzt es linear.
        double terrain = sim_terrain_speed(a, a->agents[i].pos[0], a->agents[i].pos[1]);
        bool can_dash = a->cfg.rule_energy && sim_is_hunter(a, i);
        double full_speed = max_speed * terrain * (can_dash ? a->cfg.energy_dash_factor : 1.0);
        double top_speed = full_speed * (a->cfg.rule_energy ? energy_fraction(a->agents[i].energy, 1.0) : 1.0);
        if(a->cfg.rule_energy) limit_velocity(a->agents[i].vel, top_speed);
        double wish_x = a->step_action[i][0];
        double wish_y = a->step_action[i][1];
        double wish_length = sqrt(wish_x * wish_x + wish_y * wish_y);
        if(wish_length > 1.0){
            wish_x /= wish_length;
            wish_y /= wish_length;
        }
        double dvx = wish_x * top_speed - a->agents[i].vel[0];
        double dvy = wish_y * top_speed - a->agents[i].vel[1];
        double dv = sqrt(dvx * dvx + dvy * dvy);
        double max_dv = sim_agility(a, i) * max_speed;
        if(dv > max_dv){
            dvx *= max_dv / dv;
            dvy *= max_dv / dv;
        }
        a->agents[i].vel[0] += dvx;
        a->agents[i].vel[1] += dvy;
        if(a->cfg.rule_energy) limit_velocity(a->agents[i].vel, top_speed);
        if(can_dash){
            // Alles ueber der normalen Geschwindigkeit ist Sprint und kostet Energie (anteilig), sonst erholt sie sich.
            double base = max_speed * terrain;
            double v = sqrt(a->agents[i].vel[0] * a->agents[i].vel[0] + a->agents[i].vel[1] * a->agents[i].vel[1]);
            if(v > base + 1e-12){
                double dash_range = base * (a->cfg.energy_dash_factor - 1.0);
                double excess = dash_range > 1e-12 ? clamp((v - base) / dash_range, 0.0, 1.0) : 0.0;
                a->agents[i].energy -= a->cfg.energy_drain * excess;
                if(a->agents[i].energy <= 0.0){
                    a->agents[i].energy = 0.0;
                }
            } else {
                a->agents[i].energy = fmin(1.0, a->agents[i].energy + a->cfg.energy_regen);
            }
            limit_velocity(a->agents[i].vel, full_speed * energy_fraction(a->agents[i].energy, 1.0));
        }

        // An der Wand geht die Geschwindigkeit senkrecht zur Wand verloren.
        // Die verhinderte Strecke kostet WALL_PENALTY: wer mit Kraft in die Wand drueckt, steht, und ohne diese
        // Kosten aendert dort auch das Explorationsrauschen nichts mehr (kein Lernsignal, Agent bleibt kleben).
        double blocked = 0.0;
        for(int axis = 0; axis < 2; axis++){
            double p = a->agents[i].pos[axis] + a->agents[i].vel[axis] * a->cfg.dt;
            if(p < a->cfg.body_radius || p > a->cfg.border_length - a->cfg.body_radius){
                double free_p = clamp(p, a->cfg.body_radius, a->cfg.border_length - a->cfg.body_radius);
                blocked += fabs(p - free_p);
                p = free_p;
                a->agents[i].vel[axis] = 0.0;
            }
            a->agents[i].pos[axis] = p;
        }
        a->step_reward[i] -= a->cfg.wall_penalty * blocked / (max_speed * a->cfg.dt);
        a->agents[i].speed = sqrt(a->agents[i].vel[0] * a->agents[i].vel[0] + a->agents[i].vel[1] * a->agents[i].vel[1]);
        if(a->agents[i].speed > 1e-9){
            a->agents[i].normed_direction[0] = a->agents[i].vel[0] / a->agents[i].speed;
            a->agents[i].normed_direction[1] = a->agents[i].vel[1] / a->agents[i].speed;
        }
    }

    #pragma omp parallel for schedule(static) if(a->hunter_slots * a->count_agents >= OMP_MIN_PAIRS)
    for(int h = 0; h < a->hunter_slots; h++){
        if(a->agents[h].tot) continue;
        for(int p = a->hunter_slots; p < a->count_agents; p++){
            if(a->agents[p].tot) continue;
            double d = distance_agents(a, h, p);
            bool in_sight = sim_can_see(a, a->agents, h, p, d);
            if(in_sight && d < a->nearest_opponent[h]) a->nearest_opponent[h] = d;
            if(in_sight && !a->prey_in_hunter_sight_prev[pair_index(h, p)]){
                a->hunter_prey_entry_count[pair_index(h, p)]++;
            }
            a->prey_in_hunter_sight_prev[pair_index(h, p)] = in_sight;
        }
    }

    #pragma omp parallel for schedule(static) if(a->hunter_slots * a->count_agents >= OMP_MIN_PAIRS)
    for(int i = a->hunter_slots; i < a->count_agents; i++){
        if(a->agents[i].tot) continue;
        double best_distance = a->cfg.eat_tolerance;
        for(int h = 0; h < a->hunter_slots; h++){
            if(a->agents[h].tot) continue;
            double end_distance = distance_agents(a, h, i);
            if(end_distance < a->nearest_opponent[i] && sim_can_see(a, a->agents, i, h, end_distance)) a->nearest_opponent[i] = end_distance;
            double d = closest_approach_in_step(a, h, i);
            if(d <= best_distance){
                a->eaten[i] = true;
                a->eating_hunter[i] = h;
                best_distance = d;
            }
        }
    }

    for(int i = a->hunter_slots; i < a->count_agents; i++){
        if(!a->eaten[i] || a->agents[i].tot) continue;
        a->agents[i].tot = true;
        int h = a->eating_hunter[i];
        // Anteil der bereits gefangenen Preys (alive_prey noch vor Dekrement): spaete Faenge sind seltener
        double rarity = (double)a->caught_prey / (double)(a->initial_prey_count + a->born_prey);
        bool first_contact = a->hunter_prey_entry_count[pair_index(h, i)] <= 1;
        int contacts_others = -a->hunter_prey_entry_count[pair_index(h, i)];
        for(int j = 0; j < a->hunter_slots; j++) contacts_others += a->hunter_prey_entry_count[pair_index(j, i)];
        if(contacts_others > a->cfg.assist_cap) contacts_others = a->cfg.assist_cap;

        // Hunter: Grundwert + Seltenheitsbonus + Sichtkontakte anderer Hunter + Direktfang beim ersten Sichtkontakt
        a->step_reward[h] += a->cfg.catch_reward + a->cfg.rarity_bonus * rarity + a->cfg.assist_bonus * (double)contacts_others
                        + (first_contact ? a->cfg.first_contact_bonus : 0.0);
        // Teamreward: jeder Hunter bekommt den Grundwert, egal wer faengt (Abschneiden und Treiben lohnt sich
        // genauso wie selbst fangen). Sonst Teamanteil: nur Hunter, die das Prey im Moment des Fangs sehen.
        if(a->cfg.hunter_team_reward){
            for(int j = 0; j < a->hunter_slots; j++){
                if(j != h && !a->agents[j].tot) a->step_reward[j] += a->cfg.catch_reward;
            }
        } else if(a->cfg.catch_team_share > 0.0){
            for(int j = 0; j < a->hunter_slots; j++){
                if(j == h || a->agents[j].tot) continue;
                if(sim_can_see(a, a->agents, j, i, distance_agents(a, j, i))) a->step_reward[j] += a->cfg.catch_team_share * a->cfg.catch_reward;
            }
        }
        // Prey (umgekehrtes Schema): frueh gefangen und beim ersten Kontakt gefangen kostet mehr. Sichtkontakte
        // zaehlen fuer das Prey nicht: sonst lohnt es sich, in den Sichtbereich moeglichst vieler Hunter zu laufen.
        a->step_reward[i] -= a->cfg.catch_reward + a->cfg.rarity_bonus * (1.0 - rarity) + (first_contact ? a->cfg.first_contact_bonus : 0.0);
        a->alive_prey--;
        a->caught_prey++;
        a->hunger[h] = 0;
        a->hunter_catches[h]++;
    }

    hunters_starve_and_breed(a);

    // Prey, das PREY_SPLIT_STEPS Steps lang von keinem Hunter gesehen wurde, vermehrt sich, solange weniger als
    // sim_agent_limit Agenten leben. Das Kind nimmt den Platz eines toten Klons ein (dessen Verlauf schon trainiert
    // ist), sonst wird es hinten angehaengt (am Epochenende zurueck auf count_agents_base). Startplaetze bleiben
    // frei: ihr Score zaehlt fuer die Fitness der Sippe.
    // Es entsteht 2 Koerperradien vom Elter entfernt und erbt Geschwindigkeit, Sippe, Netz und GRU-Zustand. Das
    // Netz ist das der Sippe (kein privates, mutiertes): nur so passen seine Erfahrungen zum Netz, das sie lernt.
    if(a->cfg.prey_split_steps > 0){
        int count_before = a->count_agents;
        #pragma omp parallel for schedule(static) if(a->hunter_slots * a->count_agents >= OMP_MIN_PAIRS)
        for(int p = a->hunter_slots; p < count_before; p++){
            if(a->agents[p].tot) continue;
            bool seen = false;
            for(int h = 0; h < a->hunter_slots && !seen; h++) seen = !a->agents[h].tot && sim_can_see(a, a->agents, h, p, distance_agents(a, h, p));
            a->unseen_steps[p] = seen ? 0 : a->unseen_steps[p] + 1;
        }
        for(int p = a->hunter_slots; p < count_before && a->alive_hunters + a->alive_prey < sim_agent_limit(a); p++){
            if(a->agents[p].tot || a->unseen_steps[p] < a->cfg.prey_split_steps) continue;
            // Sexuelle Fortpflanzung: es braucht einen Partner, das naechste lebende Prey in Sichtweite; das Kind
            // gehoert zufaellig zur Sippe eines der beiden. Ohne Partner wartet das Prey (bis einer da ist).
            int partner = -1;
            if(a->cfg.rule_sexual_reproduction){
                double best = 1e30;
                for(int q = a->hunter_slots; q < a->count_agents; q++){
                    if(q == p || a->agents[q].tot) continue;
                    double d = distance_agents(a, p, q);
                    if(d < best && sim_can_see(a, a->agents, p, q, d)){
                        best = d;
                        partner = q;
                    }
                }
                if(partner < 0) continue;
            }
            int child = -1;
            for(int q = a->count_agents_base; q < a->count_agents; q++){
                if(a->agents[q].tot && !a->eaten[q] && a->hist_first[q] == a->hist_next[q]){
                    child = q;
                    break;
                }
            }
            if(child < 0){
                if(a->count_agents >= sim_buffer_limit(a) || (a->hist_capacity > 0 && a->count_agents >= a->hist_agents)) break;
                child = a->count_agents++;
            }
            int parent = partner >= 0 && rand01() < 0.5 ? partner : p;   // Sippe, Netz und Exploration
            double angle = rand01() * 6.283185307179586;
            a->agents[child] = a->agents[p];
            a->agents[child].score = 0.0;
            a->agents[child].pos[0] = clamp(a->agents[p].pos[0] + 2.0 * a->cfg.body_radius * cos(angle), a->cfg.body_radius, a->cfg.border_length - a->cfg.body_radius);
            a->agents[child].pos[1] = clamp(a->agents[p].pos[1] + 2.0 * a->cfg.body_radius * sin(angle), a->cfg.body_radius, a->cfg.border_length - a->cfg.body_radius);
            a->agents[child].brain = a->agents[parent].brain;
            a->agent_tribe[child] = a->agent_tribe[parent];
            a->agent_lineage[child] = a->agent_lineage[p];
            a->lineage_offspring[a->agent_lineage[p]]++;
            a->agent_frozen[child] = a->agent_frozen[parent];
            a->agent_action_std[child] = a->agent_action_std[parent];
            for(int k = 0; k < NN_NEIGHBOURS; k++) a->slot_agent[child][k] = -1;
            a->advantage_scale[child] = a->advantage_scale[p];
            memcpy(a->agent_h + (size_t)child * (size_t)a->h_stride, a->agent_h + (size_t)p * (size_t)a->h_stride, sizeof(double) * (size_t)a->h_stride);
            memcpy(a->critic_h + (size_t)child * a->critic_layout.memory, a->critic_h + (size_t)p * a->critic_layout.memory,
                   sizeof(double) * (size_t)a->critic_layout.memory);
            a->hist_first[child] = 0;
            a->act_timer[child] = 0;
            a->has_decision[child] = false;
            a->acc_reward[child] = 0.0;
            a->hist_next[child] = 0;
            a->step_active[child] = false;
            a->eaten[child] = false;
            a->eating_hunter[child] = -1;
            a->nearest_opponent[child] = sim_sight_radius(a, child);
            a->potential[child] = a->potential[p];
            a->unseen_steps[child] = 0;
            a->unseen_steps[p] = 0;
            for(int h = 0; h < a->hunter_slots; h++){
                a->prey_in_hunter_sight_prev[pair_index(h, child)] = false;
                a->hunter_prey_entry_count[pair_index(h, child)] = 0;
            }
            a->alive_prey++;
            a->born_prey++;
        }
    }

    // Potentialbasiertes Shaping: Phi = Naehe zum naechsten sichtbaren Gegner (Hunter +, Prey -).
    // Der Zusatzreward gamma * Phi(neu) - Phi(alt) aendert die optimale Strategie nicht. gamma ist das der
    // eigenen Sippe (PBT), damit das auch mit mutiertem gamma gilt.
    for(int i = 0; i < a->count_agents; i++){
        double closeness = 1.0 - a->nearest_opponent[i] / sim_sight_radius(a, i);
        double new_potential = sim_is_hunter(a, i) ? closeness : -closeness;
        double gamma = a->tribe_hp[sim_brain_slot(a, i)].rl_gamma;
        if(a->potential_valid && a->step_active[i]) a->step_shaping[i] = a->cfg.shaping_reward * (gamma * new_potential - a->potential[i]);
        a->potential[i] = new_potential;
    }
    a->potential_valid = true;

    for(int i = 0; i < a->count_agents; i++){
        a->agents[i].score += a->step_reward[i];
        if(a->step_active[i]){
            a->act_timer[i]--;
            a->life_steps[i]++;
        }
    }
}

// GRU-Zustaende je Agent, Zeilenlaenge h_stride = groesste moegliche GRU-Breite (jede Sippe nutzt die ersten memory Werte).
bool arena_alloc_memory_state(arena* a){
    int stride = sim_h_stride_cfg(&a->cfg);
    if(a->layout.memory > stride) stride = a->layout.memory;
    a->h_stride = stride;
    free(a->agent_h);
    free(a->step_h_prev);
    free(a->critic_h);
    free(a->critic_h_prev);
    a->agent_h = calloc((size_t)a->max_live_agents * (size_t)a->h_stride, sizeof(double));
    a->step_h_prev = calloc((size_t)a->max_live_agents * (size_t)a->h_stride, sizeof(double));
    a->critic_h = calloc((size_t)a->max_live_agents * (size_t)a->critic_layout.memory, sizeof(double));
    a->critic_h_prev = calloc((size_t)a->max_live_agents * (size_t)a->critic_layout.memory, sizeof(double));
    return a->agent_h != NULL && a->step_h_prev != NULL && a->critic_h != NULL && a->critic_h_prev != NULL;
}

// Critic-Form: eigene Breite/GRU, Input = Beobachtung + die ersten critic_mem_in Werte des Actor-GRU
// (so viele, wie der Actor hoechstens haben kann; waechst er spaeter darueber, sieht der Critic den Rest nicht).
static void arena_make_critic_layout(arena* a){
    int mem_in = a->cfg.nn_memory > a->cfg.grow_max_memory ? a->cfg.nn_memory : a->cfg.grow_max_memory;
    a->critic_mem_in = mem_in;
    a->critic_layout = nn_make_layout(a->layout.input + mem_in, a->cfg.critic_hidden, 1, a->cfg.critic_memory);
    a->critic_layout.output = NN_NET_OUTPUT;
    nn_update_layout(&a->critic_layout);
}

// Legt alle Netz-Parameterbloecke und die Step-Puffer passend zu layout/max_live_agents an.
// Vorhandene Zeiger werden dabei freigegeben (Reset-Pfad).
static void arena_alloc_nets_and_io(arena* a){
    arena_make_critic_layout(a);
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        nn_alloc(&a->brains[s], &a->layout);
        nn_alloc(&a->critics[s], &a->critic_layout);
    }
    for(int s = 0; s < HOF_SIZE; s++){
        nn_alloc(&a->hunter_hof.brains[s], &a->layout);
        nn_alloc(&a->prey_hof.brains[s], &a->layout);
    }
    for(int g = 0; g < 2; g++){
        nn_alloc(&a->anchor[g], &a->layout);
        a->anchor_valid[g] = false;
    }
    free(a->step_input);
    a->step_input = malloc(sizeof(double) * (size_t)a->max_live_agents * (size_t)a->layout.input);
    free(a->step_critic_input);
    a->step_critic_input = malloc(sizeof(double) * (size_t)a->max_live_agents * (size_t)a->critic_layout.input);
    arena_alloc_memory_state(a);
}

// Startwerte der automatisierten Parameter merken (= eingestellte Werte bei Trainingsbeginn).
void sim_capture_auto_start(arena* a){
    for(int k = 0; k < a->cfg.auto_count; k++){
        const cfg_param* p = cfg_param_find(a->cfg.autos[k].key);
        a->auto_start[k] = p != NULL ? cfg_get(&a->cfg, p) : 0.0;
    }
}

arena* arena_create(const sim_config* cfg){
    arena* a = calloc(1, sizeof(arena));
    if(a == NULL) return NULL;
    a->cfg = *cfg;
    cfg_validate(&a->cfg);
    sim_capture_auto_start(a);
    a->layout = nn_make_layout(cfg_nn_input(&a->cfg), a->cfg.nn_hidden, a->cfg.nn_layers, a->cfg.nn_memory);
    a->max_live_agents = sim_buffer_limit(a);
    a->prey_in_hunter_sight_prev = malloc(sizeof(bool) * MAX_COUNT_AGENTS * MAX_COUNT_AGENTS);
    a->hunter_prey_entry_count = malloc(sizeof(int) * MAX_COUNT_AGENTS * MAX_COUNT_AGENTS);
    arena_alloc_nets_and_io(a);
    if(a->prey_in_hunter_sight_prev == NULL || a->hunter_prey_entry_count == NULL
       || a->step_input == NULL || a->agent_h == NULL || a->step_h_prev == NULL || a->brains[0].p == NULL){
        arena_destroy(a);
        return NULL;
    }
    arena_init_agents(a);
    arena_init_training(a);
    return a;
}

static void arena_free_nets(arena* a){
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        nn_free(&a->brains[s]);
        nn_free(&a->critics[s]);
    }
    for(int g = 0; g < 2; g++) nn_free(&a->anchor[g]);
    for(int s = 0; s < HOF_SIZE; s++){
        nn_free(&a->hunter_hof.brains[s]);
        nn_free(&a->prey_hof.brains[s]);
    }
}

void arena_destroy(arena* a){
    if(a == NULL) return;
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        adam_free(&a->actor_adam[s]);
        adam_free(&a->critic_adam[s]);
    }
    for(int i = 0; i < MAX_COUNT_AGENTS; i++){
        grad_free(&a->actor_grad[i]);
        grad_free(&a->critic_grad[i]);
    }
    arena_free_nets(a);
    arena_free_history(a);
    free(a->step_input);
    free(a->step_critic_input);
    free(a->agent_h);
    free(a->step_h_prev);
    free(a->critic_h);
    free(a->critic_h_prev);
    free(a->prey_in_hunter_sight_prev);
    free(a->hunter_prey_entry_count);
    free(a);
}

// Nach CFG_RESTART-Parametern (Netzform): alles zurueck auf Anfang, als waere die Arena neu erstellt.
void arena_reset_all(arena* a){
    sim_capture_auto_start(a);
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        adam_free(&a->actor_adam[s]);
        adam_free(&a->critic_adam[s]);
    }
    for(int i = 0; i < MAX_COUNT_AGENTS; i++){
        grad_free(&a->actor_grad[i]);
        grad_free(&a->critic_grad[i]);
    }
    arena_free_history(a);
    arena_free_nets(a);
    free(a->step_input);
    a->step_input = NULL;

    cfg_validate(&a->cfg);
    a->layout = nn_make_layout(cfg_nn_input(&a->cfg), a->cfg.nn_hidden, a->cfg.nn_layers, a->cfg.nn_memory);
    a->max_live_agents = sim_buffer_limit(a);
    arena_alloc_nets_and_io(a);

    a->best_hunter_score = 0.0;
    a->record_hunter_score = 0.0;
    a->hunter_generation = 0;
    a->prey_generation = 0;
    a->hunter_generation_epochs = 0;
    a->prey_generation_epochs = 0;
    a->evolution_event_count = 0;
    a->last_epoch_kind = EPOCH_NORMAL;
    a->last_epoch_steps = 0;
    a->last_epoch_born_prey = 0;
    a->last_epoch_rl_updates = 0;
    a->last_epoch_actor_loss = 0.0;
    a->last_epoch_grew = false;
    a->last_epoch_catch_fraction = 0.0;
    a->last_epoch_hunter_avg = 0.0;
    a->last_epoch_prey_avg = 0.0;
    a->last_epoch_culled = false;
    a->last_epoch_prey_culled = false;

    arena_init_agents(a);
    arena_init_training(a);
}
