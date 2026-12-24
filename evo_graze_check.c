// gcc -O2 -fopenmp evo_graze_check.c Model/Evolution.c Model/NeuralLogic.c Model/Config.c -o evo_graze_check.exe -lm
#include <math.h>
#include <stdio.h>
#include "Model/Config.h"
#include "Model/Evolution.h"

static int close_to(double a, double b){ return fabs(a - b) < 1e-8; }

static evo_world* create_world_n(bool isolated, bool wrap, int grid, int dwell, int prey_count, unsigned seed){
    sim_config c;
    cfg_defaults(&c);
    c.evo_mode = true;
    c.evo_isolated_quarters = isolated;
    c.evo_wrap = wrap;
    c.border_length = 100.0;
    c.body_radius = 12.0;
    c.evo_grid = grid;
    c.evo_start_hunters = 1;
    c.evo_start_prey = prey_count;
    c.evo_min_hunters = c.evo_min_prey = 0;
    c.evo_max_agents = 16;
    c.evo_graze_dwell = dwell;
    c.evo_graze_rate = 0.9;
    c.evo_graze_efficiency = 1.0;
    c.evo_capacity = 10.0;
    c.evo_grass_max = 1.0;
    c.evo_grass_growth = c.evo_grass_seed = 0.0;
    c.evo_shift_rate = c.evo_shift_diffusion = 0.0;
    c.evo_cost_base = c.evo_cost_move = c.evo_cost_turn = 0.0;
    c.evo_cost_sight = c.evo_cost_neuron = c.evo_cost_synapse = 0.0;
    c.evo_action_noise = 0.0;
    c.evo_mate_output = false;
    c.dt = 0.001;
    cfg_validate(&c);
    evo_world* w = evo_create(&c, seed);
    if(!w) return NULL;
    for(int q = 0; q < (isolated ? 4 : 1); q++){
        evo_world* a = isolated ? w->quarter_worlds[q] : w;
        a->phase = EVO_PHASE_NORMAL;
        a->easy = 1.0;
        for(int k = 0; k < a->grid * a->grid; k++){
            a->grass[k] = 1.0;
            a->fertility[k] = 1.0;
        }
        for(int i = 0; i < a->count; i++){
            evo_agent* p = &a->agents[i];
            p->g.size = 1.0;
            p->g.fertility = 1000000.0;
            p->g.hebb_rate = 0.0;
            p->pos[0] = p->species == EVO_PREY ? 45.0 : 10.0;
            p->pos[1] = p->species == EVO_PREY ? 45.0 : 10.0;
            p->vel[0] = p->vel[1] = 0.0;
            p->energy = p->species == EVO_PREY ? 0.1 : 7.0;
            for(int o = 0; o < 2; o++){
                for(int m = 0; m < p->brain.L.memory; m++) NN_W_OUT(&p->brain.L, &p->brain, o, m) = 0.0f;
                NN_B_OUT(&p->brain.L, &p->brain, o) = 0.0f;
            }
        }
    }
    return w;
}

static evo_world* create_world(bool isolated, bool wrap, int grid, int dwell){
    return create_world_n(isolated, wrap, grid, dwell, 1, 123);
}

static evo_agent* prey(evo_world* w){
    for(int i = 0; i < w->count; i++)
        if(w->agents[i].alive && w->agents[i].species == EVO_PREY) return &w->agents[i];
    return NULL;
}

static int check_footprint(void){
    evo_world* w = create_world(false, false, 10, 0);
    if(!w) return 0;
    evo_agent* p = prey(w);
    if(!p){ evo_destroy(w); return 0; }
    w->cfg.evo_shift_rate = 0.5;
    evo_step(w);
    int ok = close_to(p->energy, 1.0);
    for(int y = 0; y < 10; y++) for(int x = 0; x < 10; x++){
        double want = x >= 3 && x <= 5 && y >= 3 && y <= 5 ? 0.9 : 1.0;
        ok = ok && close_to(w->grass[y * 10 + x], want);
        ok = ok && close_to(w->zshift[y * 10 + x], want < 1.0 ? 0.05 : 0.0);
    }
    evo_destroy(w);
    return ok;
}

static int check_speed_penalty(void){
    evo_world* w = create_world(false, false, 10, 0);
    if(!w) return 0;
    evo_agent* p = prey(w);
    if(!p){ evo_destroy(w); return 0; }
    w->cfg.evo_graze_move_penalty = 1.0;
    p->energy = 5.0;
    p->vel[0] = 0.5 * evo_top_speed(w, p);
    NN_B_OUT(&p->brain.L, &p->brain, 0) = 10.0f;
    evo_step(w);
    int ok = fabs(p->energy - 5.45) < 1e-6;
    evo_destroy(w);
    return ok;
}

static int check_caps(void){
    evo_world* w = create_world(false, false, 10, 0);
    if(!w) return 0;
    evo_agent* p = prey(w);
    if(!p){ evo_destroy(w); return 0; }
    for(int i = 0; i < 100; i++) w->grass[i] = 0.0;
    w->grass[3 * 10 + 3] = 0.3;
    evo_step(w);
    int ok = close_to(p->energy, 0.4) && close_to(w->grass[33], 0.0);
    for(int i = 0; i < 100; i++) w->grass[i] = 1.0;
    p->energy = 9.8;
    w->cfg.evo_graze_efficiency = 0.5;
    evo_step(w);
    double used = 0.0;
    for(int i = 0; i < 100; i++) used += 1.0 - w->grass[i];
    ok = ok && close_to(used, 0.4) && close_to(p->energy, 10.0);
    evo_destroy(w);
    return ok;
}

static int check_capped_regrowth(void){
    evo_world* w = create_world(false, false, 10, 0);
    if(!w) return 0;
    w->cfg.evo_grass_cap = true;
    w->cfg.evo_grass_cap_share = 0.05;
    w->cfg.evo_graze_rate = 0.0;
    w->cfg.evo_grass_growth = 0.5;
    w->cfg.evo_grass_seed = 0.1;
    for(int k = 0; k < 100; k++) w->grass[k] = 0.04;
    evo_step(w);
    int ok = close_to(w->grass_limit, 8.0) && fabs(w->grass_total - 5.8) < 1e-6;
    w->cfg.evo_grass_cap = false;
    evo_step(w);
    ok = ok && fabs(w->grass_total - 18.5318) < 1e-6;
    evo_destroy(w);

    w = create_world(false, false, 10, 0);
    if(!w) return 0;
    evo_agent* p = prey(w);
    if(!p){ evo_destroy(w); return 0; }
    w->grass_total = 100.0;
    w->cfg.evo_grass_cap = true;
    w->cfg.evo_grass_cap_share = 0.0;
    w->cfg.evo_grass_seed = 0.1;
    evo_step(w);
    ok = ok && close_to(p->energy, 0.1) && close_to(w->grass_total, 0.0);
    evo_destroy(w);

    w = create_world(true, false, 10, 0);
    if(!w) return 0;
    for(int q = 0; q < 4; q++){
        evo_world* a = w->quarter_worlds[q];
        int cells = a->grid * a->grid;
        double limit = 0.05 * a->max_agents * a->cfg.evo_capacity;
        a->cfg.evo_grass_cap = true;
        a->cfg.evo_grass_cap_share = 0.05;
        a->cfg.evo_graze_rate = 0.0;
        a->cfg.evo_grass_growth = 0.5;
        a->cfg.evo_grass_seed = 0.1;
        for(int k = 0; k < cells; k++) a->grass[k] = 0.5 * limit / cells;
        a->grass_total = 0.5 * limit;
    }
    evo_step(w);
    for(int q = 0; q < 4; q++){
        evo_world* a = w->quarter_worlds[q];
        double limit = 0.05 * a->max_agents * a->cfg.evo_capacity;
        ok = ok && fabs(a->grass_limit - limit) < 1e-6
                && fabs(a->grass_total - 0.725 * limit) < 1e-6;
    }
    evo_destroy(w);
    return ok;
}

static int check_size_and_torus(void){
    evo_world* w = create_world(false, false, 10, 0);
    if(!w) return 0;
    evo_agent* p = prey(w);
    if(!p){ evo_destroy(w); return 0; }
    w->cfg.body_radius = 6.0;
    evo_step(w);
    int ok = close_to(p->energy, 1.0) && close_to(w->grass[44], 0.82)
          && close_to(w->grass[34], 0.82) && close_to(w->grass[33], 1.0);
    evo_destroy(w);
    w = create_world(false, false, 10, 0);
    if(!w) return 0;
    p = prey(w);
    if(!p){ evo_destroy(w); return 0; }
    w->cfg.body_radius = 6.0;
    p->g.size = 4.0;
    evo_step(w);
    ok = ok && close_to(p->energy, 3.7) && close_to(w->grass[33], 0.6)
            && close_to(w->grass[22], 1.0);
    evo_destroy(w);
    w = create_world(false, true, 10, 0);
    if(!w) return 0;
    p = prey(w);
    if(!p){ evo_destroy(w); return 0; }
    w->cfg.body_radius = 80.0;
    evo_step(w);
    ok = ok && close_to(p->energy, 1.0);
    for(int k = 0; k < 100; k++) ok = ok && close_to(w->grass[k], 0.991);
    evo_destroy(w);
    return ok;
}

static int check_dwell(bool wrap){
    evo_world* w = create_world(false, wrap, 20, 2);
    if(!w) return 0;
    evo_agent* p = prey(w);
    if(!p){ evo_destroy(w); return 0; }
    p->pos[0] = wrap ? 99.0 : 49.0;
    evo_step(w);
    int ok = close_to(p->energy, 0.1);
    p->pos[0] = wrap ? 1.0 : 51.0;
    evo_step(w);
    ok = ok && p->graze_steps == 1 && close_to(p->energy, 0.1);
    p->pos[0] = wrap ? 3.0 : 53.0;
    evo_step(w);
    ok = ok && p->graze_steps == 2 && close_to(p->energy, 1.0);
    p->pos[0] = wrap ? 30.0 : 75.0;
    evo_step(w);
    ok = ok && p->graze_steps == 0 && close_to(p->energy, 1.0);
    evo_destroy(w);
    return ok;
}

static int check_isolation(bool wrap){
    evo_world* w = create_world(true, wrap, 10, 0);
    if(!w) return 0;
    evo_world* a = w->quarter_worlds[0], *b = w->quarter_worlds[1];
    evo_agent* p = prey(a);
    if(!p){ evo_destroy(w); return 0; }
    p->pos[0] = wrap ? 49.0 : 38.0;
    p->pos[1] = 25.0;
    evo_step(w);
    int row = 2 * a->grid;
    int ok = close_to(p->energy, 1.0) && close_to(b->grass[row], 1.0)
          && (wrap ? a->grass[row] < 1.0 : close_to(a->grass[row], 1.0));
    evo_destroy(w);
    return ok;
}

static int check_grass_sensors(void){
    evo_world* w = create_world(false, false, 10, 0);
    if(!w) return 0;
    evo_agent* p = prey(w);
    if(!p){ evo_destroy(w); return 0; }
    int i = (int)(p - w->agents);
    w->cfg.evo_graze_rate = 0.0;
    w->cfg.evo_grass_max = 2.0;
    for(int k = 0; k < 100; k++) w->grass[k] = 0.0;
    for(int y = 3; y <= 5; y++) for(int x = 3; x <= 5; x++) w->grass[y * 10 + x] = 0.1;
    w->grass[44] = 0.9;
    evo_agent* h = NULL;
    for(int k = 0; k < w->count; k++) if(w->agents[k].species == EVO_HUNTER) h = &w->agents[k];
    if(!h){ evo_destroy(w); return 0; }
    h->pos[0] = 65.0; h->pos[1] = 45.0;
    h->g.grass_precision = true;
    w->grass[46] = 0.7;
    int ok = !p->g.grass_precision;
    evo_step(w);
    float* in = w->inputs + (size_t)i * EVO_INPUT;
    int tail_grass = EVO_CORE_INPUT + NN_NEIGHBOURS * EVO_SLOT_VALUES + 7;
    float* hunter_in = w->inputs + (size_t)(h - w->agents) * EVO_INPUT;
    ok = ok && fabs(in[4] - 1.7 / 18.0) < 1e-6 && fabs(in[tail_grass] - 1.7 / 18.0) < 1e-6
            && fabs(hunter_in[4] - 0.35) < 1e-6;
    p->g.grass_precision = true;
    evo_step(w);
    ok = ok && fabs(in[4] - 0.45) < 1e-6 && fabs(in[tail_grass] - 0.45) < 1e-6;
    evo_destroy(w);
    return ok;
}

static int check_sensor_whole_torus(void){
    evo_world* w = create_world(false, true, 10, 0);
    if(!w) return 0;
    evo_agent* p = prey(w);
    if(!p){ evo_destroy(w); return 0; }
    w->cfg.body_radius = 80.0;
    w->cfg.evo_graze_rate = 0.0;
    for(int k = 0; k < 100; k++) w->grass[k] = 0.0;
    w->grass[44] = 1.0;
    int i = (int)(p - w->agents);
    evo_step(w);
    float* in = w->inputs + (size_t)i * EVO_INPUT;
    int ok = fabs(in[4] - 0.01) < 1e-6;
    p->g.grass_precision = true;
    evo_step(w);
    ok = ok && fabs(in[4] - 1.0) < 1e-6;
    evo_destroy(w);
    return ok;
}

static int check_sensor_boundary(bool wrap){
    evo_world* w = create_world(true, wrap, 10, 0);
    if(!w) return 0;
    evo_world* a = w->quarter_worlds[0], *b = w->quarter_worlds[1];
    evo_agent* p = prey(a);
    if(!p){ evo_destroy(w); return 0; }
    a->cfg.body_radius = 6.0;
    a->cfg.evo_graze_rate = 0.0;
    p->pos[0] = wrap ? 1.0 : 6.0;
    p->pos[1] = 25.0;
    int index = (int)(p - a->agents);
    for(int k = 0; k < a->grid * a->grid; k++) a->grass[k] = 0.0;
    for(int y = 1; y <= 3; y++) a->grass[y * a->grid + 4] = 1.0;
    for(int k = 0; k < b->grid * b->grid; k++) b->grass[k] = 1.0;
    evo_step(w);
    float* in = a->inputs + (size_t)index * EVO_INPUT;
    int tail_grass = EVO_CORE_INPUT + NN_NEIGHBOURS * EVO_SLOT_VALUES + 7;
    double expected = wrap ? 0.5 : 0.0;
    int ok = fabs(in[4] - expected) < 1e-6 && fabs(in[tail_grass] - expected) < 1e-6;
    p->g.grass_precision = true;
    p->pos[0] = wrap ? 1.0 : 6.0;
    p->pos[1] = 25.0;
    evo_step(w);
    ok = ok && fabs(in[4]) < 1e-6 && fabs(in[tail_grass]) < 1e-6;
    evo_destroy(w);
    return ok;
}

static int child_precision(bool sexual, bool initial, bool mixed, double mutation, unsigned seed, bool* result){
    evo_world* w = create_world_n(false, false, 10, 0, sexual ? 2 : 1, seed);
    if(!w) return 0;
    w->cfg.evo_graze_rate = 0.0;
    w->cfg.evo_min_birth_energy = w->cfg.evo_birth_overhead = 0.0;
    int count = 0;
    for(int i = 0; i < w->count; i++){
        evo_agent* p = &w->agents[i];
        if(!p->alive || p->species != EVO_PREY) continue;
        p->g.fertility = 0.0;
        p->g.threshold = 0.0;
        p->g.invest = 0.4;
        p->g.mutation = mutation;
        p->g.sexual = sexual;
        p->g.tolerance = 2.0;
        p->g.grass_precision = mixed && count != 0 ? !initial : initial;
        p->energy = 8.0;
        count++;
    }
    evo_step(w);
    int found = 0;
    for(int i = 0; i < w->count; i++){
        evo_agent* p = &w->agents[i];
        if(p->alive && p->species == EVO_PREY && p->generation > 0){
            *result = p->g.grass_precision;
            found++;
        }
    }
    evo_destroy(w);
    return found == 1;
}

static int check_precision_inheritance(void){
    bool value = false;
    if(!child_precision(false, true, false, 0.0, 123, &value) || !value) return 0;
    if(!child_precision(false, true, false, 1.0, 123, &value) || value) return 0;
    if(!child_precision(false, false, false, 1.0, 123, &value) || !value) return 0;
    if(!child_precision(true, true, false, 0.0, 123, &value) || !value) return 0;
    bool seen_true = false, seen_false = false;
    for(unsigned seed = 1; seed <= 16; seed++){
        if(!child_precision(true, true, true, 0.0, seed, &value)) return 0;
        if(value) seen_true = true; else seen_false = true;
    }
    return seen_true && seen_false;
}

static int check_tracking_birth(bool sexual, bool tracked){
    evo_world* w = create_world_n(false, false, 10, 0, sexual ? 2 : 1, 123);
    if(!w) return 0;
    w->cfg.evo_graze_rate = 0.0;
    w->cfg.evo_min_birth_energy = w->cfg.evo_birth_overhead = 0.0;
    int parents = 0;
    for(int i = 0; i < w->count; i++){
        evo_agent* p = &w->agents[i];
        if(!p->alive || p->species != EVO_PREY) continue;
        p->g.fertility = p->g.threshold = p->g.mutation = 0.0;
        p->g.invest = 0.4;
        p->g.sexual = sexual;
        p->g.tolerance = 2.0;
        p->energy = 8.0;
        p->lin_track = tracked && (!sexual || parents == 1);
        p->lin_mark = true;
        parents++;
    }
    evo_step(w);
    int found = 0, ok = 1;
    for(int i = 0; i < w->count; i++){
        evo_agent* p = &w->agents[i];
        if(p->alive && p->species == EVO_PREY && p->generation > 0){
            found++;
            ok = ok && p->lin_track == tracked && !p->lin_mark;
        }
    }
    evo_destroy(w);
    return found == 1 && ok;
}

static int check_precision_immigration(bool fresh){
    evo_world* w = create_world(false, false, 10, 0);
    if(!w) return 0;
    evo_agent* p = prey(w);
    if(!p){ evo_destroy(w); return 0; }
    p->g.grass_precision = true;
    p->g.mutation = 0.0;
    p->lin_track = true;
    w->cfg.evo_min_prey = 2;
    w->cfg.evo_graze_rate = 0.0;
    if(fresh) w->cfg.evo_epoch_steps = 0;
    evo_step(w);
    int ok = w->st[EVO_PREY].immigrants == 1;
    int found = 0;
    for(int i = 0; i < w->count; i++){
        evo_agent* a = &w->agents[i];
        if(a == p || !a->alive || a->species != EVO_PREY) continue;
        ok = ok && a->g.grass_precision == !fresh;
        ok = ok && a->lin_track == !fresh && !a->lin_mark;
        found++;
    }
    evo_update_stats(w);
    ok = ok && found == 1 && fabs(w->st[EVO_PREY].mean[30] - (fresh ? 0.5 : 1.0)) < 1e-8;
    evo_destroy(w);
    return ok;
}

int main(void){
    if(!check_footprint()){ fprintf(stderr, "Weideflaeche fehlgeschlagen\n"); return 1; }
    if(!check_caps()){ fprintf(stderr, "Weide-Limits fehlgeschlagen\n"); return 1; }
    if(!check_capped_regrowth()){ fprintf(stderr, "Grasgrenze und Nachwuchs fehlgeschlagen\n"); return 1; }
    if(!check_speed_penalty()){ fprintf(stderr, "Weide-Tempo fehlgeschlagen\n"); return 1; }
    if(!check_size_and_torus()){ fprintf(stderr, "Koerpergroesse/Torus fehlgeschlagen\n"); return 1; }
    if(!check_dwell(false) || !check_dwell(true)){ fprintf(stderr, "Weide-Verweilen fehlgeschlagen\n"); return 1; }
    if(!check_isolation(false) || !check_isolation(true)){ fprintf(stderr, "Weide-Grenzen fehlgeschlagen\n"); return 1; }
    if(!check_grass_sensors() || !check_sensor_whole_torus() || !check_sensor_boundary(false) || !check_sensor_boundary(true)){
        fprintf(stderr, "Grassinn fehlgeschlagen\n"); return 1;
    }
    if(!check_precision_inheritance()){ fprintf(stderr, "Grassinn-Vererbung fehlgeschlagen\n"); return 1; }
    if(!check_tracking_birth(false, true) || !check_tracking_birth(true, true) || !check_tracking_birth(true, false)){
        fprintf(stderr, "Abstammungs-Verfolgung bei Geburt fehlgeschlagen\n"); return 1;
    }
    if(!check_precision_immigration(false) || !check_precision_immigration(true)){
        fprintf(stderr, "Grassinn-Zuwanderung fehlgeschlagen\n"); return 1;
    }
    puts("Weideflaeche, Grenzen, Grassinn und Vererbung: OK");
    return 0;
}
