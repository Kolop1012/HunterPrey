// gcc -O2 -fopenmp evo_isolation_check.c Model/Evolution.c Model/NeuralLogic.c Model/Config.c Model/EvoCluster.c -o evo_isolation_check.exe -lm
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "Model/Config.h"
#include "Model/Evolution.h"
#include "Model/EvoCluster.h"

static void setup(sim_config* c){
    cfg_defaults(c);
    c->evo_mode = true;
    c->evo_isolated_quarters = true;
    c->evo_start_hunters = c->evo_start_prey = 4;
    c->evo_min_hunters = c->evo_min_prey = 0;
    c->evo_max_agents = 20;
    c->evo_grid = 8;
    c->evo_mate_output = false;
    c->evo_sexual_start = 0.0;
    c->evo_action_noise = 0.0;
    c->evo_cost_base = c->evo_cost_move = c->evo_cost_turn = 0.0;
    c->evo_cost_sight = c->evo_cost_neuron = c->evo_cost_synapse = 0.0;
    c->evo_max_age = 1000000;
    c->border_length = 1000.0;
    c->sight_radius = 50.0;
    c->hunter_sight_factor = 1.0;
    c->nn_hidden = 8;
    c->nn_memory = 8;
    c->nn_layers = 1;
    cfg_validate(c);
}

static evo_agent* find(evo_world* w, int species){
    for(int i = 0; i < w->count; i++)
        if(w->agents[i].alive && w->agents[i].species == species) return &w->agents[i];
    return NULL;
}

static void still(evo_agent* a, double x, double y){
    a->pos[0] = x; a->pos[1] = y;
    a->vel[0] = a->vel[1] = 0.0;
    a->g.fertility = 1000000;
    a->g.hebb_rate = 0.0;
    for(int o = 0; o < 2; o++){
        for(int m = 0; m < a->brain.L.memory; m++) NN_W_OUT(&a->brain.L, &a->brain, o, m) = 0.0f;
        NN_B_OUT(&a->brain.L, &a->brain, o) = 0.0f;
    }
}

static int check_limits(void){
    sim_config c;
    setup(&c);
    c.evo_max_agents = 11;
    c.evo_start_hunters = c.evo_start_prey = 8;
    c.evo_min_hunters = c.evo_min_prey = 12;
    evo_world* w = evo_create(&c, 7);
    if(!w) return 0;
    int total = 0, limits = 0;
    evo_step(w);
    for(int q = 0; q < 4; q++){
        evo_world* a = w->quarter_worlds[q];
        int max = 11 / 4 + (q < 11 % 4);
        if(a->max_agents != max || a->alive_n[0] + a->alive_n[1] > max){ evo_destroy(w); return 0; }
        total += a->alive_n[0] + a->alive_n[1];
        limits += a->max_agents;
    }
    int ok = limits == 11 && total == 11 && w->alive_n[0] + w->alive_n[1] == total;
    evo_destroy(w);
    return ok;
}

static int check_minimums_and_automation(void){
    sim_config c;
    setup(&c);
    c.evo_max_agents = 28;
    c.evo_min_hunters = 9;
    c.evo_min_prey = 10;
    c.evo_quadrants = true;
    c.evo_q_grass_max[0] = 3.0;
    c.evo_q_grass_max[1] = 2.0;
    c.auto_count = 2;
    strcpy(c.autos[0].key, "evo_min_hunters");
    c.autos[0].max_value = 13;
    c.autos[0].end_epoch = 3;
    c.autos[0].bend = 0.5;
    strcpy(c.autos[1].key, "evo_q2_grass_max");
    c.autos[1].max_value = 10.0;
    c.autos[1].end_epoch = 3;
    c.autos[1].bend = 0.5;
    evo_world* w = evo_create(&c, 8);
    if(!w) return 0;
    evo_epoch_begin(w, 1);
    evo_step(w);
    int ok = 1;
    for(int q = 0; q < 4; q++){
        evo_world* a = w->quarter_worlds[q];
        ok = ok && a->alive_n[EVO_HUNTER] == 9 / 4 + (q < 9 % 4)
                && a->alive_n[EVO_PREY] == 10 / 4 + (q < 10 % 4);
    }
    evo_epoch_begin(w, 3);
    for(int q = 0; q < 4; q++)
        ok = ok && w->quarter_worlds[q]->cfg.evo_min_hunters == 13 / 4 + (q < 13 % 4);
    ok = ok && w->quarter_worlds[0]->cfg.evo_grass_max == 3.0
            && w->quarter_worlds[1]->cfg.evo_grass_max == 10.0;
    evo_destroy(w);
    return ok;
}

static int check_sense_and_walls(bool wrap){
    sim_config c;
    setup(&c);
    c.evo_wrap = wrap;
    c.dt = 0.001;
    evo_world* w = evo_create(&c, 9);
    if(!w) return 0;
    evo_world* a = w->quarter_worlds[0];
    evo_world* b = w->quarter_worlds[1];
    evo_agent* hunter = find(a, EVO_HUNTER);
    evo_agent* prey = find(a, EVO_PREY);
    evo_agent* other_prey = find(b, EVO_PREY);
    evo_agent* other_hunter = find(b, EVO_HUNTER);
    if(!hunter || !prey || !other_prey || !other_hunter){ evo_destroy(w); return 0; }
    still(hunter, 499.0, 250.0);
    still(prey, 250.0, 250.0);
    still(other_prey, 1.0, 250.0);
    still(other_hunter, 250.0, 400.0);
    int hi = (int)(hunter - a->agents);
    evo_step(w);
    int ok = a->inputs[(size_t)hi * EVO_INPUT + 1] == 1.0f && a->alive_n[EVO_PREY] == 1 && b->alive_n[EVO_PREY] == 1;
    still(hunter, 499.0, 250.0);
    still(prey, 1.0, 250.0);
    evo_step(w);
    if(wrap) ok = ok && a->inputs[(size_t)hi * EVO_INPUT + 1] < 0.1f && a->alive_n[EVO_PREY] == 0;
    else ok = ok && a->inputs[(size_t)hi * EVO_INPUT + 1] == 1.0f && a->alive_n[EVO_PREY] == 1;
    evo_destroy(w);
    return ok;
}

static int check_move(bool wrap){
    sim_config c;
    setup(&c);
    c.evo_wrap = wrap;
    c.dt = 1.0;
    c.max_speed_hunter = 100.0;
    c.hunter_agility = 1.0;
    evo_world* w = evo_create(&c, 5);
    if(!w) return 0;
    evo_world* a = w->quarter_worlds[0];
    evo_agent* h = find(a, EVO_HUNTER);
    if(!h){ evo_destroy(w); return 0; }
    still(h, 499.0, 250.0);
    NN_B_OUT(&h->brain.L, &h->brain, 0) = 10.0f;
    evo_step(w);
    int ok = h->pos[0] >= 0.0 && h->pos[0] < 500.0
          && (wrap ? h->pos[0] < 250.0 : h->pos[0] > 250.0);
    evo_prepare_view(w);
    int found = 0;
    for(int i = 0; i < w->count; i++) if(w->agents[i].id == h->id){
        found = w->agents[i].pos[0] == h->pos[0] && w->agents[i].pos[1] == h->pos[1];
    }
    evo_destroy(w);
    return ok && found;
}

static int check_grass_isolation(void){
    sim_config c;
    setup(&c);
    c.evo_wrap = true;
    c.evo_graze_rate = 0.0;
    c.evo_shift_diffusion = 0.5;
    evo_world* w = evo_create(&c, 22);
    if(!w) return 0;
    evo_world* a = w->quarter_worlds[0];
    evo_world* b = w->quarter_worlds[1];
    a->zshift[a->grid - 1] = 10.0;
    for(int i = 0; i < 25; i++) evo_step(w);
    int ok = 0;
    for(int i = 0; i < a->grid * a->grid; i++){
        if(a->zshift[i] > 0.0) ok = 1;
        if(b->zshift[i] != 0.0){ ok = 0; break; }
    }
    evo_destroy(w);
    return ok;
}

static int check_birth(void){
    sim_config c;
    setup(&c);
    c.evo_wrap = true;
    c.dt = 0.001;
    c.evo_min_birth_energy = 0.0;
    c.evo_birth_overhead = 0.0;
    evo_world* w = evo_create(&c, 21);
    if(!w) return 0;
    evo_world* a = w->quarter_worlds[0];
    evo_agent* prey = find(a, EVO_PREY);
    evo_agent* hunter = find(a, EVO_HUNTER);
    if(!prey || !hunter){ evo_destroy(w); return 0; }
    still(prey, 499.0, 250.0);
    still(hunter, 250.0, 400.0);
    prey->g.sexual = false;
    prey->g.fertility = 0.0;
    prey->g.threshold = 0.0;
    prey->g.invest = 0.5;
    evo_step(w);
    int ok = a->st[EVO_PREY].births == 1 && a->alive_n[EVO_PREY] == 2;
    for(int q = 1; q < 4; q++) ok = ok && w->quarter_worlds[q]->st[EVO_PREY].births == 0;
    for(int i = 0; i < a->count; i++){
        const evo_agent* child = &a->agents[i];
        if(child->alive) ok = ok && child->pos[0] >= 0.0 && child->pos[0] < 500.0
                                && child->pos[1] >= 0.0 && child->pos[1] < 500.0;
    }
    evo_destroy(w);
    return ok;
}

static int check_mating_isolation(void){
    sim_config c;
    setup(&c);
    c.evo_start_prey = 8;
    c.dt = 0.001;
    c.evo_min_birth_energy = c.evo_birth_overhead = 0.0;
    evo_world* w = evo_create(&c, 28);
    if(!w) return 0;
    evo_world* a = w->quarter_worlds[0], *b = w->quarter_worlds[1];
    evo_agent *first = NULL, *second = NULL, *across = NULL;
    for(int q = 0; q < 4; q++){
        evo_world* local = w->quarter_worlds[q];
        for(int i = 0; i < local->count; i++){
            evo_agent* p = &local->agents[i];
            if(!p->alive) continue;
            still(p, 250.0, 100.0 + 80.0 * i);
            if(p->species != EVO_PREY) continue;
            p->g.sexual = true;
            p->g.threshold = 0.0;
            p->g.invest = 0.5;
            p->g.tolerance = 10.0;
            if(q == 0 && !first) first = p;
            else if(q == 0) second = p;
            else if(q == 1 && !across) across = p;
        }
    }
    if(!first || !second || !across){ evo_destroy(w); return 0; }
    still(first, 499.0, 250.0);
    still(across, 1.0, 250.0);
    first->g.fertility = across->g.fertility = 0.0;
    evo_step(w);
    int ok = a->st[EVO_PREY].births == 0 && b->st[EVO_PREY].births == 0;
    still(first, 490.0, 250.0);
    still(second, 491.0, 250.0);
    first->g.fertility = second->g.fertility = 0.0;
    evo_step(w);
    ok = ok && a->st[EVO_PREY].births == 1 && b->st[EVO_PREY].births == 0;
    evo_destroy(w);
    return ok;
}

static int check_local_drift(void){
    sim_config c;
    setup(&c);
    c.evo_world_drift_all = true;
    c.evo_migration_balance = true;
    evo_world* a = evo_create(&c, 11);
    evo_world* b = evo_create(&c, 11);
    if(!a || !b){ evo_destroy(a); evo_destroy(b); return 0; }
    a->quarter_worlds[0]->cfg.evo_min_hunters = 2;
    evo_step(a);
    evo_step(b);
    evo_world* aq = a->quarter_worlds[1];
    evo_world* bq = b->quarter_worlds[1];
    int ok = a->quarter_worlds[0]->st[EVO_HUNTER].immigrants == 1
        && aq->st[EVO_HUNTER].immigrants == 0
        && memcmp(&aq->cfg, &bq->cfg, sizeof(sim_config)) == 0
        && memcmp(aq->drift_log, bq->drift_log, sizeof(aq->drift_log)) == 0
        && aq->rng == bq->rng && aq->count == bq->count;
    for(int i = 0; i < aq->count && ok; i++){
        const evo_agent* x = &aq->agents[i], *y = &bq->agents[i];
        ok = x->alive == y->alive && x->pos[0] == y->pos[0] && x->pos[1] == y->pos[1]
            && x->born.L.param_count == y->born.L.param_count
            && memcmp(x->born.p, y->born.p, sizeof(double) * (size_t)x->born.L.param_count) == 0;
    }
    evo_destroy(a);
    evo_destroy(b);
    return ok;
}

static int check_cluster(void){
    sim_config c;
    setup(&c);
    evo_world* w = evo_create(&c, 13);
    if(!w) return 0;
    evo_agent* precise = find(w->quarter_worlds[1], EVO_PREY);
    if(!precise){ evo_destroy(w); return 0; }
    precise->g.grass_precision = true;
    evo_prepare_view(w);
    evo_cluster_result r = {0};
    evo_cluster_compute(w, EVO_PREY, &r);
    int q[4] = {0, 0, 0, 0};
    for(int i = 0; i < r.n; i++){
        int x = r.pos[2 * i] >= 500.0, y = r.pos[2 * i + 1] >= 500.0;
        q[x + 2 * y]++;
    }
    double precision_count = 0.0;
    for(int k = 0; k < r.k; k++) precision_count += r.size[k] * r.trait_mean[k][EVO_GENES - 1];
    int ok = r.n == 4 && q[0] == 1 && q[1] == 1 && q[2] == 1 && q[3] == 1
          && fabs(precision_count - 1.0) < 1e-8
          && strcmp(evo_cl_trait_names[EVO_GENES - 1], "Gras-Praezision") == 0;
    evo_cluster_free(&r);
    evo_destroy(w);
    return ok;
}

int main(void){
    if(!check_limits()){ fprintf(stderr, "Viertel-Limits fehlgeschlagen\n"); return 1; }
    if(!check_minimums_and_automation()){ fprintf(stderr, "Viertel-Mindestzahlen/Automation fehlgeschlagen\n"); return 1; }
    if(!check_sense_and_walls(false)){ fprintf(stderr, "Viertel-Waende fehlgeschlagen\n"); return 1; }
    if(!check_sense_and_walls(true)){ fprintf(stderr, "Viertel-Torus fehlgeschlagen\n"); return 1; }
    if(!check_move(false) || !check_move(true)){ fprintf(stderr, "Viertel-Bewegung fehlgeschlagen\n"); return 1; }
    if(!check_birth()){ fprintf(stderr, "Viertel-Geburt fehlgeschlagen\n"); return 1; }
    if(!check_mating_isolation()){ fprintf(stderr, "Viertel-Paarung fehlgeschlagen\n"); return 1; }
    if(!check_grass_isolation()){ fprintf(stderr, "Viertel-Gras fehlgeschlagen\n"); return 1; }
    if(!check_local_drift()){ fprintf(stderr, "Lokale Drift fehlgeschlagen\n"); return 1; }
    if(!check_cluster()){ fprintf(stderr, "Gemeinsame Cluster fehlgeschlagen\n"); return 1; }
    puts("Isolierte Viertel: Limits, Waende, Torus, Bewegung, Drift, Cluster OK");
    return 0;
}
