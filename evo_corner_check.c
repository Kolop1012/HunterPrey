// gcc -O2 -fopenmp evo_corner_check.c Model/Evolution.c Model/NeuralLogic.c Model/Config.c -o evo_corner_check.exe -lm
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "Model/Config.h"
#include "Model/Evolution.h"

static void setup(sim_config* c){
    cfg_defaults(c);
    c->evo_mode = true;
    c->evo_start_hunters = 64;
    c->evo_start_prey = 128;
    c->evo_min_hunters = 64;
    c->evo_min_prey = 0;
    c->evo_max_agents = 500;
    c->evo_world_drift = c->evo_world_drift_all = false;
    c->evo_action_noise = 0.0;
    c->evo_cost_base = c->evo_cost_move = c->evo_cost_turn = 0.0;
    c->evo_cost_sight = c->evo_cost_neuron = c->evo_cost_synapse = 0.0;
    c->evo_max_age = 1000000;
    c->evo_migration_balance = true;
    cfg_validate(c);
}

static int check_quadrants(const evo_world* w, int only_new){
    int q[4] = {0, 0, 0, 0};
    for(int i = 0; i < w->count; i++){
        const evo_agent* a = &w->agents[i];
        if(!a->alive || a->species != EVO_HUNTER || (only_new && a->age != 0)) continue;
        int x = a->pos[0] >= 0.5 * w->eff.border_length;
        int y = a->pos[1] >= 0.5 * w->eff.border_length;
        q[x + 2 * y]++;
    }
    for(int i = 0; i < 4; i++) if(q[i] < 4) return 0;
    return 1;
}

static int check_placement(void){
    sim_config c;
    setup(&c);
    c.evo_min_hunters = 128;
    evo_world* w = evo_create(&c, 7);
    if(!w) return 0;
    int ok = check_quadrants(w, 0);
    evo_step(w);
    ok = ok && w->st[EVO_HUNTER].immigrants == 64 && check_quadrants(w, 1);
    evo_destroy(w);
    return ok;
}

static int check_wall_rebound(int upper, double speed, int wrap){
    sim_config c;
    setup(&c);
    c.evo_migration_balance = false;
    c.evo_min_hunters = 0;
    c.evo_start_hunters = c.evo_start_prey = 1;
    c.border_length = 1000.0;
    c.max_speed_hunter = speed;
    c.hunter_agility = 1.0;
    c.dt = 1.0;
    c.evo_wrap = wrap;
    evo_world* w = evo_create(&c, 9);
    if(!w) return 0;
    evo_agent* a = &w->agents[0];
    a->g.fertility = 1000000;
    a->g.hebb_rate = 0.0;
    a->pos[0] = a->pos[1] = upper ? 990.0 : 10.0;
    for(int o = 0; o < 2; o++){
        for(int m = 0; m < a->brain.L.memory; m++) NN_W_OUT(&a->brain.L, &a->brain, o, m) = 0.0f;
        NN_B_OUT(&a->brain.L, &a->brain, o) = upper ? 10.0f : -10.0f;
    }
    double r = evo_radius(w, a);
    int ok = 0;
    for(int i = 0; i < 20; i++){
        evo_step(w);
        if(a->alive && a->pos[0] > r + 20.0 && a->pos[0] < c.border_length - r - 20.0
           && a->pos[1] > r + 20.0 && a->pos[1] < c.border_length - r - 20.0) ok = 1;
    }
    evo_destroy(w);
    return ok;
}

static int check_balance_budget(void){
    sim_config c;
    setup(&c);
    evo_world* w = evo_create(&c, 11);
    if(!w) return 0;
    int ok = 1;
    for(int step = 0; step < 100 && ok; step++){
        sim_config before = w->cfg;
        double energy[2] = {w->immigrant_energy[0], w->immigrant_energy[1]};
        long long immigrants = w->st[EVO_HUNTER].immigrants + w->st[EVO_PREY].immigrants;
        w->cfg.evo_min_hunters++;
        evo_step(w);
        long long added = w->st[EVO_HUNTER].immigrants + w->st[EVO_PREY].immigrants - immigrants;
        double change = fabs(w->cfg.evo_graze_efficiency - before.evo_graze_efficiency) / c.evo_graze_efficiency
                      + fabs(w->cfg.evo_catch_efficiency - before.evo_catch_efficiency) / c.evo_catch_efficiency
                      + fabs(w->cfg.max_speed_prey - before.max_speed_prey) / c.max_speed_prey
                      + fabs(w->cfg.max_speed_hunter - before.max_speed_hunter) / c.max_speed_hunter
                      + fabs(w->cfg.prey_agility - before.prey_agility)
                      + fabs(w->cfg.hunter_agility - before.hunter_agility)
                      + fabs(w->cfg.evo_predation_size_ratio - before.evo_predation_size_ratio)
                      + fabs(w->immigrant_energy[0] - energy[0]) + fabs(w->immigrant_energy[1] - energy[1]);
        if(added != 1 || change > 0.01 + 1e-10) ok = 0;
    }
    evo_destroy(w);
    return ok;
}

int main(void){
    int placement = check_placement();
    int rebound = check_wall_rebound(1, 100.0, 0) && check_wall_rebound(0, 100.0, 0)
                  && check_wall_rebound(1, 3000.0, 0) && check_wall_rebound(1, 100.0, 1);
    int budget = check_balance_budget();
    if(!placement) fprintf(stderr, "Start/Zuwanderung nicht ueber die Welt verteilt\n");
    if(!rebound) fprintf(stderr, "Hunter bleibt nach Wandkontakt in der Ecke\n");
    if(!budget) fprintf(stderr, "Migrations-Balance ueberschreitet das feste Budget\n");
    if(!placement || !rebound || !budget) return 1;
    puts("Start/Zuwanderung, Wandkontakt und Migrations-Budget: OK");
    return 0;
}
