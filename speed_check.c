// gcc -O2 -fopenmp speed_check.c Model/Evolution.c Model/Simulation.c Model/Training.c Model/NeuralLogic.c Model/Config.c Model/Persistence.c -o speed_check.exe -lm
#define main graze_checks_main
#include "evo_graze_check.c"
#undef main
#include "Model/Movement.h"
#include "Model/Simulation.h"
#include "Model/Training.h"

static int check_evo_speed(double fraction, int cost){
    evo_world* w = create_world(false, false, 10, 0);
    if(!w) return 0;
    w->cfg.evo_graze_rate = 0.0;
    w->cfg.evo_cost_base = cost ? 1.0 : 0.0;
    double before[2], full[2], start[2];
    for(int i = 0; i < 2; i++){
        evo_agent* a = &w->agents[i];
        a->g.size = i ? 2.0 : 0.5;
        a->g.muscle = i ? 0.8 : 0.3;
        a->pos[0] = a->pos[1] = i ? 75.0 : 25.0;
        a->energy = fraction * evo_capacity(w, a);
        full[i] = evo_top_speed(w, a);
        before[i] = a->energy;
        start[i] = a->pos[0];
        a->vel[0] = 2.0 * full[i];
        NN_B_OUT(&a->brain.L, &a->brain, 0) = 10.0f;
    }
    evo_step(w);
    int ok = 1;
    for(int i = 0; i < 2; i++){
        evo_agent* a = &w->agents[i];
        double initial = fmin(1.0, fraction);
        double available = energy_fraction(a->energy, evo_capacity(w, a));
        int velocity_input = EVO_CORE_INPUT + NN_NEIGHBOURS * EVO_SLOT_VALUES + 4;
        ok = ok && fabs(a->pos[0] - start[i] - full[i] * initial * w->cfg.dt) < 1e-6;
        ok = ok && fabs(a->vel[0] - full[i] * available) < 1e-6;
        ok = ok && fabs(w->inputs[i * EVO_INPUT + velocity_input] - initial) < 1e-6;
        if(cost && a->alive) ok = ok && a->energy < before[i];
    }
    evo_destroy(w);
    return ok;
}

static int check_evo_boundary(bool wrap){
    evo_world* w = create_world(false, wrap, 10, 0);
    if(!w) return 0;
    evo_agent* a = &w->agents[0];
    w->cfg.evo_graze_rate = 0.0;
    w->cfg.dt = 0.01;
    a->energy = 0.5 * evo_capacity(w, a);
    double full = evo_top_speed(w, a);
    double radius = evo_radius(w, a);
    a->pos[0] = wrap ? 99.999 : 100.0 - radius - 0.001;
    a->pos[1] = 50.0;
    a->vel[0] = full;
    NN_B_OUT(&a->brain.L, &a->brain, 0) = 10.0f;
    evo_step(w);
    int ok = a->pos[0] >= 0.0 && a->pos[0] <= 100.0
        && (wrap ? a->pos[0] < 50.0 : a->pos[0] <= 100.0 - radius && a->vel[0] < 0.0)
        && fabs(a->vel[0]) <= 0.5 * full + 1e-8;
    evo_destroy(w);
    return ok;
}

static int check_evo_quarters(void){
    evo_world* w = create_world_n(true, true, 10, 0, 4, 17);
    if(!w) return 0;
    int total = 0, ok = 1;
    for(int q = 0; q < 4; q++){
        evo_world* local = w->quarter_worlds[q];
        local->cfg.evo_graze_rate = 0.0;
        for(int i = 0; i < local->count; i++){
            evo_agent* a = &local->agents[i];
            if(!a->alive) continue;
            a->energy = 0.5 * evo_capacity(local, a);
            a->vel[0] = 2.0 * evo_top_speed(local, a);
            total++;
        }
    }
    evo_step(w);
    for(int q = 0; q < 4; q++){
        evo_world* local = w->quarter_worlds[q];
        for(int i = 0; i < local->count; i++){
            evo_agent* a = &local->agents[i];
            if(!a->alive) continue;
            double limit = evo_top_speed(local, a) * energy_fraction(a->energy, evo_capacity(local, a));
            ok = ok && hypot(a->vel[0], a->vel[1]) <= limit + 1e-8;
        }
    }
    evo_destroy(w);
    return ok && total >= 4;
}

static int check_rl_speed(bool enabled, double fraction, double drain){
    sim_config c;
    cfg_defaults(&c);
    c.count_agents = 2;
    c.hunter_count = 1;
    c.rule_energy = enabled;
    c.energy_dash_factor = 2.0;
    c.energy_regen = 0.0;
    c.energy_drain = drain;
    c.rule_height_map = false;
    c.prey_split_steps = 0;
    cfg_validate(&c);
    arena* a = arena_create(&c);
    if(!a) return 0;
    if(!arena_epoch_begin(a, 1)){ arena_destroy(a); return 0; }
    for(int i = 0; i < a->count_agents; i++){
        if(a->agents[i].tot) continue;
        a->agents[i].pos[0] = a->agents[i].pos[1] = sim_is_hunter(a, i) ? 20.0 : 80.0;
        a->agents[i].energy = fraction;
        a->agents[i].vel[0] = 3.0 * sim_max_speed(a, i);
        a->agents[i].vel[1] = 0.0;
        a->act_timer[i] = 1;
        a->step_action[i][0] = 1.0;
        a->step_action[i][1] = 0.0;
    }
    simulation_step(a);
    int ok = 1;
    int roles[2] = {0, 0};
    for(int i = 0; i < a->count_agents; i++){
        if(a->agents[i].tot) continue;
        int hunter = sim_is_hunter(a, i);
        roles[hunter ? 0 : 1]++;
        double full = sim_max_speed(a, i) * (hunter ? c.energy_dash_factor : 1.0);
        double limit = full * energy_fraction(a->agents[i].energy, 1.0);
        if((enabled && fabs(a->agents[i].speed - limit) >= 1e-8) || (!enabled && a->agents[i].speed <= 0.0))
            printf("  RL agent %d speed %.6f limit %.6f position %.6f\n", i, a->agents[i].speed, limit, a->agents[i].pos[0]);
        if(enabled) ok = ok && fabs(a->agents[i].speed - limit) < 1e-8;
        else ok = ok && a->agents[i].speed > 0.0;
    }
    if(enabled && drain > 0) ok = ok && a->agents[0].energy < fraction;
    arena_destroy(a);
    return ok && roles[0] && roles[1];
}

static int check_evo_birth(void){
    evo_world* w = create_world(false, false, 10, 0);
    if(!w) return 0;
    evo_agent* p = prey(w);
    w->cfg.evo_graze_rate = 0.0;
    w->cfg.evo_invest_output = false;
    w->cfg.evo_min_birth_energy = 0.0;
    p->energy = evo_capacity(w, p);
    p->g.fertility = 0.0;
    p->g.threshold = 0.0;
    p->g.sexual = false;
    p->g.invest = 0.5;
    p->g.mutation = 0.0;
    double full = evo_top_speed(w, p);
    p->vel[0] = full;
    NN_B_OUT(&p->brain.L, &p->brain, 0) = 10.0f;
    int count = w->alive_n[EVO_PREY];
    evo_step(w);
    int ok = w->alive_n[EVO_PREY] > count && p->energy < evo_capacity(w, p)
        && fabs(p->vel[0] - full * energy_fraction(p->energy, evo_capacity(w, p))) < 1e-6;
    evo_destroy(w);
    return ok;
}

int main(void){
    int ok = energy_fraction(1.0, 0.0) == 0.0 && energy_fraction(-1.0, 1.0) == 0.0;
    double cases[] = {0.0, 0.5, 1.0, 1.5};
    for(int i = 0; i < 4; i++){
        int evo = check_evo_speed(cases[i], 0);
        int rl = check_rl_speed(true, cases[i], 0.0);
        printf("energy %.1f: evo=%d rl=%d\n", cases[i], evo, rl);
        ok = ok && evo && rl;
    }
    int evo_cost = check_evo_speed(1.0, 1);
    int evo_birth = check_evo_birth();
    int evo_wall = check_evo_boundary(false), evo_wrap = check_evo_boundary(true);
    int evo_quarters = check_evo_quarters();
    int rl_drain = check_rl_speed(true, 1.0, 0.5);
    int rl_off = check_rl_speed(false, 0.0, 0.0);
    printf("energy costs: evo=%d rl=%d; birth=%d; wall=%d wrap=%d quarters=%d; RL rule off=%d\n",
           evo_cost, rl_drain, evo_birth, evo_wall, evo_wrap, evo_quarters, rl_off);
    return ok && evo_cost && evo_birth && evo_wall && evo_wrap && evo_quarters && rl_drain && rl_off ? 0 : 1;
}
