// gcc -O2 -fopenmp evo_immigrant_check.c Model/NeuralLogic.c Model/Config.c -o evo_immigrant_check.exe -lm
#include "Model/Evolution.c"

static int same_genome(const evo_genome* a, const evo_genome* b){
    double va[EVO_GENES], vb[EVO_GENES];
    genome_values(a, va);
    genome_values(b, vb);
    for(int k = 0; k < EVO_GENES; k++) if(va[k] != vb[k]) return 0;
    return 1;
}

static int in_range(double v, double lo, double hi){ return isfinite(v) && v >= lo && v <= hi; }

static int valid_genome(const evo_genome* g){
    if(!in_range(g->size, 0.2, 5.0) || !in_range(g->muscle, 0.0, 1.0)
       || !in_range(g->sight, 0.1, 4.0) || !in_range(g->threshold, 0.05, 1.0)
       || !in_range(g->invest, EVO_INVEST_MIN, EVO_INVEST_MAX) || !in_range(g->fertility, 10.0, 1e7)
       || !in_range(g->mutation, 1e-4, 0.5) || !in_range(g->wiring, 0.0, 1.0)
       || !in_range(g->hebb_rate, 0.0, 1.0) || !in_range(g->tolerance, 0.0, 2.0)
       || !in_range(g->mut_weights, 0.1, 1e4) || !in_range(g->mut_sigma, 1e-3, 3.0)
       || !in_range(g->mut_struct, 0.1, 1e4) || !in_range(g->arch_prob, 1e-4, 1.0)
       || !in_range(g->arch_step, 1.0, 16.0) || !in_range(g->arch_noise, 1e-3, 10.0)
       || !in_range(g->hebb_mut, 1e-5, 0.5) || !in_range(g->hebb_clip, 0.01, 100.0)
       || g->inputs < EVO_CORE_INPUT || g->inputs > EVO_INPUT) return 0;
    for(int k = 0; k < 4; k++) if(!in_range(g->hebb[k], -2.0, 2.0)) return 0;
    for(int k = 0; k < 3; k++)
        if(!in_range(g->look[k], 0.0, 1.0) || !in_range(g->pref[k], 0.0, 1.0)) return 0;
    return 1;
}

static evo_world* make_world(bool isolated){
    sim_config c;
    cfg_defaults(&c);
    c.evo_mode = true;
    c.evo_isolated_quarters = isolated;
    c.evo_genetic_mutation = true;
    c.evo_start_prey = isolated ? 4 : 1;
    c.evo_start_hunters = isolated ? 4 : 1;
    c.evo_min_prey = c.evo_min_hunters = 0;
    c.evo_max_agents = isolated ? 16 : 8;
    c.evo_grid = 8;
    c.nn_hidden = c.nn_memory = 8;
    c.nn_layers = 1;
    cfg_validate(&c);
    return evo_create(&c, 123);
}

static evo_agent* test_prey(evo_world* w, int skip){
    for(int i = 0; i < w->count; i++)
        if(w->agents[i].alive && w->agents[i].species == EVO_PREY && skip-- == 0) return &w->agents[i];
    return NULL;
}

static int check_distribution(void){
    evo_world* w = make_world(false);
    if(!w) return 0;
    evo_genome base = test_prey(w, 0)->g;
    base.size = base.sight = 1.0;
    base.muscle = base.wiring = 0.5;
    base.mutation = 0.05;
    uint64_t rng = 934057;
    double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
    int lower = 0, upper = 0, n = 100000;
    for(int i = 0; i < n; i++){
        evo_genome g = base;
        mutate_immigrant(&g, 0.05, 0.002, &rng, true);
        double x = (g.muscle - base.muscle) / 0.05;
        double y = (g.wiring - base.wiring) / 0.05;
        sx += x; sy += y; sxx += x*x; syy += y*y; sxy += x*y;
        if(x < -1.96) lower++;
        if(x > 1.96) upper++;
    }
    double mx = sx / n, my = sy / n;
    double vx = sxx / n - mx*mx, vy = syy / n - my*my;
    double corr = (sxy / n - mx*my) / sqrt(vx*vy);
    int ok = lower > 2200 && lower < 2800 && upper > 2200 && upper < 2800 && fabs(mx) < 0.02
          && vx > 0.96 && vx < 1.04 && fabs(corr) < 0.02;
    printf("Normalverteilung: %d / %d ausserhalb +/-1.96 Standardabweichungen\n", lower + upper, n);
    uint64_t r1 = 747, r2 = 747, r0 = 747;
    evo_genome small = base, large = base, unchanged = base;
    mutate_immigrant(&small, 0.01, 0.002, &r1, true);
    mutate_immigrant(&large, 0.02, 0.002, &r2, true);
    mutate_immigrant(&unchanged, 0.0, 0.002, &r0, true);
    ok = ok && fabs((large.muscle - base.muscle) - 2.0 * (small.muscle - base.muscle)) < 1e-12
            && fabs((large.sight - base.sight) - 2.0 * (small.sight - base.sight)) < 1e-12
            && same_genome(&base, &unchanged);
    evo_destroy(w);
    return ok;
}

static int check_genes(void){
    evo_world* w = make_world(false);
    if(!w) return 0;
    evo_genome base = test_prey(w, 0)->g;
    base.size = base.sight = 1.0; base.muscle = base.wiring = 0.5;
    base.threshold = base.invest = base.hebb_rate = 0.5;
    base.fertility = 100.0; base.mutation = 0.1; base.tolerance = 1.0;
    base.mut_weights = 200.0; base.mut_sigma = 0.3; base.mut_struct = 100.0;
    base.arch_prob = 0.5; base.arch_step = 5.0; base.arch_noise = 0.3;
    base.hebb_mut = 0.002; base.hebb_clip = 3.0;
    for(int k = 0; k < 4; k++) base.hebb[k] = 0.0;
    for(int k = 0; k < 3; k++) base.look[k] = base.pref[k] = 0.5;
    evo_genome g = base;
    uint64_t rng = 1245;
    mutate_immigrant(&g, 0.01, 0.002, &rng, true);
    double before[EVO_GENES], after[EVO_GENES];
    genome_values(&base, before); genome_values(&g, after);
    int ok = 1;
    for(int k = 0; k <= 28; k++) if(k != 7 && before[k] == after[k]) ok = 0;
    evo_genome fixed = base;
    rng = 1245;
    mutate_immigrant(&fixed, 0.01, 0.002, &rng, false);
    genome_values(&fixed, after);
    for(int k = 21; k <= 28; k++) if(before[k] != after[k]) ok = 0;
    g = base; rng = 1357;
    mutate_immigrant(&g, 20.0, 0.002, &rng, true);
    ok = ok && valid_genome(&g) && g.sexual != base.sexual && g.grass_precision != base.grass_precision;
    evo_destroy(w);
    return ok;
}

// 0: Kopie, 1: keine Geburt im Zeitfenster, 2: ausgestorben.
static int check_source(int mode){
    evo_world* w = make_world(false);
    if(!w) return 0;
    evo_agent* source = test_prey(w, 0);
    source->g.size = 2.0;
    source->g.mutation = 0.1;
    source->h[0] = 0.75f;
    w->eff.evo_min_prey = 2;
    if(mode == 2){ kill(w, source, 2); w->eff.evo_min_prey = 1; }
    w->step = mode == 1 ? w->eff.evo_epoch_steps + 1 : 0;
    uint64_t rng = w->rng;
    evo_genome expected;
    if(mode != 0) expected = default_genome(w, EVO_PREY, &rng);
    else {
        (void)urand(&rng);
        expected = source->g;
    }
    mutate_immigrant(&expected, expected.mutation, gm_hebb_mut(w, &expected), &rng, true);
    immigrate(w);
    evo_agent* immigrant = test_prey(w, mode == 2 ? 0 : 1);
    int ok = immigrant && valid_genome(&immigrant->g) && same_genome(&expected, &immigrant->g)
          && immigrant->born.L.input == immigrant->g.inputs && immigrant->h[0] == 0.0f;
    if(immigrant){
        const nn_layout* L = &immigrant->born.L;
        for(int o = 0; o < L->output; o++){
            int connected = 0;
            for(int m = 0; m < L->memory; m++) if(NN_W_OUT(L, &immigrant->born, o, m) != 0.0) connected = 1;
            ok = ok && connected;
        }
    }
    evo_destroy(w);
    return ok;
}

static int check_birth(void){
    evo_world* w = make_world(false);
    if(!w) return 0;
    evo_agent* parent = test_prey(w, 0);
    parent->g.mutation = 0.1;
    parent->energy = 1.0;
    w->eff.evo_min_birth_energy = 0.0;
    birth_job j = {0};
    j.ia = (int)(parent - w->agents);
    j.ib = -1;
    j.rng = 9967;
    uint64_t rng = j.rng;
    evo_genome expected = parent->g;
    double sigma = expected.mutation;
    mutate_genome(&expected, sigma, &rng, true);
    mutate_hebb_rate(&expected, sigma, gm_hebb_mut(w, &expected), &rng);
    plan_birth(w, &j);
    int ok = j.viable && same_genome(&expected, &j.g);
    evo_destroy(w);
    return ok;
}

static int check_quarters(void){
    evo_world* w = make_world(true);
    if(!w) return 0;
    int ok = 1;
    for(int q = 0; q < 4; q++){
        evo_world* c = w->quarter_worlds[q];
        evo_agent* parent = test_prey(c, 0);
        if(!parent){ ok = 0; break; }
        parent->g.size = 0.5 + q;
        parent->g.mutation = 0.0;
        c->eff.evo_min_prey = 2;
        immigrate(c);
        evo_agent* immigrant = test_prey(c, 1);
        ok = ok && immigrant && immigrant->g.size == parent->g.size;
    }
    evo_destroy(w);
    return ok;
}

int main(void){
    if(!check_distribution()){ fprintf(stderr, "Normalverteilung oder Streuung fehlgeschlagen\n"); return 1; }
    if(!check_genes()){ fprintf(stderr, "Gengrenzen oder einzelne Gene fehlgeschlagen\n"); return 1; }
    if(!check_source(0)){ fprintf(stderr, "Kopierter Zuwanderer fehlgeschlagen\n"); return 1; }
    if(!check_source(1) || !check_source(2)){ fprintf(stderr, "Frischer Zuwanderer fehlgeschlagen\n"); return 1; }
    if(!check_birth()){ fprintf(stderr, "Geburtsmutation fehlgeschlagen\n"); return 1; }
    if(!check_quarters()){ fprintf(stderr, "Vierteltrennung fehlgeschlagen\n"); return 1; }
    puts("Zuwanderung: Verteilung, Quellen, Geburt und Viertel OK");
    return 0;
}
