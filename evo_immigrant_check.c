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
    ok = ok && valid_genome(&g) && g.grass_precision != base.grass_precision;
    evo_destroy(w);
    return ok;
}

static int check_sexual_distribution(void){
    evo_world* w = make_world(false);
    if(!w) return 0;
    evo_genome base = test_prey(w, 0)->g;
    const double strength[] = {0.0, 0.0001, 0.05, 1.0, 20.0};
    const int minimum[] = {0, 140, 850, 9700, 9700};
    const int maximum[] = {0, 260, 1150, 10300, 10300};
    int ok = 1;
    for(int k = 0; k < 5; k++){
        for(int initial = 0; initial < 2; initial++){
            uint64_t rng = 13452;
            int flips = 0;
            for(int i = 0; i < 20000; i++){
                evo_genome g = base;
                g.sexual = initial != 0;
                mutate_immigrant(&g, strength[k], 0.002, &rng, false);
                if(g.sexual != (initial != 0)) flips++;
            }
            if(flips < minimum[k] || flips > maximum[k]){
                fprintf(stderr, "Fortpflanzungswechsel bei Staerke %.4f: %d / 20000\n", strength[k], flips);
                ok = 0;
            }
        }
    }
    evo_destroy(w);
    return ok;
}

static int check_asexual_immigrant(bool fresh){
    evo_world* w = make_world(false);
    if(!w) return 0;
    evo_agent* source = test_prey(w, 0);
    source->g.sexual = true;
    source->g.mutation = 1.0;
    w->eff.evo_mutation_start = 1.0;
    w->eff.evo_sexual_start = 0.0;
    w->eff.evo_min_prey = 6;
    w->step = fresh ? w->eff.evo_epoch_steps + 1 : 0;
    immigrate(w);
    evo_agent* mutant = NULL;
    for(int i = 0; i < w->count; i++){
        evo_agent* a = &w->agents[i];
        a->since_birth_given = 0;
        if(a->alive && a->species == EVO_PREY && a != source && !a->g.sexual) mutant = a;
    }
    int ok = mutant != NULL;
    if(mutant){
        w->eff.evo_mate_output = true;
        mutant->mate_pending = false;
        mutant->g.threshold = 0.05;
        mutant->g.invest = 0.95;
        mutant->since_birth_given = (long long)ceil(mutant->g.fertility);
        mutant->energy = 0.0;
        ok = ok && !fertile(w, mutant);
        mutant->energy = evo_capacity(w, mutant);
        ok = ok && !fertile(w, mutant);
        mutant->mate_pending = true;
        ok = ok && fertile(w, mutant);
        w->eff.evo_invest_output = false;
        w->eff.evo_min_birth_energy = 0.01;
        long long births = w->st[EVO_PREY].births;
        reproduce(w);
        ok = ok && w->st[EVO_PREY].births == births + 1 && mutant->children == 1;
    }
    evo_destroy(w);
    return ok;
}

static int check_shape_distribution(void){
    uint64_t rng = 88299;
    int up = 0, large = 0, both = 0, other = 0, small_up = 0, inputs_up = 0;
    for(int k = 0; k < 10000; k++){
        nn_layout shape = {0};
        shape.input = EVO_CORE_INPUT; shape.hidden = shape.layers = shape.memory = 1; shape.output = 2;
        int inputs = EVO_CORE_INPUT;
        immigrant_shape(&shape, &inputs, 1.0, &rng);
        if(shape.hidden > 1) up++;
        if(shape.hidden >= 5) large++;
        if(shape.memory > 1) other++;
        if(shape.hidden > 1 && shape.memory > 1) both++;
        if(shape.hidden < 1 || shape.hidden > 5 || shape.layers < 1 || shape.layers > 5
           || shape.memory < 1 || shape.memory > 5) return 0;
    }
    rng = 88299;
    for(int k = 0; k < 10000; k++){
        nn_layout shape = {0};
        shape.input = EVO_CORE_INPUT; shape.hidden = shape.layers = shape.memory = 1; shape.output = 2;
        int inputs = immigrant_count(EVO_CORE_INPUT, 0.05, EVO_CORE_INPUT, EVO_INPUT, &rng);
        if(inputs > EVO_CORE_INPUT) inputs_up++;
        immigrant_shape(&shape, &inputs, 0.05, &rng);
        if(shape.hidden > 1) small_up++;
    }
    double expected_both = (double)up * other / 10000.0;
    int ok = up > 3500 && up < 4500 && large > 300 && large < 500
          && small_up > 1000 && small_up < 1600 && inputs_up > 2500 && inputs_up < 3700
          && fabs(both - expected_both) < 150.0;
    rng = 27;
    nn_layout shape = {0};
    shape.input = EVO_CORE_INPUT; shape.hidden = shape.layers = shape.memory = 1; shape.output = 2;
    int inputs = EVO_CORE_INPUT;
    immigrant_shape(&shape, &inputs, 0.0, &rng);
    ok = ok && shape.hidden == 1 && shape.layers == 1 && shape.memory == 1 && inputs == EVO_CORE_INPUT;
    rng = 8192;
    for(int k = 0; k < 10000; k++){
        shape.input = EVO_CORE_INPUT; shape.hidden = 100; shape.layers = 2; shape.memory = 8; shape.output = 2;
        inputs = immigrant_count(EVO_CORE_INPUT, 100.0, EVO_CORE_INPUT, EVO_INPUT, &rng);
        long long old = immigrant_param_count(shape.input, shape.hidden, shape.layers, shape.memory, shape.output);
        immigrant_shape(&shape, &inputs, 100.0, &rng);
        long long size = immigrant_param_count(inputs, shape.hidden, shape.layers, shape.memory, shape.output);
        if(size > 2 * old || size > INT_MAX) return 0;
    }
    printf("Netzform: %d / 10000 > 1 Neuron, %d mit 5 Neuronen; schwach: %d > 1\n", up, large, small_up);
    return ok;
}

static int check_arch_source(bool fresh){
    evo_world* w = make_world(false);
    if(!w) return 0;
    evo_agent* source = test_prey(w, 0);
    nn_reshape(&source->born, NULL, 1, 1, 1);
    ensure_output_connections(w, &source->born);
    spawn_finish(source);
    source->h[0] = 0.75f;
    source->g.mutation = 1.0;
    w->eff.nn_hidden = w->eff.nn_layers = w->eff.nn_memory = 1;
    w->eff.evo_mutation_start = 1.0;
    w->eff.evo_arch_mutation = 0.0;
    w->eff.evo_genetic_mutation = false;
    w->eff.evo_weight_mutations = w->eff.evo_struct_mutations = 0.0;
    w->eff.evo_min_prey = 2;
    w->step = fresh ? w->eff.evo_epoch_steps + 1 : 0;
    uint64_t rng = w->rng;
    evo_genome expected;
    nn_layout shape = {0};
    if(fresh){
        expected = default_genome(w, EVO_PREY, &rng);
        shape.input = expected.inputs; shape.hidden = shape.layers = shape.memory = 1;
        shape.output = evo_output_count(&w->eff);
    } else {
        (void)urand(&rng);
        expected = source->g;
        shape = source->born.L;
    }
    double sigma = expected.mutation;
    mutate_immigrant(&expected, sigma, gm_hebb_mut(w, &expected), &rng, false);
    immigrant_shape(&shape, &expected.inputs, sigma, &rng);
    immigrate(w);
    evo_agent* a = test_prey(w, 1);
    int ok = a && same_genome(&expected, &a->g) && a->born.L.input == expected.inputs
          && a->born.L.hidden == shape.hidden && a->born.L.layers == shape.layers
          && a->born.L.memory == shape.memory && a->brain.L.hidden == shape.hidden
          && a->brain.L.layers == shape.layers && a->brain.L.memory == shape.memory
          && a->h_cap >= shape.memory && a->h[0] == 0.0f
          && (shape.hidden > 1 || shape.layers > 1 || shape.memory > 1);
    if(a){
        for(int o = 0; o < a->born.L.output; o++){
            int connected = 0;
            for(int m = 0; m < a->born.L.memory; m++) if(NN_W_OUT(&a->born.L, &a->born, o, m) != 0.0) connected = 1;
            ok = ok && connected;
        }
    }
    evo_destroy(w);
    return ok;
}

static int check_weight_inheritance(void){
    evo_world* w = make_world(false);
    if(!w) return 0;
    evo_agent* source = test_prey(w, 0);
    source->g.mutation = 0.0;
    source->h[0] = 0.75f;
    w->eff.evo_genetic_mutation = false;
    w->eff.evo_weight_mutations = w->eff.evo_struct_mutations = 0.0;
    w->eff.evo_arch_mutation = 0.0;
    w->eff.evo_min_prey = 2;
    immigrate(w);
    evo_agent* a = test_prey(w, 1);
    int ok = a && a->born.L.param_count == source->born.L.param_count
          && a->born.L.hidden == source->born.L.hidden && a->born.L.layers == source->born.L.layers
          && a->born.L.memory == source->born.L.memory && a->h[0] == 0.0f;
    if(ok) ok = memcmp(a->born.p, source->born.p, sizeof(double) * (size_t)a->born.L.param_count) == 0;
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
        parent->g.sexual = (q & 1) != 0;
        nn_reshape(&parent->born, NULL, 1 + q, 1, 1);
        ensure_output_connections(c, &parent->born);
        spawn_finish(parent);
        c->eff.evo_min_prey = 2;
        immigrate(c);
        evo_agent* immigrant = test_prey(c, 1);
        ok = ok && immigrant && immigrant->g.size == parent->g.size && immigrant->g.sexual == parent->g.sexual
             && immigrant->born.L.hidden == 1 + q && immigrant->born.L.layers == 1 && immigrant->born.L.memory == 1;
    }
    evo_destroy(w);
    return ok;
}

static int neurons(const evo_agent* a){
    const nn_layout* L = &a->born.L;
    return L->input + L->hidden * L->layers + L->memory + L->output;
}

static int valid_limited_prey(const evo_world* w, const evo_agent* a){
    const nn_layout* L = &a->born.L;
    int ok = a->g.inputs == L->input && L->input >= EVO_CORE_INPUT
          && L->hidden >= 1 && L->layers >= 1 && L->memory >= 1
          && neurons(a) <= prey_neuron_limit(&w->eff, a->g.size);
    for(int o = 0; o < L->output; o++){
        int connected = 0;
        for(int m = 0; m < L->memory; m++) if(NN_W_OUT(L, &a->born, o, m) != 0.0) connected = 1;
        ok = ok && connected;
    }
    return ok;
}

static int check_size_neuron_budget(void){
    sim_config c;
    cfg_defaults(&c);
    int ok = !c.evo_prey_size_neurons;
    const cfg_param* opt = cfg_param_find("evo_prey_size_neurons");
    const cfg_param* low = cfg_param_find("evo_prey_neurons_min");
    const cfg_param* high = cfg_param_find("evo_prey_neurons_max");
    ok = ok && opt && low && high && opt->apply == CFG_RESTART && low->apply == CFG_RESTART && high->apply == CFG_RESTART;
    c.evo_prey_neurons_min = 1;
    cfg_validate(&c);
    ok = ok && c.evo_prey_neurons_min == 11;
    c.evo_prey_size_neurons = true;
    c.evo_prey_neurons_min = 20;
    c.evo_prey_neurons_max = 100;
    ok = ok && prey_neuron_limit(&c, 0.1) == 20 && prey_neuron_limit(&c, 0.2) == 20
          && prey_neuron_limit(&c, 2.6) == 60 && prey_neuron_limit(&c, 5.0) == 100
          && prey_neuron_limit(&c, 6.0) == 100 && prey_neuron_limit(&c, 1.4) == 40
          && prey_neuron_limit(&c, 1.399) == 39;
    c.evo_prey_neurons_min = 100; c.evo_prey_neurons_max = 20;
    ok = ok && prey_neuron_limit(&c, 2.6) == 60 && prey_neuron_limit(&c, 5.0) == 20;
    nn_layout shape = nn_make_layout(40, 8, 3, 8), old = shape;
    shape.output = old.output = 4;
    c.evo_prey_neurons_min = c.evo_prey_neurons_max = 11;
    limit_prey_shape(&c, EVO_PREY, 1.0, &shape);
    ok = ok && shape.input == 5 && shape.hidden == 1 && shape.layers == 1 && shape.memory == 1;
    for(int inputs = EVO_CORE_INPUT; inputs <= EVO_INPUT; inputs += 7){
        for(int budget = 11; budget < 50; budget++){
            c.evo_prey_neurons_min = c.evo_prey_neurons_max = budget;
            shape = nn_make_layout(inputs, 9, 7, 13);
            shape.output = 4;
            limit_prey_shape(&c, EVO_PREY, 1.0, &shape);
            ok = ok && shape.input >= EVO_CORE_INPUT && shape.hidden >= 1 && shape.layers >= 1
                 && shape.memory >= 1
                 && shape.input + shape.hidden * shape.layers + shape.memory + shape.output <= budget;
        }
    }
    shape = old;
    limit_prey_shape(&c, EVO_HUNTER, 1.0, &shape);
    ok = ok && shape.input == old.input && shape.hidden == old.hidden && shape.layers == old.layers && shape.memory == old.memory;
    c.evo_prey_size_neurons = false;
    limit_prey_shape(&c, EVO_PREY, 1.0, &shape);
    ok = ok && shape.input == old.input && shape.hidden == old.hidden && shape.layers == old.layers && shape.memory == old.memory;

    c.evo_mode = true; c.evo_prey_size_neurons = true;
    c.evo_prey_neurons_min = c.evo_prey_neurons_max = 11;
    c.evo_mate_output = c.evo_invest_output = true;
    c.evo_start_prey = c.evo_start_hunters = 1;
    c.evo_min_prey = c.evo_min_hunters = 0;
    c.evo_max_agents = 16; c.evo_grid = 8;
    c.nn_hidden = c.nn_memory = 8; c.nn_layers = 2;
    cfg_validate(&c);
    evo_world* w = evo_create(&c, 19);
    if(!w) return 0;
    evo_agent* parent = test_prey(w, 0);
    evo_agent* hunter = NULL;
    for(int i = 0; i < w->count; i++) if(w->agents[i].species == EVO_HUNTER) hunter = &w->agents[i];
    ok = ok && parent && hunter && valid_limited_prey(w, parent) && neurons(hunter) > 11;
    if(parent){
        for(int gene_rates = 0; gene_rates < 2; gene_rates++){
            w->eff.evo_gene_rates = gene_rates != 0;
            w->eff.evo_arch_mutation = 1.0;
            w->eff.evo_arch_step = 10;
            for(int i = 0; i < 50; i++){
                mutate_arch_evo(w, &parent->born, &parent->g, EVO_PREY);
                ensure_output_connections(w, &parent->born);
                ok = ok && valid_limited_prey(w, parent);
            }
        }
        w->eff.evo_gene_rates = false;
        parent->g.sexual = false;
        parent->g.fertility = parent->g.threshold = 0.0;
        parent->g.mutation = 0.0;
        parent->g.inputs = 40;
        parent->mate_pending = true;
        parent->energy = 1.0;
        w->eff.evo_min_birth_energy = 0.0;
        w->eff.evo_arch_mutation = 1.0;
        w->eff.evo_arch_step = 10;
        reproduce(w);
        evo_agent* child = test_prey(w, 1);
        ok = ok && child && valid_limited_prey(w, child);
        w->eff.evo_min_prey = 3;
        immigrate(w);
        evo_agent* copy = test_prey(w, 2);
        ok = ok && copy && valid_limited_prey(w, copy);
        w->eff.evo_min_prey = 4;
        w->step = w->eff.evo_epoch_steps + 1;
        immigrate(w);
        evo_agent* fresh = test_prey(w, 3);
        ok = ok && fresh && valid_limited_prey(w, fresh);
        if(child){
            for(int i = 0; i < w->count; i++)
                if(w->agents[i].alive && w->agents[i].species == EVO_PREY) w->agents[i].mate_pending = false;
            parent->g.sexual = child->g.sexual = true;
            parent->g.tolerance = child->g.tolerance = 2.0;
            parent->g.fertility = child->g.fertility = 0.0;
            parent->g.threshold = child->g.threshold = 0.0;
            parent->pos[0] = child->pos[0] = w->eff.border_length * 0.5;
            parent->pos[1] = child->pos[1] = w->eff.border_length * 0.5;
            parent->energy = child->energy = 1.0;
            parent->mate_pending = child->mate_pending = true;
            build_grid(w);
            reproduce(w);
            evo_agent* sexual_child = test_prey(w, 4);
            ok = ok && sexual_child && valid_limited_prey(w, sexual_child);
        }
    }
    evo_destroy(w);
    c.evo_isolated_quarters = true;
    c.evo_start_prey = c.evo_start_hunters = 4;
    w = evo_create(&c, 19);
    if(!w) return 0;
    for(int q = 0; q < 4; q++){
        evo_world* quarter = w->quarter_worlds[q];
        evo_agent* prey = test_prey(quarter, 0);
        ok = ok && prey && valid_limited_prey(quarter, prey);
    }
    evo_destroy(w);
    c.evo_isolated_quarters = false;
    c.evo_start_prey = c.evo_start_hunters = 1;
    c.evo_prey_size_neurons = false;
    w = evo_create(&c, 19);
    if(!w) return 0;
    parent = test_prey(w, 0);
    ok = ok && parent && neurons(parent) > 11;
    evo_destroy(w);
    return ok;
}

static int check_hunter_pumping(void){
    sim_config c;
    cfg_defaults(&c);
    const cfg_param* opt = cfg_param_find("evo_hunter_pumping");
    int ok = opt && opt->apply == CFG_RESTART && !c.evo_hunter_pumping;
    ok = ok && pump_mass(-1.0) == EVO_SIZE_MIN && pump_mass(1.0) == EVO_SIZE_MAX
         && fabs(pump_mass(0.0) - 2.6) < 1e-12 && pump_mass(-2.0) == EVO_SIZE_MIN
         && pump_mass(2.0) == EVO_SIZE_MAX;
    for(int mate = 0; mate < 2; mate++) for(int invest = 0; invest < 2; invest++){
        c.evo_mate_output = mate != 0;
        c.evo_invest_output = invest != 0;
        c.evo_hunter_pumping = true;
        int base = 2 + mate + invest;
        ok = ok && evo_pump_index(&c, EVO_HUNTER) == base && evo_pump_index(&c, EVO_PREY) == -1
             && species_output_count(&c, EVO_HUNTER) == base + 1
             && species_output_count(&c, EVO_PREY) == base
             && evo_mate_index(&c) == (mate ? 2 : -1)
             && evo_invest_index(&c) == (invest ? 2 + mate : -1);
    }
    c.evo_mode = true; c.evo_hunter_pumping = true;
    c.evo_mate_output = c.evo_invest_output = false;
    c.evo_start_prey = c.evo_start_hunters = 1;
    c.evo_min_prey = c.evo_min_hunters = 0;
    c.evo_max_agents = 16; c.evo_grid = 8;
    c.evo_action_noise = c.evo_cost_base = c.evo_cost_move = c.evo_cost_turn = 0.0;
    c.evo_cost_sight = c.evo_cost_neuron = c.evo_cost_synapse = 0.0;
    c.evo_world_drift = c.evo_world_drift_all = false;
    cfg_validate(&c);
    evo_world* w = evo_create(&c, 43);
    if(!w) return 0;
    evo_agent* h = NULL;
    for(int i = 0; i < w->count; i++) if(w->agents[i].species == EVO_HUNTER) h = &w->agents[i];
    evo_agent* p = test_prey(w, 0);
    if(!h || !p){ evo_destroy(w); return 0; }
    ok = ok && h->born.L.output == 3 && p->born.L.output == 2 && h->pump_size == h->g.size;
    h->pos[0] = h->pos[1] = 100.0;
    p->pos[0] = p->pos[1] = 500.0;
    h->g.fertility = p->g.fertility = 1e7;
    h->energy = 1.0;
    int pi = evo_pump_index(&w->eff, EVO_HUNTER);
    for(int m = 0; m < h->brain.L.memory; m++) NN_W_OUT(&h->brain.L, &h->brain, pi, m) = 0.0f;
    NN_B_OUT(&h->brain.L, &h->brain, pi) = 0.0f;
    evo_step(w);
    ok = ok && fabs(evo_mass(h) - 2.6) < 1e-6 && h->energy == 1.0 && h->g.size == 1.0;
    evo_agent reference = *h;
    reference.pump_size = 0.0;
    reference.g.size = evo_mass(h);
    ok = ok && fabs(evo_radius(w, h) - evo_radius(w, &reference)) < 1e-12
         && fabs(evo_capacity(w, h) - evo_capacity(w, &reference)) < 1e-12
         && fabs(evo_top_speed(w, h) - evo_top_speed(w, &reference)) < 1e-12
         && fabs(evo_agility(w, h) - evo_agility(w, &reference)) < 1e-12;
    NN_B_OUT(&h->brain.L, &h->brain, pi) = -20.0f;
    evo_step(w);
    ok = ok && fabs(evo_mass(h) - EVO_SIZE_MIN) < 1e-6 && h->energy == 1.0
         && h->energy > evo_capacity(w, h) && fabs(h->log_size - log(evo_mass(h))) < 1e-12;
    p->pos[0] = h->pos[0]; p->pos[1] = h->pos[1];
    w->eff.evo_predation_size_ratio = 1.0;
    build_grid(w);
    ok = ok && find_prey(w, h) == -1;
    NN_B_OUT(&h->brain.L, &h->brain, pi) = 20.0f;
    p->pos[0] = p->pos[1] = 500.0;
    evo_step(w);
    ok = ok && fabs(evo_mass(h) - EVO_SIZE_MAX) < 1e-6 && h->energy == 1.0;
    p->pos[0] = h->pos[0]; p->pos[1] = h->pos[1];
    build_grid(w);
    ok = ok && find_prey(w, h) >= 0;
    h->pump_size = EVO_SIZE_MIN; h->log_size = log(h->pump_size);
    w->eff.evo_predation_size_ratio = 10.0;
    hunt(w);
    ok = ok && !p->alive && h->energy == 1.0;
    h->g.size = EVO_SIZE_MIN;
    h->g.sexual = false;
    h->g.fertility = h->g.threshold = h->g.mutation = 0.0;
    h->g.invest = 0.9;
    h->since_birth_given = 1;
    w->eff.evo_min_birth_energy = 0.0;
    w->eff.evo_arch_mutation = 0.0;
    reproduce(w);
    evo_agent* child = NULL;
    for(int i = 0; i < w->count; i++)
        if(w->agents[i].alive && w->agents[i].species == EVO_HUNTER && &w->agents[i] != h) child = &w->agents[i];
    ok = ok && child && child->born.L.output == 3 && child->pump_size == child->g.size
         && child->energy > evo_capacity(w, child)
         && fabs(h->energy + child->energy - (1.0 - 0.9 * w->eff.evo_birth_overhead)) < 1e-10;
    w->eff.evo_min_hunters = 3;
    immigrate(w);
    w->eff.evo_min_hunters = 4;
    w->step += w->eff.evo_epoch_steps + 1;
    immigrate(w);
    ok = ok && w->alive_n[EVO_HUNTER] == 4;
    for(int i = 0; i < w->count; i++){
        evo_agent* a = &w->agents[i];
        if(!a->alive || a->species != EVO_HUNTER) continue;
        ok = ok && a->born.L.output == 3 && a->pump_size > 0.0;
        int connected = 0;
        for(int m = 0; m < a->born.L.memory; m++) if(NN_W_OUT(&a->born.L, &a->born, pi, m) != 0.0) connected = 1;
        ok = ok && connected;
    }
    evo_destroy(w);
    c.evo_hunter_pumping = false;
    w = evo_create(&c, 43);
    if(!w) return 0;
    h = NULL;
    for(int i = 0; i < w->count; i++) if(w->agents[i].species == EVO_HUNTER) h = &w->agents[i];
    ok = ok && h && h->pump_size == 0.0 && h->born.L.output == 2 && evo_mass(h) == h->g.size;
    evo_destroy(w);
    return ok;
}

int main(void){
    if(!check_hunter_pumping()){ fprintf(stderr, "Hunter-Pumpen fehlgeschlagen\n"); return 1; }
    if(!check_size_neuron_budget()){ fprintf(stderr, "Groessenabhaengige Prey-Neuronengrenze fehlgeschlagen\n"); return 1; }
    if(!check_distribution()){ fprintf(stderr, "Normalverteilung oder Streuung fehlgeschlagen\n"); return 1; }
    if(!check_genes()){ fprintf(stderr, "Gengrenzen oder einzelne Gene fehlgeschlagen\n"); return 1; }
    if(!check_asexual_immigrant(true)){ fprintf(stderr, "Frische asexuelle Zuwanderung fehlgeschlagen\n"); return 1; }
    if(!check_asexual_immigrant(false)){ fprintf(stderr, "Kopierte asexuelle Zuwanderung fehlgeschlagen\n"); return 1; }
    if(!check_sexual_distribution()){ fprintf(stderr, "Fortpflanzungswechsel fehlgeschlagen\n"); return 1; }
    if(!check_shape_distribution()){ fprintf(stderr, "Netzform-Verteilung fehlgeschlagen\n"); return 1; }
    if(!check_source(0)){ fprintf(stderr, "Kopierter Zuwanderer fehlgeschlagen\n"); return 1; }
    if(!check_source(1) || !check_source(2)){ fprintf(stderr, "Frischer Zuwanderer fehlgeschlagen\n"); return 1; }
    if(!check_arch_source(false) || !check_arch_source(true)){ fprintf(stderr, "Netzform der Zuwanderer fehlgeschlagen\n"); return 1; }
    if(!check_weight_inheritance()){ fprintf(stderr, "Netzvererbung fehlgeschlagen\n"); return 1; }
    if(!check_birth()){ fprintf(stderr, "Geburtsmutation fehlgeschlagen\n"); return 1; }
    if(!check_quarters()){ fprintf(stderr, "Vierteltrennung fehlgeschlagen\n"); return 1; }
    puts("Zuwanderung: Verteilung, Quellen, Geburt und Viertel OK");
    return 0;
}
