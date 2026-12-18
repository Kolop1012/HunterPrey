// gcc -O2 -fopenmp evo_rates_check.c Model/NeuralLogic.c Model/Config.c -o evo_rates_check.exe -lm
// Prueft die eigene Mutationsrate je Gen (evo_gene_rates).
#include "Model/Evolution.c"

static int failures = 0;
#define CHECK(cond, msg) do { if(!(cond)){ printf("  FEHLER: %s\n", msg); failures++; } } while(0)

static evo_world* make_world(int prey){
    sim_config c;
    cfg_defaults(&c);
    c.evo_mode = true;
    c.evo_start_prey = prey;
    c.evo_start_hunters = 1;
    c.evo_min_prey = c.evo_min_hunters = 0;
    c.evo_max_agents = 64;
    c.evo_grid = 8;
    c.nn_hidden = c.nn_memory = 4;
    c.nn_layers = 1;
    c.evo_gene_rates = true;
    c.evo_rate_mutation = 0.2;
    cfg_validate(&c);
    return evo_create(&c, 77);
}

static evo_agent* test_prey(evo_world* w, int skip){
    for(int i = 0; i < w->count; i++)
        if(w->agents[i].alive && w->agents[i].species == EVO_PREY && skip-- == 0) return &w->agents[i];
    return NULL;
}

static void stats(const double* v, int n, double* mean, double* sd){
    double m = 0.0, q = 0.0;
    for(int i = 0; i < n; i++) m += v[i];
    m /= n;
    for(int i = 0; i < n; i++) q += (v[i] - m) * (v[i] - m);
    *mean = m; *sd = sqrt(q / (n - 1));
}

static void check_rates_neutral_and_scaling(void){
    enum { N = 6000 };
    evo_world* w = make_world(1);
    for(int i = 0; i < 200; i++){
        uint64_t r1 = 5 + i, r2 = 77 + i, r3 = 77 + i, r4 = 77 + i;
        evo_genome base = default_genome(w, EVO_PREY, &r1), x = base, y = base, z = base;
        // Rate 1 und Faktor 0 oder aus (-1): gleiche Gene wie ohne Raten
        mutate_genome(&x, 0.05, &r2, true);
        mutate_genome_r(&y, 0.05, &r3, true, 0.0);
        mutate_genome_r(&z, 0.05, &r4, true, -1.0);
        double vx[EVO_GENES], vy[EVO_GENES], vz[EVO_GENES];
        genome_values(&x, vx); genome_values(&y, vy); genome_values(&z, vz);
        int same = 1;
        for(int k = 0; k < EVO_GENES; k++) same = same && vx[k] == vy[k] && vx[k] == vz[k];
        CHECK(same && x.inputs == y.inputs && r2 == r4, "Raten 1 = Verhalten ohne Raten");
    }
    uint64_t rng = 9;
    double lo[N], hi[N];
    for(int i = 0; i < N; i++){
        evo_genome g = default_genome(w, EVO_PREY, &rng), h = g;
        g.rate[0] = 0.05; h.rate[0] = 5.0;
        mutate_genome_r(&g, 0.05, &rng, false, 0.0);
        mutate_genome_r(&h, 0.05, &rng, false, 0.0);
        lo[i] = log(g.size); hi[i] = log(h.size);
    }
    double m, sl, sh;
    stats(lo, N, &m, &sl); stats(hi, N, &m, &sh);
    printf("  Streuung log(size): Rate 0.05 -> %.4f, Rate 5 -> %.4f (erwartet %.4f / %.4f)\n", sl, sh, 0.0025, 0.25);
    CHECK(fabs(sl - 0.0025) < 0.0005 && fabs(sh - 0.25) < 0.02, "Streuung folgt sigma x Rate");
    evo_destroy(w);
}

static void check_rate_mutation_normal(void){
    enum { N = 20000 };
    static double r0[N], r1[N];
    evo_world* w = make_world(1);
    uint64_t rng = 11;
    for(int i = 0; i < N; i++){
        evo_genome g = default_genome(w, EVO_PREY, &rng);
        mutate_genome_r(&g, 0.05, &rng, false, 0.2);
        r0[i] = g.rate[0]; r1[i] = g.rate[1];
    }
    double m0, s0, m1, s1;
    stats(r0, N, &m0, &s0); stats(r1, N, &m1, &s1);
    double cov = 0.0;
    for(int i = 0; i < N; i++) cov += (r0[i] - m0) * (r1[i] - m1);
    double corr = cov / (N - 1) / (s0 * s1);
    printf("  Raten: Mittel %.3f, Std %.3f, Korrelation zweier Raten %.3f\n", m0, s0, corr);
    CHECK(fabs(m0 - 1.0) < 0.01 && fabs(s0 - 0.2) < 0.01, "Raten normalverteilt um den Elternwert mit Std rate_mut");
    CHECK(fabs(corr) < 0.03, "Raten unabhaengig");
    // keine Gen-Rate mutiert ohne Schalter
    evo_genome g = default_genome(w, EVO_PREY, &rng);
    mutate_genome(&g, 0.05, &rng, false);
    int same = 1;
    for(int k = 0; k < EVO_RATE_COUNT; k++) same = same && g.rate[k] == 1.0;
    CHECK(same, "ohne Schalter bleiben die Raten 1");
    // Grenzen, kein Aufschaukeln
    evo_genome e = default_genome(w, EVO_PREY, &rng);
    for(int i = 0; i < 20000; i++) mutate_genome_r(&e, 0.05, &rng, true, 2.0);
    int ok = 1;
    for(int k = 0; k < EVO_RATE_COUNT; k++) ok = ok && isfinite(e.rate[k]) && e.rate[k] >= EVO_RATE_MIN && e.rate[k] <= EVO_RATE_MAX;
    CHECK(ok, "Raten bleiben in 0.01 .. 20");
    evo_destroy(w);
}

static void check_discrete(void){
    enum { N = 40000 };
    evo_world* w = make_world(1);
    uint64_t rng = 13;
    int flips = 0, flips_base = 0, inputs_changed = 0;
    for(int i = 0; i < N; i++){
        evo_genome g = default_genome(w, EVO_PREY, &rng), h = g;
        g.inputs = 20; h.inputs = 20;
        g.rate[7] = 4.0; g.rate[29] = 4.0;
        mutate_genome_r(&g, 0.05, &rng, false, 0.0);
        mutate_genome_r(&h, 0.05, &rng, false, 0.0);
        if(g.sexual != default_genome(w, EVO_PREY, &(uint64_t){0}).sexual) (void)0;
        inputs_changed += g.inputs != 20;
        flips += 0; flips_base += h.inputs != 20;
    }
    printf("  Eingangszahl-Aenderungen: Rate 4 -> %.3f, Rate 1 -> %.3f (erwartet 0.200 / 0.050)\n",
           (double)inputs_changed / N, (double)flips_base / N);
    CHECK(fabs((double)inputs_changed / N - 0.2) < 0.01 && fabs((double)flips_base / N - 0.05) < 0.01,
          "Wahrscheinlichkeit der Eingangszahl-Aenderung = sigma x Rate");
    int fl_hi = 0, fl_lo = 0;
    for(int i = 0; i < N; i++){
        evo_genome g = default_genome(w, EVO_PREY, &rng), h = g;
        g.sexual = h.sexual = true;
        g.rate[7] = 4.0;
        mutate_genome_r(&g, 0.05, &rng, false, 0.0);
        mutate_genome_r(&h, 0.05, &rng, false, 0.0);
        fl_hi += !g.sexual; fl_lo += !h.sexual;
    }
    printf("  Kippen sexuell: Rate 4 -> %.3f, Rate 1 -> %.3f (erwartet 0.200 / 0.050)\n", (double)fl_hi / N, (double)fl_lo / N);
    CHECK(fabs((double)fl_hi / N - 0.2) < 0.01 && fabs((double)fl_lo / N - 0.05) < 0.01, "Kippwahrscheinlichkeit sexuell");
    evo_destroy(w);
}

static void check_architecture(void){
    enum { N = 4000 };
    evo_world* w = make_world(1);
    int wider = 0, layered = 0, memory = 0;
    for(int i = 0; i < N; i++){
        evo_genome g = test_prey(w, 0)->g;
        g.arch_prob = 0.3; g.arch_step = 1.0;
        g.rate[EVO_RATE_HIDDEN] = 5.0; g.rate[EVO_RATE_LAYERS] = 0.01; g.rate[EVO_RATE_MEMORY] = 0.0;
        w->eff.evo_genetic_mutation = false;
        w->eff.evo_arch_mutation = 0.3; w->eff.evo_arch_step = 1;
        neural_net net = {0};
        copy_brain(&net, &test_prey(w, 0)->born);
        nn_reshape(&net, NULL, 1, 1, 1);
        mutate_arch_evo(w, &net, &g);
        wider += net.L.hidden >= 2;
        layered += net.L.layers != 1;
        memory += net.L.memory != 1;
        CHECK(net.L.hidden >= 1 && net.L.layers >= 1 && net.L.memory >= 1, "Form gueltig");
        nn_free(&net);
    }
    printf("  Form (Breite 1, Rate 5 / Schichten 0.01 / GRU 0.01): Breite>=2 %.3f, Schichten %.4f, GRU %.4f\n",
           (double)wider / N, (double)layered / N, (double)memory / N);
    CHECK(wider > N * 0.2 && wider < N * 0.3, "Breite aendert sich mit Rate x Formmutation/3 (erwartet 0.25)");
    CHECK(layered < N * 0.01 && memory < N * 0.01, "niedrige Raten: kaum Schicht-/GRU-Aenderung");
    evo_destroy(w);
}

static void check_births(void){
    evo_world* w = make_world(2);
    evo_agent* a = test_prey(w, 0); evo_agent* b = test_prey(w, 1);
    a->energy = b->energy = evo_capacity(w, a);
    for(int k = 0; k < EVO_RATE_COUNT; k++){ a->g.rate[k] = 0.5; b->g.rate[k] = 2.0; }
    a->g.mutation = b->g.mutation = 0.01;
    w->eff.evo_rate_mutation = 0.0;
    int from_a = 0, from_b = 0, other = 0, viable = 0;
    for(int t = 0; t < 200; t++){
        birth_job j = {0};
        j.ia = (int)(a - w->agents); j.ib = (int)(b - w->agents); j.rng = 1000 + 2 * t + 1;
        plan_birth(w, &j);
        if(!j.viable) continue;
        viable++;
        for(int k = 0; k < EVO_RATE_COUNT; k++){
            if(j.g.rate[k] == 0.5) from_a++; else if(j.g.rate[k] == 2.0) from_b++; else other++;
        }
    }
    CHECK(viable > 0 && other == 0 && from_a > 0 && from_b > 0, "Kreuzung: jede Rate von einem Elternteil");
    // Teilung: Raten vererbt, mit rate_mut > 0 normalverteilt veraendert
    w->eff.evo_rate_mutation = 0.2;
    double v[400]; int n = 0;
    for(int t = 0; t < 400; t++){
        birth_job j = {0};
        j.ia = (int)(a - w->agents); j.ib = -1; j.rng = 5000 + 2 * t + 1;
        plan_birth(w, &j);
        if(j.viable) v[n++] = j.g.rate[3];
    }
    double m, s;
    if(n > 10){ stats(v, n, &m, &s); CHECK(fabs(m - 0.5) < 0.05 && s > 0.1 && s < 0.3, "Teilung: Rate = Elternrate + N(0, rate_mut)"); }
    else CHECK(0, "Teilung nicht lebensfaehig");
    // Schalter aus: Raten unveraendert vererbt
    w->eff.evo_gene_rates = false;
    birth_job j = {0};
    j.ia = (int)(a - w->agents); j.ib = -1; j.rng = 99;
    plan_birth(w, &j);
    CHECK(j.viable && j.g.rate[3] == 0.5, "Schalter aus: Raten unveraendert");
    evo_destroy(w);
}

static void check_immigrants(void){
    for(int fresh = 0; fresh < 2; fresh++){
        evo_world* w = make_world(1);
        evo_agent* src = test_prey(w, 0);
        for(int k = 0; k < EVO_RATE_COUNT; k++) src->g.rate[k] = 1.0;
        src->g.rate[EVO_RATE_HIDDEN] = 8.0;
        src->g.mutation = 0.2;
        w->eff.evo_min_prey = 40;
        w->eff.evo_max_agents = 64;
        w->step = fresh ? w->eff.evo_epoch_steps + 1 : 0;
        w->last_birth[EVO_PREY] = 0;
        immigrate(w);
        int n = 0, changed = 0, valid = 1, wide = 0;
        for(int i = 0; i < w->count; i++){
            evo_agent* a = &w->agents[i];
            if(!a->alive || a->species != EVO_PREY || a == src) continue;
            n++;
            for(int k = 0; k < EVO_RATE_COUNT; k++){
                valid = valid && a->g.rate[k] >= EVO_RATE_MIN && a->g.rate[k] <= EVO_RATE_MAX;
                changed += a->g.rate[k] != 1.0 && a->g.rate[k] != 8.0;
            }
            wide += a->born.L.hidden > 1;
            valid = valid && a->born.L.hidden >= 1 && a->born.L.memory >= 1 && a->born.L.layers >= 1;
        }
        printf("  Zuwanderer (%s): %d Agenten, Rate veraendert %d, Breite > 1: %d\n", fresh ? "frisch" : "Kopie", n, changed, wide);
        CHECK(n >= 30 && valid && changed > n, "Zuwanderer: Raten mutieren und bleiben gueltig");
        if(!fresh) CHECK(wide > 0, "Kopie mit hoher Breiten-Rate: Netzbreite streut");
        evo_destroy(w);
    }
}

static void check_live_toggle(void){
    evo_world* w = make_world(6);
    w->cfg.evo_gene_rates = false; w->eff.evo_gene_rates = false;
    w->cfg.evo_min_prey = w->eff.evo_min_prey = 12;
    for(int t = 0; t < 400; t++) evo_step(w);
    int ones = 1, n = 0;
    for(int i = 0; i < w->count; i++) if(w->agents[i].alive){
        n++;
        for(int k = 0; k < EVO_RATE_COUNT; k++) ones = ones && w->agents[i].g.rate[k] == 1.0;
    }
    CHECK(n > 0 && ones, "Schalter aus: alle Raten bleiben 1 (auch bei Geburten/Zuwanderung)");
    w->cfg.evo_gene_rates = true;
    w->cfg.evo_rate_mutation = 0.3;
    for(int t = 0; t < 1500; t++) evo_step(w);
    CHECK(w->eff.evo_gene_rates, "Live-Schalter erreicht w->eff");
    w->cfg.evo_min_prey = w->eff.evo_min_prey = 40;
    w->last_birth[EVO_PREY] = 0;
    immigrate(w);
    // Geburt eines vor dem Einschalten geborenen Agenten (Raten 1)
    evo_agent* pa = test_prey(w, 0);
    for(int k = 0; k < EVO_RATE_COUNT; k++) pa->g.rate[k] = 1.0;
    pa->energy = evo_capacity(w, pa);
    int born_varied = 0;
    for(int t = 0; t < 20; t++){
        birth_job j = {0};
        j.ia = (int)(pa - w->agents); j.ib = -1; j.rng = 300 + 2 * t + 1;
        plan_birth(w, &j);
        if(!j.viable) continue;
        for(int k = 0; k < EVO_RATE_COUNT; k++) born_varied += j.g.rate[k] != 1.0;
    }
    CHECK(born_varied > 0, "Kind eines vor dem Einschalten geborenen Agenten mutiert seine Raten");
    int varied = 0, valid = 1;
    n = 0;
    for(int i = 0; i < w->count; i++) if(w->agents[i].alive){
        n++;
        for(int k = 0; k < EVO_RATE_COUNT; k++){
            double r = w->agents[i].g.rate[k];
            valid = valid && isfinite(r) && r >= EVO_RATE_MIN && r <= EVO_RATE_MAX;
            varied += r != 1.0;
        }
    }
    printf("  Live eingeschaltet: %d Agenten, %d veraenderte Raten, Zuwanderer %d, Geburten %d\n", n, varied,
           (int)(w->st[EVO_PREY].immigrants), (int)(w->st[EVO_PREY].births));
    CHECK(n > 0 && valid && varied > 0, "Live eingeschaltet: Raten entstehen bei neuen Agenten, alle gueltig");
    evo_destroy(w);
}

int main(void){
    check_rates_neutral_and_scaling();
    check_live_toggle();
    check_rate_mutation_normal();
    check_discrete();
    check_architecture();
    check_births();
    check_immigrants();
    printf(failures ? "Gen-Raten: %d FEHLER\n" : "Gen-Raten: OK\n", failures);
    return failures ? 1 : 0;
}
