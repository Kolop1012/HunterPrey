// gcc -O2 -fopenmp evo_genetics_check.c Model/Evolution.c Model/NeuralLogic.c Model/Config.c Model/EvoCluster.c -o evo_genetics_check.exe -lm
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Model/EvoCluster.h"

#define CHECK(x) do { if(!(x)){ fprintf(stderr, "Fehler Zeile %d: %s\n", __LINE__, #x); return 0; } } while(0)

static int synthetic(void){
    evo_world* w = calloc(1, sizeof(*w));
    CHECK(w);
    w->count = 5;
    w->agents = calloc(5, sizeof(*w->agents));
    CHECK(w->agents);
    for(int i = 0; i < 5; i++){
        evo_agent* a = &w->agents[i];
        a->alive = i != 4;
        a->species = i < 3 ? EVO_PREY : EVO_HUNTER;
        a->g.size = i;
        a->g.sexual = i % 2;
        a->g.inputs = 5 + i;
        a->born.L.hidden = 10 + i;
    }
    w->agents[2].g.muscle = NAN;
    evo_genetics_snapshot* s = NULL;
    CHECK(evo_genetics_snapshot_create(w, EVO_GENETICS_ALL, NULL, EVO_GENETICS_ALL, &s) == EVO_GENETICS_OK);
    CHECK(s->count == 4 && s->trait[0].min == 0 && s->trait[0].max == 3 && s->trait[0].mean == 1.5);
    CHECK(s->trait[0].bins == 16 && s->trait[0].bin[0].count == 1 && s->trait[0].bin[15].count == 1);
    CHECK(s->trait[1].count == 3 && s->trait[7].kind == EVO_GENETICS_BOOLEAN);
    CHECK(s->trait[7].bins == 2 && s->trait[7].bin[0].count == 2 && s->trait[7].bin[1].frequency == 0.5);
    CHECK(s->trait[EVO_GENES - 2].kind == EVO_GENETICS_INTEGER && s->trait[EVO_GENES - 2].bins == 4);
    CHECK(s->trait[EVO_GENES].bin[3].lower == 13 && s->trait[EVO_GENES].bin[3].count == 1);
    for(int j = 0; j < EVO_CL_TRAITS; j++){
        double sum = 0.0;
        for(int b = 0; b < s->trait[j].bins; b++) sum += s->trait[j].bin[b].frequency;
        CHECK(fabs(sum - 1.0) < 1e-12);
    }
    w->agents[0].g.size = 99;
    CHECK(s->trait[0].min == 0);
    evo_genetics_snapshot_free(s);
    CHECK(evo_genetics_snapshot_create(w, EVO_HUNTER, NULL, -1, &s) == EVO_GENETICS_OK);
    CHECK(s->count == 1 && s->trait[0].min == 3 && s->trait[0].max == 3 && s->trait[0].mean == 3);
    CHECK(s->trait[0].bins == 1 && s->trait[0].bin[0].frequency == 1);
    evo_genetics_snapshot_free(s);
    int indices[] = {2, 0, 1}, labels[] = {1, 0, 1};
    evo_cluster_result r = {0};
    r.species = EVO_PREY; r.n = 3; r.k = 2; r.agent = indices; r.label = labels;
    CHECK(evo_genetics_snapshot_create(w, EVO_PREY, &r, 1, &s) == EVO_GENETICS_OK);
    CHECK(s->count == 2 && s->trait[0].min == 1 && s->trait[0].max == 2);
    evo_genetics_snapshot_free(s);
    CHECK(evo_genetics_snapshot_create(w, EVO_HUNTER, &r, 1, &s) == EVO_GENETICS_INVALID && !s);
    labels[0] = labels[1] = labels[2] = 0;
    CHECK(evo_genetics_snapshot_create(w, EVO_PREY, &r, 1, &s) == EVO_GENETICS_OK);
    CHECK(s->count == 0 && s->trait[EVO_GENES].bins == 0);
    evo_genetics_snapshot_free(s);
    indices[0] = 8;
    CHECK(evo_genetics_snapshot_create(w, -1, &r, 1, &s) == EVO_GENETICS_INVALID && !s);
    w->count = 0;
    CHECK(evo_genetics_snapshot_create(w, -1, NULL, -1, &s) == EVO_GENETICS_OK);
    CHECK(s->count == 0 && s->trait[0].count == 0 && isnan(s->trait[0].mean));
    CHECK(s->trait[0].bins == 0 && s->trait[7].bins == 2 && s->trait[7].bin[0].frequency == 0);
    evo_genetics_snapshot_free(s);
    free(w->agents); free(w);
    return 1;
}

static int composite(void){
    sim_config c;
    cfg_defaults(&c);
    c.evo_mode = true; c.evo_isolated_quarters = true;
    c.evo_start_hunters = c.evo_start_prey = 4;
    c.evo_min_hunters = c.evo_min_prey = 0;
    c.evo_max_agents = 20; c.evo_grid = 8;
    c.nn_hidden = c.nn_memory = 8; c.nn_layers = 1;
    cfg_validate(&c);
    evo_world* w = evo_create(&c, 13);
    CHECK(w && w->is_composite);
    for(int q = 0; q < 4; q++)
        for(int i = 0; i < w->quarter_worlds[q]->count; i++)
            if(w->quarter_worlds[q]->agents[i].species == EVO_PREY)
                w->quarter_worlds[q]->agents[i].g.size = 10.0 + q;
    evo_prepare_view(w);
    evo_cluster_result r = {0};
    evo_cluster_compute(w, EVO_PREY, &r);
    CHECK(r.n == 4);
    r.k = 2;
    double sum = 0; int n = 0;
    for(int i = 0; i < r.n; i++){
        const evo_agent* a = &w->agents[r.agent[i]];
        r.label[i] = a->g.size >= 12;
        if(r.label[i]){ sum += a->g.size; n++; }
    }
    evo_genetics_snapshot* s = NULL;
    CHECK(evo_genetics_snapshot_create(w, EVO_GENETICS_ALL, &r, 1, &s) == EVO_GENETICS_OK);
    CHECK(n == 2 && s->count == (size_t)n && s->trait[0].mean == sum / n);
    evo_genetics_snapshot_free(s);
    evo_cluster_free(&r);
    evo_destroy(w);
    return 1;
}

static int rates(void){
    evo_world* w = calloc(1, sizeof(*w));
    CHECK(w);
    w->count = 4;
    w->agents = calloc(4, sizeof(*w->agents));
    CHECK(w->agents);
    for(int i = 0; i < 4; i++){
        evo_agent* a = &w->agents[i];
        a->alive = i != 3;
        a->species = i < 2 ? EVO_PREY : EVO_HUNTER;
        for(int k = 0; k < EVO_RATE_COUNT; k++) a->g.rate[k] = 1.0;
        a->g.rate[EVO_RATE_HIDDEN] = 1.0 + i;
        a->g.rate[0] = 0.5 * (i + 1);
    }
    evo_genetics_snapshot* s = NULL;
    CHECK(evo_genetics_snapshot_create(w, EVO_PREY, NULL, EVO_GENETICS_ALL, &s) == EVO_GENETICS_OK);
    CHECK(s->trait_count == EVO_CL_TRAITS);   // Schalter aus: keine Raten
    evo_genetics_snapshot_free(s);
    w->eff.evo_gene_rates = true;
    CHECK(evo_genetics_snapshot_create(w, EVO_PREY, NULL, EVO_GENETICS_ALL, &s) == EVO_GENETICS_OK);
    CHECK(s->trait_count == EVO_GENETICS_TRAITS && s->count == 2);
    CHECK(s->trait[EVO_CL_TRAITS].kind == EVO_GENETICS_CONTINUOUS && s->trait[EVO_CL_TRAITS].mean == 0.75);
    CHECK(s->trait[EVO_CL_TRAITS].min == 0.5 && s->trait[EVO_CL_TRAITS].max == 1.0 && s->trait[EVO_CL_TRAITS].bins == 16);
    CHECK(s->trait[EVO_CL_TRAITS + EVO_RATE_HIDDEN].mean == 1.5);
    CHECK(s->trait[EVO_CL_TRAITS + 7].kind == EVO_GENETICS_CONTINUOUS && s->trait[EVO_CL_TRAITS + 7].bins == 1);
    CHECK(strcmp(evo_genetics_trait_name(EVO_CL_TRAITS), "Rate Groesse") == 0);
    CHECK(strcmp(evo_genetics_trait_name(EVO_CL_TRAITS + EVO_RATE_HIDDEN), "Rate Neuronen") == 0);
    evo_genetics_snapshot_free(s);
    int idx[] = {1, 0}, lab[] = {0, 1};
    evo_cluster_result r = {0};
    r.species = EVO_PREY; r.n = 2; r.k = 2; r.agent = idx; r.label = lab;
    CHECK(evo_genetics_snapshot_create(w, EVO_PREY, &r, 1, &s) == EVO_GENETICS_OK);
    CHECK(s->count == 1 && s->trait[EVO_CL_TRAITS].mean == 0.5);
    evo_genetics_snapshot_free(s);
    free(w->agents); free(w);
    return 1;
}

int main(void){
    if(!synthetic() || !rates() || !composite()) return 1;
    puts("Genetik-Verteilungen: OK");
    return 0;
}
