#include <stdlib.h>
#include "Population.h"
#include "Training.h"

population* pop_create(const sim_config* cfg){
    population* p = calloc(1, sizeof(population));
    if(p == NULL) return NULL;
    p->size = cfg->pop_size < 1 ? 1 : (cfg->pop_size > POP_MAX ? POP_MAX : cfg->pop_size);
    for(int k = 0; k < p->size; k++){
        // Jede Arena startet mit eigenen Gewichten und eigenen (gestreuten) Start-Hyperparametern.
        p->arenas[k] = arena_create(cfg);
        if(p->arenas[k] == NULL){
            pop_destroy(p);
            return NULL;
        }
        p->copied_from[k][0] = p->copied_from[k][1] = -1;
    }
    return p;
}

void pop_destroy(population* p){
    if(p == NULL) return;
    for(int k = 0; k < p->size; k++) arena_destroy(p->arenas[k]);
    free(p);
}

void pop_run_epoch(population* p, int epoch){
    for(int k = 0; k < p->size; k++){
        arena* a = p->arenas[k];
        if(!arena_epoch_begin(a, epoch)) continue;
        while(arena_epoch_running(a)) arena_epoch_step(a);
        arena_epoch_end(a, epoch);
    }
}

bool pop_maybe_select(population* p, int epoch, int episodes){
    const sim_config* cfg = &p->arenas[0]->cfg;
    if(p->size < 2 || cfg->pop_every <= 0 || epoch % cfg->pop_every != 0) return false;
    for(int k = 0; k < p->size; k++){
        p->fitness[k][0] = 1.0 - arena_benchmark(p->arenas[k], 1, episodes);
        p->fitness[k][1] = arena_benchmark(p->arenas[k], 0, episodes);
        p->copied_from[k][0] = p->copied_from[k][1] = -1;
    }
    int replace = (int)(cfg->pop_fraction * (double)p->size + 0.5);
    if(replace < 1) replace = 1;
    if(replace > p->size / 2) replace = p->size / 2;
    for(int g = 0; g < 2; g++){
        int order[POP_MAX];
        for(int k = 0; k < p->size; k++) order[k] = k;
        for(int x = 1; x < p->size; x++){   // aufsteigend nach Fitness
            int v = order[x], y = x - 1;
            while(y >= 0 && p->fitness[order[y]][g] > p->fitness[v][g]){ order[y + 1] = order[y]; y--; }
            order[y + 1] = v;
        }
        for(int r = 0; r < replace; r++){
            int target = order[r];
            int source = order[p->size - 1 - rand() % replace];
            if(p->fitness[source][g] <= p->fitness[target][g]) continue;   // nur echte Verbesserung kopieren
            arena_copy_role(p->arenas[target], p->arenas[source], g);
            arena_perturb_role(p->arenas[target], g);
            p->copied_from[target][g] = source;
        }
    }
    p->selections++;
    return true;
}
