#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "Model/Config.h"

static int check_mode(bool evo){
    sim_config c;
    cfg_defaults(&c);
    c.evo_mode = evo;
    c.auto_count = 1;
    strcpy(c.autos[0].key, "dt");
    c.autos[0].max_value = 5.0;
    unsigned int rng = 12345;
    for(int n = 0; n < 100; n++){
        sim_config before = c;
        cfg_randomize(&c, &rng);
        int changed = 0;
        for(int i = 0; i < cfg_param_count(); i++){
            const cfg_param* p = cfg_param_at(i);
            double v = cfg_get(&c, p);
            if(!isfinite(v) || v < p->min || v > p->max) return 0;
            if(!cfg_param_visible(p, evo) || strcmp(p->key, "evo_mode") == 0){
                if(v != cfg_get(&before, p)) return 0;
            } else if(v != cfg_get(&before, p)) changed++;
        }
        if(changed < 2 || c.auto_count != 1 || strcmp(c.autos[0].key, "dt") != 0
           || c.autos[0].max_value != 5.0) return 0;
        cfg_validate(&c);
        sim_config validated = c;
        cfg_validate(&validated);
        for(int i = 0; i < cfg_param_count(); i++){
            const cfg_param* p = cfg_param_at(i);
            if(cfg_get(&c, p) != cfg_get(&validated, p)) return 0;
        }
    }
    const cfg_param* epochs = cfg_param_find("epochs");
    cfg_set(&c, epochs, INT_MAX);
    cfg_randomize(&c, &rng);
    return cfg_get(&c, epochs) <= INT_MAX && c.evo_mode == evo;
}

int main(void){
    if(!check_mode(false) || !check_mode(true)){
        fprintf(stderr, "Zufalls-Preset fehlgeschlagen\n");
        return 1;
    }
    puts("Zufalls-Presets: OK");
    return 0;
}
