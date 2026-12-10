#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include "../Model/Config.h"
#include "../Model/Simulation.h"
#include "../Model/Persistence.h"
#include "../View/View.h"
#include "App.h"

int main(void){
    sim_config cfg;
    cfg_defaults(&cfg);
    cfg_load_file(&cfg, CONFIG_FILE);   // letzte Werte fuellen die Eingabefelder vor

    char checkpoint[512] = "";
    if(!view_config_run(&cfg, checkpoint, sizeof(checkpoint))) return 0;
    cfg_save_file(&cfg, CONFIG_FILE);

    unsigned seed = (unsigned)time(NULL);
    srand(seed);

    app.a = arena_create(&cfg);
    if(app.a == NULL){
        printf("Arena konnte nicht angelegt werden\n");
        return 1;
    }
    app.pending_cfg = app.a->cfg;
    app.render_running = true;
    app.force_render = false;
    app.skip_current_epoch = false;
    app.selected_agent = -1;
    app.dashboard_mode = DASH_METRICS;
    app.last_epoch_done = 0;

    persistence_begin_session(app.a, seed, checkpoint[0] != '\0' ? checkpoint : NULL);
    view_dashboard_create();

    app_run();

    persistence_end_session(app.a, app.last_epoch_done);
    arena_destroy(app.a);
    return 0;
}
