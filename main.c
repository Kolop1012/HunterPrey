#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include <omp.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"
#include "Training.h"
#include "Render.h"
#include "Persistence.h"

int main(){
    config_setup();
    persistence_select_start();

    unsigned seed = (unsigned)time(NULL);
    srand(seed);

    init_agents();
    init_training();
    persistence_begin_session(seed);
    render_init_dashboard();

    for(int e = 0; e < EPOCHS; e++){
        process_global_hotkeys();
        bool render = (force_render || (e + 1) >= render_start_epoch) && render_running;
        double epoch_start = omp_get_wtime();
        epoche(e + 1, render);
        double epoch_seconds = omp_get_wtime() - epoch_start;
        char culled_str[64] = "";
        if(last_epoch_culled || last_epoch_prey_culled){
            if(last_epoch_culled && last_epoch_prey_culled){
                snprintf(culled_str, sizeof(culled_str), " - Hunters GEMERZT! Preys GEMERZT!");
            } else if(last_epoch_culled){
                snprintf(culled_str, sizeof(culled_str), " - Hunters GEMERZT!");
            } else {
                snprintf(culled_str, sizeof(culled_str), " - Preys GEMERZT!");
            }
        }
        printf("Epoche %d | Fangquote: %.1f%% | Rekord: %.4f | Hunter-AVG: %.4f | Prey-AVG: %.4f | ActorLoss: %.6f | CriticLoss: %.6f | Updates: %d | Geboren: %d%s%s\n",
               e + 1, 100.0 * last_epoch_catch_fraction, record_hunter_score, last_epoch_hunter_avg, last_epoch_prey_avg, last_epoch_actor_loss, last_epoch_critic_loss, last_epoch_rl_updates, last_epoch_born_prey,
               last_epoch_kind == EPOCH_HOF_HUNTERS ? " [HOF-Hunter]" : (last_epoch_kind == EPOCH_HOF_PREYS ? " [HOF-Preys]" : ""), culled_str);
        persistence_log_epoch(e + 1, epoch_seconds, render);
        dashboard_record_epoch(e + 1, epoch_seconds, render);
    }
    render_dashboard();
    persistence_end_session(EPOCHS);


}