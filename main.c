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
        printf("Epoche %d | Rekord: %.4f | Hunter-AVG: %.4f | Prey-AVG: %.4f | ActorLoss: %.6f | CriticLoss: %.6f | Updates: %d%s\n",
               e + 1, agents_per_time, last_epoch_hof_avg, last_epoch_prey_hof_avg, last_epoch_actor_loss, last_epoch_critic_loss, last_epoch_rl_updates,
               culled_str);
        persistence_log_epoch(e + 1, epoch_seconds, render);
        dashboard_record_epoch(e + 1, epoch_seconds, render);
    }
    render_dashboard();
    persistence_end_session(EPOCHS);


}