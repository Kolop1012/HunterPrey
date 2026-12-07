#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"
#include "Training.h"
#include "Render.h"

int main(){
    config_setup();

    srand((unsigned)time(NULL));

    init_agents();
    init_training();

    for(int e = 0; e < EPOCHS; e++){
        process_global_hotkeys();
        bool render = (force_render || (e + 1) >= render_start_epoch) && render_running;
        epoche(e + 1, render);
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
    }


}