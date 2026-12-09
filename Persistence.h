#ifndef PERSISTENCE_H
#define PERSISTENCE_H

#include <stdbool.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"

// Ein laedbarer Startpunkt (letzter Checkpoint einer Session) fuer die GUI-Auswahl.
typedef struct session_option{
    char session[256];
    char path[512];
    int epoch;
    int count_agents;
    int hunter_count;
    int nn_hidden;
    int nn_layers;
    int nn_memory;
    int nn_input;
    double record;
    double hunter_avg;
    double prey_avg;
} session_option;

#define MAX_SESSION_OPTIONS 64

// Alle Sessions mit kompatibler Netzform (Encoder-Schichten und Input-Groesse), neueste zuerst.
// Encoder- und GRU-Breite duerfen abweichen (Net2Net-Wachstum); beim Laden uebernimmt die Arena sie.
int persistence_list_sessions(int nn_layers, int nn_input, int rules, session_option* out, int max_count);

// checkpoint_path == NULL: frisches Training. Legt den Session-Ordner an und oeffnet die Logs.
void persistence_begin_session(arena* a, unsigned seed, const char* checkpoint_path);
void persistence_log_epoch(arena* a, int epoch, double seconds, bool rendered);
bool persistence_save_checkpoint(arena* a, int epoch);
void persistence_end_session(arena* a, int last_epoch);

#endif
