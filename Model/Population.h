#ifndef POPULATION_H
#define POPULATION_H

#include "Config.h"
#include "Simulation.h"

// PBT ueber Arenen: pop_size unabhaengige Arenen (eigene Netze je Rolle, eigene Hyperparameter) lernen parallel.
// Alle pop_every Epochen wird jede Arena je Rolle gegen feste Skript-Gegner gemessen; die schwaechsten
// pop_fraction Arenen uebernehmen die Rolle (Netze, Critic, Adam, Hyperparameter) von einer der besten und
// veraendern danach ihre Hyperparameter (Explore). Hunter und Preys werden getrennt ausgewaehlt.
#define POP_MAX 64

typedef struct population{
    int size;
    arena* arenas[POP_MAX];
    double fitness[POP_MAX][2];   // letzter Benchmark: [0] Hunter (1 - lebende Preys), [1] Preys (lebende Preys)
    int copied_from[POP_MAX][2];  // letzte Auswahl: Quelle der Rolle, -1 = behalten
    int selections;
} population;

population* pop_create(const sim_config* cfg);
void pop_destroy(population* p);
// Eine Epoche in jeder Arena (nacheinander, jede Arena nutzt intern alle Kerne).
void pop_run_epoch(population* p, int epoch);
// Messen und Exploit/Explore; gibt true zurueck, wenn ausgewaehlt wurde (alle pop_every Epochen).
bool pop_maybe_select(population* p, int epoch, int episodes);

#endif
