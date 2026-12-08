#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Config.h"
#include "NeuralLogic.h"

int COUNT_AGENTS = START_COUNT_AGENTS;
int EPOCHS = START_EPOCHS;
int HUNTER_COUNT = START_HUNTER_COUNT;
int RL_N_STEP = START_RL_N_STEP;
int ACTION_STD_CUTOFF_EPOCH = START_ACTION_STD_CUTOFF_EPOCH;
int render_start_epoch = START_RENDER_AFTER_EPOCH;
int PREY_SPLIT_STEPS = START_PREY_SPLIT_STEPS;
double HUNTER_SIGHT_FACTOR = START_HUNTER_SIGHT_FACTOR;
double MAX_SPEED_HUNTER = START_MAX_SPEED_HUNTER;
double MAX_SPEED_PREY = START_MAX_SPEED_PREY;
bool preys_are_team = START_PREYS_ARE_TEAM;

typedef enum { CFG_INT, CFG_DOUBLE, CFG_BOOL } cfg_type;

typedef struct cfg_entry{
    const char* key;
    const char* prompt;
    cfg_type type;
    void* value;
    double def;
} cfg_entry;

static cfg_entry entries[] = {
    {"count_agents",            "Anzahl Agenten",                 CFG_INT,    &COUNT_AGENTS,            START_COUNT_AGENTS},
    {"epochs",                  "Anzahl Epochen",                 CFG_INT,    &EPOCHS,                  START_EPOCHS},
    {"render_start_epoch",      "Rendern ab Epoche",              CFG_INT,    &render_start_epoch,      START_RENDER_AFTER_EPOCH},
    {"hunter_count",            "Anzahl Jaeger",                  CFG_INT,    &HUNTER_COUNT,            START_HUNTER_COUNT},
    {"hunter_sight_factor",     "Sichtfaktor Hunter (x Prey)",    CFG_DOUBLE, &HUNTER_SIGHT_FACTOR,     START_HUNTER_SIGHT_FACTOR},
    {"prey_split_steps",        "Prey teilt sich nach Steps (0=aus)", CFG_INT, &PREY_SPLIT_STEPS,       START_PREY_SPLIT_STEPS},
    {"max_speed_hunter",        "Max Speed Hunter",               CFG_DOUBLE, &MAX_SPEED_HUNTER,        START_MAX_SPEED_HUNTER},
    {"max_speed_prey",          "Max Speed Prey",                 CFG_DOUBLE, &MAX_SPEED_PREY,          START_MAX_SPEED_PREY},
    {"preys_are_team",          "Preys als Team (0=nein, 1=ja)",  CFG_BOOL,   &preys_are_team,          START_PREYS_ARE_TEAM},
    {"nn_hidden",               "Neuronen pro Hidden Layer",      CFG_INT,    &NN_HIDDEN_RT,            NN_HIDDEN},
    {"nn_layers",               "Anzahl Hidden Layer",            CFG_INT,    &NN_LAYERS_RT,            NN_LAYERS},
    {"rl_n_step",               "N-Step Backpropagation",         CFG_INT,    &RL_N_STEP,               START_RL_N_STEP},
    {"action_std_cutoff_epoch", "Action-STD Cutoff Epoche",       CFG_INT,    &ACTION_STD_CUTOFF_EPOCH, START_ACTION_STD_CUTOFF_EPOCH},
};
#define ENTRY_COUNT ((int)(sizeof(entries) / sizeof(entries[0])))

static void entry_set(cfg_entry* e, double v){
    if(e->type == CFG_INT) *(int*)e->value = (int)v;
    else if(e->type == CFG_DOUBLE) *(double*)e->value = v;
    else *(bool*)e->value = (v != 0.0);
}

static double entry_get(const cfg_entry* e){
    if(e->type == CFG_INT) return (double)*(int*)e->value;
    if(e->type == CFG_DOUBLE) return *(double*)e->value;
    return *(bool*)e->value ? 1.0 : 0.0;
}

static void entry_print(FILE* f, const cfg_entry* e, double v){
    if(e->type == CFG_DOUBLE) fprintf(f, "%g", v);
    else fprintf(f, "%d", (int)v);
}

static bool entry_parse(cfg_entry* e, const char* text){
    char* end;
    double v = strtod(text, &end);
    if(end == text) return false;
    entry_set(e, v);
    return true;
}

static void config_validate(void){
    if(COUNT_AGENTS < 2) COUNT_AGENTS = 2;
    if(COUNT_AGENTS > MAX_COUNT_AGENTS) COUNT_AGENTS = MAX_COUNT_AGENTS;
    if(HUNTER_COUNT < 1) HUNTER_COUNT = 1;
    if(HUNTER_COUNT >= COUNT_AGENTS) HUNTER_COUNT = COUNT_AGENTS - 1;
    if(PREY_SPLIT_STEPS < 0) PREY_SPLIT_STEPS = 0;
    if(HUNTER_SIGHT_FACTOR <= 0.0) HUNTER_SIGHT_FACTOR = START_HUNTER_SIGHT_FACTOR;
    if(MAX_SPEED_HUNTER <= 0.0) MAX_SPEED_HUNTER = START_MAX_SPEED_HUNTER;
    if(MAX_SPEED_PREY <= 0.0) MAX_SPEED_PREY = START_MAX_SPEED_PREY;
    if(NN_HIDDEN_RT < 1 || NN_HIDDEN_RT > NN_MAX_HIDDEN) NN_HIDDEN_RT = NN_HIDDEN;
    if(NN_LAYERS_RT < 1 || NN_LAYERS_RT > NN_MAX_LAYERS) NN_LAYERS_RT = NN_LAYERS;
    if(RL_N_STEP < 1 || RL_N_STEP > MAX_STEPS_PER_EPOCH) RL_N_STEP = START_RL_N_STEP;
    if(ACTION_STD_CUTOFF_EPOCH < 1) ACTION_STD_CUTOFF_EPOCH = START_ACTION_STD_CUTOFF_EPOCH;
    nn_update_layout();
}

void config_set_defaults(void){
    for(int i = 0; i < ENTRY_COUNT; i++) entry_set(&entries[i], entries[i].def);
}

bool config_load(const char* path){
    FILE* f = fopen(path, "r");
    if(f == NULL) return false;
    char line[256];
    while(fgets(line, sizeof(line), f)){
        char* eq = strchr(line, '=');
        if(line[0] == '#' || eq == NULL) continue;
        *eq = '\0';
        for(int i = 0; i < ENTRY_COUNT; i++){
            if(strcmp(line, entries[i].key) == 0){
                entry_parse(&entries[i], eq + 1);
                break;
            }
        }
    }
    fclose(f);
    config_validate();
    return true;
}

bool config_save(const char* path){
    FILE* f = fopen(path, "w");
    if(f == NULL) return false;
    for(int i = 0; i < ENTRY_COUNT; i++){
        fprintf(f, "%s=", entries[i].key);
        entry_print(f, &entries[i], entry_get(&entries[i]));
        fprintf(f, "\n");
    }
    fclose(f);
    return true;
}

static void config_print(void){
    for(int i = 0; i < ENTRY_COUNT; i++){
        printf("  %-30s ", entries[i].prompt);
        entry_print(stdout, &entries[i], entry_get(&entries[i]));
        printf("\n");
    }
}

static void config_prompt(void){
    char line[256];
    printf("Enter = Standardwert\n");
    for(int i = 0; i < ENTRY_COUNT; i++){
        cfg_entry* e = &entries[i];
        printf("%s (Standard ", e->prompt);
        entry_print(stdout, e, e->def);
        printf("): ");
        fflush(stdout);
        if(fgets(line, sizeof(line), stdin) == NULL || !entry_parse(e, line)) entry_set(e, e->def);
    }
    config_validate();
}

void config_setup(void){
    char line[256];
    config_set_defaults();
    if(config_load(CONFIG_FILE)){
        printf("Letzte Konfiguration (%s):\n", CONFIG_FILE);
        config_print();
        printf("Letzte Konfiguration verwenden? (Enter/j = ja, n = nein): ");
        fflush(stdout);
        if(fgets(line, sizeof(line), stdin) == NULL || (line[0] != 'n' && line[0] != 'N')) return;
        config_set_defaults();
    }
    config_prompt();
    if(!config_save(CONFIG_FILE)) printf("Konfiguration konnte nicht in %s gespeichert werden\n", CONFIG_FILE);
}
