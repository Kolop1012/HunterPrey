#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <dirent.h>
#include <direct.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"
#include "Training.h"
#include "Render.h"
#include "Persistence.h"

#define CHECKPOINT_MAGIC "HPNETCK1"
#define CHECKPOINT_VERSION 2
#define MAX_LISTED_CHECKPOINTS 9
#define PATH_LENGTH 512

typedef struct checkpoint_header{
    char magic[8];
    int32_t version;
    int32_t epoch;
    int32_t nn_input;
    int32_t nn_output;
    int32_t nn_hidden;
    int32_t nn_layers;
    int32_t param_count;
    int32_t count_agents;
    int32_t hunter_count;
    int32_t hof_size;           // Version 1: Netze pro Hall of Fame, Version 2: HOF_SIZE
    int32_t hunter_hof_count;   // Version 1: Laenge der Hunter-Queue
    int32_t prey_hof_count;     // Version 1: Laenge der Prey-Queue
    int32_t all_time_best_valid; // nur Version 1
    int32_t preys_are_team;
    double record;
    double hunter_avg;
    double prey_avg;
    double max_speed_hunter;
    double max_speed_prey;
} checkpoint_header;

typedef struct checkpoint_net_info{
    double score;
    int32_t number;
    int32_t origin;
} checkpoint_net_info;

static char session_dir[PATH_LENGTH / 2] = "";
static char selected_checkpoint[PATH_LENGTH] = "";
static FILE* training_log = NULL;
static FILE* agents_log = NULL;
static FILE* evolution_log = NULL;
static int last_saved_epoch = 0;

static bool write_net(FILE* f, const neural_net* net, double score, int number, char origin){
    checkpoint_net_info info = {score, number, origin};
    return fwrite(&info, sizeof(info), 1, f) == 1
        && fwrite(net->p, sizeof(double), (size_t)nn_param_count, f) == (size_t)nn_param_count;
}

static bool read_params(FILE* f, double* params, checkpoint_net_info* info){
    return fread(info, sizeof(*info), 1, f) == 1
        && fread(params, sizeof(double), (size_t)nn_param_count, f) == (size_t)nn_param_count;
}

static bool skip_nets(FILE* f, int count, int param_count){
    long long bytes = (long long)count * ((long long)sizeof(checkpoint_net_info) + (long long)param_count * (long long)sizeof(double));
    return _fseeki64(f, bytes, SEEK_CUR) == 0;
}

bool persistence_save_checkpoint(int epoch){
    if(session_dir[0] == '\0') return false;
    char path[PATH_LENGTH];
    snprintf(path, sizeof(path), "%s/checkpoint_epoch_%06d_%dx%d.bin", session_dir, epoch, NN_HIDDEN_RT, NN_LAYERS_RT);
    FILE* f = fopen(path, "wb");
    if(f == NULL){
        printf("  Checkpoint konnte nicht gespeichert werden: %s\n", path);
        return false;
    }

    checkpoint_header header = {0};
    memcpy(header.magic, CHECKPOINT_MAGIC, sizeof(header.magic));
    header.version = CHECKPOINT_VERSION;
    header.epoch = epoch;
    header.nn_input = NN_INPUT;
    header.nn_output = NN_OUTPUT;
    header.nn_hidden = NN_HIDDEN_RT;
    header.nn_layers = NN_LAYERS_RT;
    header.param_count = nn_param_count;
    header.count_agents = COUNT_AGENTS;
    header.hunter_count = HUNTER_COUNT;
    header.hof_size = HOF_SIZE;
    header.hunter_hof_count = hunter_hof.count;
    header.prey_hof_count = prey_hof.count;
    header.preys_are_team = preys_are_team;
    header.record = record_hunter_score;
    header.hunter_avg = last_epoch_hunter_avg;
    header.prey_avg = last_epoch_prey_avg;
    header.max_speed_hunter = MAX_SPEED_HUNTER;
    header.max_speed_prey = MAX_SPEED_PREY;

    bool ok = fwrite(&header, sizeof(header), 1, f) == 1;
    for(int i = 0; ok && i < hunter_hof.count; i++) ok = write_net(f, &hunter_hof.brains[i], hunter_hof.fitness[i], hunter_hof.epoch[i], 'A');
    for(int i = 0; ok && i < prey_hof.count; i++) ok = write_net(f, &prey_hof.brains[i], prey_hof.fitness[i], prey_hof.epoch[i], 'A');
    for(int i = 0; ok && i < COUNT_AGENTS; i++) ok = write_net(f, &brains[brain_slot(i)], agents[i].score, i, is_hunter(i) ? 'H' : 'P');
    for(int i = 0; ok && i < COUNT_AGENTS; i++) ok = write_net(f, &critics[brain_slot(i)], 0.0, i, 'C');
    ok = (fclose(f) == 0) && ok;

    if(ok){
        last_saved_epoch = epoch;
        printf("  Checkpoint gespeichert: %s\n", path);
    } else {
        printf("  Fehler beim Schreiben des Checkpoints: %s\n", path);
    }
    return ok;
}

void persistence_log_epoch(int epoch, double seconds, bool rendered){
    if(session_dir[0] == '\0') return;
    static const char* kind_names[] = {"normal", "hof_hunters", "hof_preys"};
    if(training_log != NULL){
        fprintf(training_log, "%d,%d,%d,%.4f,%s,%.6g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%d,%.6g,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
                epoch, last_epoch_steps, current_step_limit, seconds, kind_names[last_epoch_kind], last_epoch_catch_fraction,
                record_hunter_score, best_hunter_score, last_epoch_hunter_avg, last_epoch_prey_avg,
                last_epoch_actor_loss, last_epoch_critic_loss, last_epoch_rl_updates, current_action_std, alive_prey,
                (int)last_epoch_culled, (int)last_epoch_prey_culled, hunter_generation, prey_generation,
                hunter_hof.count, prey_hof.count, (int)rendered, (int)prey_only_mode, NN_HIDDEN_RT, NN_LAYERS_RT, nn_param_count);
        fflush(training_log);
    }
    if(agents_log != NULL){
        for(int i = 0; i < COUNT_AGENTS; i++){
            fprintf(agents_log, "%d,%d,%s,%d,%.10g,%.6g,%d\n", epoch, i, is_hunter(i) ? "hunter" : "prey", (int)agent_frozen[i],
                    agents[i].score, agent_fitness[i], is_hunter(i) ? 1 : (int)!agents[i].tot);
        }
        fflush(agents_log);
    }
    if(evolution_log != NULL && evolution_event_count > 0){
        for(int i = 0; i < evolution_event_count; i++){
            const evolution_event* event = &evolution_events[i];
            fprintf(evolution_log, "%d,%s,%s,%d,%d,%.6g,%.6g\n", epoch, event->group == 'H' ? "hunter" : "prey",
                    event->type == 'H' ? "hall_of_fame" : (event->type == 'M' ? "mutated_copy" : "copy"),
                    event->target, event->source, event->target_fitness, event->source_fitness);
        }
        fflush(evolution_log);
    }
    if(epoch % SAVE_EVERY_EPOCHS == 0) persistence_save_checkpoint(epoch);
}

static bool read_header(const char* path, checkpoint_header* header){
    FILE* f = fopen(path, "rb");
    if(f == NULL) return false;
    bool ok = fread(header, sizeof(*header), 1, f) == 1
        && memcmp(header->magic, CHECKPOINT_MAGIC, sizeof(header->magic)) == 0
        && (header->version == 1 || header->version == CHECKPOINT_VERSION)
        && header->hunter_count >= 1 && header->count_agents > header->hunter_count;
    fclose(f);
    return ok;
}

static bool find_last_checkpoint(const char* session_name, char* path, size_t path_size, checkpoint_header* header){
    char dir_path[PATH_LENGTH / 2];
    snprintf(dir_path, sizeof(dir_path), "%s/%s", PERSIST_DIR, session_name);
    DIR* dir = opendir(dir_path);
    if(dir == NULL) return false;
    int best_epoch = -1;
    char best_name[PATH_LENGTH] = "";
    struct dirent* entry;
    while((entry = readdir(dir)) != NULL){
        int epoch;
        bool matches = sscanf(entry->d_name, "checkpoint_epoch_%d_%*dx%*d.bin", &epoch) == 1 || sscanf(entry->d_name, "checkpoint_epoch_%d.bin", &epoch) == 1;
        if(matches && epoch > best_epoch){
            best_epoch = epoch;
            snprintf(best_name, sizeof(best_name), "%s", entry->d_name);
        }
    }
    closedir(dir);
    if(best_epoch < 0) return false;
    snprintf(path, path_size, "%s/%s", dir_path, best_name);
    return read_header(path, header);
}

static int compare_names_descending(const void* a, const void* b){
    return strcmp(*(const char* const*)b, *(const char* const*)a);
}

void persistence_select_start(void){
    selected_checkpoint[0] = '\0';
    DIR* dir = opendir(PERSIST_DIR);
    if(dir == NULL) return;

    char** names = NULL;
    int name_count = 0;
    struct dirent* entry;
    while((entry = readdir(dir)) != NULL){
        if(strncmp(entry->d_name, "session_", 8) != 0) continue;
        char** grown = realloc(names, sizeof(char*) * (size_t)(name_count + 1));
        if(grown == NULL) break;
        names = grown;
        names[name_count] = strdup(entry->d_name);
        if(names[name_count] == NULL) break;
        name_count++;
    }
    closedir(dir);
    qsort(names, (size_t)name_count, sizeof(char*), compare_names_descending);

    char paths[MAX_LISTED_CHECKPOINTS][PATH_LENGTH];
    checkpoint_header headers[MAX_LISTED_CHECKPOINTS];
    int listed = 0;
    int other_size = 0;
    for(int i = 0; i < name_count && listed < MAX_LISTED_CHECKPOINTS; i++){
        if(!find_last_checkpoint(names[i], paths[listed], sizeof(paths[listed]), &headers[listed])) continue;
        const checkpoint_header* h = &headers[listed];
        if(h->nn_input != NN_INPUT || h->nn_output != NN_OUTPUT || h->nn_hidden > NN_MAX_HIDDEN || h->nn_layers > NN_MAX_LAYERS) continue;
        if(h->nn_hidden != NN_HIDDEN_RT || h->nn_layers != NN_LAYERS_RT){
            other_size++;
            continue;
        }
        if(listed == 0) printf("Gespeicherte Netze mit Netzgroesse %dx%d (%s):\n", NN_HIDDEN_RT, NN_LAYERS_RT, PERSIST_DIR);
        printf("  [%d] %s | Epoche %d | %d Agenten, %d Jaeger | Netz %dx%d | Rekord %.4f | Hunter-AVG %.4f | Prey-AVG %.4f\n",
               listed + 1, names[i], h->epoch, h->count_agents, h->hunter_count, h->nn_hidden, h->nn_layers,
               h->record, h->hunter_avg, h->prey_avg);
        listed++;
    }
    for(int i = 0; i < name_count; i++) free(names[i]);
    free(names);
    if(other_size > 0) printf("  (%d Sessions mit anderer Netzgroesse als %dx%d werden nicht angeboten)\n", other_size, NN_HIDDEN_RT, NN_LAYERS_RT);
    if(listed == 0) return;

    char line[64];
    printf("Netze laden? (Enter = neu starten, 1-%d = laden): ", listed);
    fflush(stdout);
    if(fgets(line, sizeof(line), stdin) == NULL) return;
    int choice = atoi(line);
    if(choice < 1 || choice > listed) return;

    snprintf(selected_checkpoint, sizeof(selected_checkpoint), "%s", paths[choice - 1]);
}

static bool read_hall_of_fame(FILE* f, hall_of_fame* hof, int count){
    checkpoint_net_info info;
    double* params = malloc(sizeof(double) * (size_t)nn_param_count);
    if(params == NULL) return false;
    bool ok = true;
    hof->count = 0;
    for(int i = 0; ok && i < count; i++){
        ok = read_params(f, params, &info);
        if(!ok || i >= HOF_SIZE) continue;
        memcpy(hof->brains[i].p, params, sizeof(double) * (size_t)nn_param_count);
        hof->fitness[i] = info.score;
        hof->epoch[i] = info.number;
        hof->count = i + 1;
    }
    free(params);
    return ok;
}

// Verteilt gespeicherte Netze einer Gruppe reihum auf die Agenten der Gruppe (auch bei anderer Agentenzahl).
static void assign_group(neural_net* dest, int first, int count, const double* saved, int saved_first, int saved_count){
    for(int i = 0; i < count; i++){
        const double* source = saved + (size_t)(saved_first + i % saved_count) * (size_t)nn_param_count;
        memcpy(dest[first + i].p, source, sizeof(double) * (size_t)nn_param_count);
    }
}

static bool load_checkpoint(const char* path){
    checkpoint_header header;
    if(!read_header(path, &header) || header.param_count != nn_param_count) return false;
    FILE* f = fopen(path, "rb");
    if(f == NULL) return false;
    int saved_hunters = header.hunter_count;
    int saved_preys = header.count_agents - header.hunter_count;
    int prey_count = COUNT_AGENTS - HUNTER_COUNT;
    checkpoint_net_info info;
    double* saved = malloc(sizeof(double) * (size_t)header.count_agents * (size_t)nn_param_count);
    bool ok = saved != NULL && _fseeki64(f, (long long)sizeof(header), SEEK_SET) == 0;
    bool critics_loaded = false;

    if(ok && header.version == 1){
        // Altes Format: die Hall of Fame war die Population, aus der alle Agenten geklont wurden.
        ok = read_hall_of_fame(f, &hunter_hof, header.hof_size) && read_hall_of_fame(f, &prey_hof, header.hof_size);
        if(ok && hunter_hof.count > 0 && prey_hof.count > 0){
            for(int i = 0; i < HUNTER_COUNT; i++) copy_brain(&brains[i], &hunter_hof.brains[i % hunter_hof.count]);
            for(int i = 0; i < prey_count; i++) copy_brain(&brains[HUNTER_COUNT + i], &prey_hof.brains[i % prey_hof.count]);
        } else {
            ok = false;
        }
        hunter_hof.count = 0;
        prey_hof.count = 0;
        ok = ok && skip_nets(f, header.hunter_hof_count + header.prey_hof_count + (header.all_time_best_valid ? 1 : 0) + header.count_agents, header.param_count);
        if(ok && header.count_agents == COUNT_AGENTS && header.hunter_count == HUNTER_COUNT){
            for(int i = 0; ok && i < COUNT_AGENTS; i++) ok = read_params(f, critics[i].p, &info);
            critics_loaded = ok;
        }
    } else if(ok){
        ok = read_hall_of_fame(f, &hunter_hof, header.hunter_hof_count) && read_hall_of_fame(f, &prey_hof, header.prey_hof_count);
        for(int i = 0; ok && i < header.count_agents; i++) ok = read_params(f, saved + (size_t)i * (size_t)nn_param_count, &info);
        if(ok){
            assign_group(brains, 0, HUNTER_COUNT, saved, 0, saved_hunters);
            assign_group(brains, HUNTER_COUNT, prey_count, saved, saved_hunters, saved_preys);
        }
        for(int i = 0; ok && i < header.count_agents; i++) ok = read_params(f, saved + (size_t)i * (size_t)nn_param_count, &info);
        if(ok){
            assign_group(critics, 0, HUNTER_COUNT, saved, 0, saved_hunters);
            assign_group(critics, HUNTER_COUNT, prey_count, saved, saved_hunters, saved_preys);
            critics_loaded = true;
        }
    }
    free(saved);
    fclose(f);
    if(ok){
        printf("  Netze geladen: %s (%d Hunter, %d Preys%s, Hall of Fame %d/%d)\n", path, saved_hunters, saved_preys,
               critics_loaded ? " mit Critics" : ", Critics neu", hunter_hof.count, prey_hof.count);
    }
    return ok;
}

void persistence_begin_session(unsigned seed){
    bool loaded = false;
    if(selected_checkpoint[0] != '\0'){
        loaded = load_checkpoint(selected_checkpoint);
        if(!loaded) printf("  Checkpoint konnte nicht geladen werden, Training startet mit Zufallsnetzen: %s\n", selected_checkpoint);
    }

    time_t now = time(NULL);
    char stamp[32];
    strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", localtime(&now));
    _mkdir(PERSIST_DIR);
    snprintf(session_dir, sizeof(session_dir), "%s/session_%s_%dx%d", PERSIST_DIR, stamp, NN_HIDDEN_RT, NN_LAYERS_RT);
    for(int n = 2; _mkdir(session_dir) != 0 && n <= 9; n++){
        snprintf(session_dir, sizeof(session_dir), "%s/session_%s_%dx%d_%d", PERSIST_DIR, stamp, NN_HIDDEN_RT, NN_LAYERS_RT, n);
    }
    DIR* created = opendir(session_dir);
    if(created != NULL) closedir(created);
    if(created == NULL){
        printf("  Session-Ordner konnte nicht angelegt werden, es wird nichts gespeichert: %s\n", session_dir);
        session_dir[0] = '\0';
        return;
    }

    char path[PATH_LENGTH];
    snprintf(path, sizeof(path), "%s/session_config.cfg", session_dir);
    config_save(path);

    snprintf(path, sizeof(path), "%s/session_info.txt", session_dir);
    FILE* info = fopen(path, "w");
    if(info != NULL){
        fprintf(info, "start=%s\nseed=%u\nloaded_checkpoint=%s\n", stamp, seed, loaded ? selected_checkpoint : "");
        fprintf(info, "nn_input=%d\nnn_output=%d\nnn_hidden=%d\nnn_layers=%d\nnn_param_count=%d\n", NN_INPUT, NN_OUTPUT, NN_HIDDEN_RT, NN_LAYERS_RT, nn_param_count);
        fprintf(info, "hof_size=%d\nstichproben_groesse=%d\nmerz_faktor=%g\nmutation_strength=%g\nhof_epoch_probability=%g\n", HOF_SIZE, STICHPROBEN_GROESSE, MERZ_FAKTOR, MUTATION_STRENGTH, HOF_EPOCH_PROBABILITY);
        fprintf(info, "step_reward=%g\ncatch_reward=%g\nrarity_bonus=%g\nfirst_contact_bonus=%g\nassist_bonus=%g\nassist_cap=%d\nwall_penalty=%g\naction_z_clip=%g\n", STEP_REWARD, CATCH_REWARD, RARITY_BONUS, FIRST_CONTACT_BONUS, ASSIST_BONUS, ASSIST_CAP, WALL_PENALTY, ACTION_Z_CLIP);
        fprintf(info, "rl_gamma=%g\nactor_lr=%g\ncritic_lr=%g\naction_std=%g\nvalue_clip=%g\ngrad_clip=%g\n", RL_GAMMA, ACTOR_LR, CRITIC_LR, ACTION_STD, VALUE_CLIP, GRAD_CLIP);
        fprintf(info, "dt=%g\nmax_steps_per_epoch=%d\nsight_radius=%g\nhunter_sight_factor=%g\nbody_radius=%g\nborder_length=%g\neat_tolerance=%g\n", DT, MAX_STEPS_PER_EPOCH, SIGHT_RADIUS, HUNTER_SIGHT_FACTOR, BODY_RADIUS, BORDER_LENGTH, EAT_TOLERANCE);
        fprintf(info, "start_steps_per_epoch=%d\nsave_every_epochs=%d\n", START_STEPS_PER_EPOCH, SAVE_EVERY_EPOCHS);
        fclose(info);
    }

    snprintf(path, sizeof(path), "%s/training_log.csv", session_dir);
    training_log = fopen(path, "w");
    if(training_log != NULL) fprintf(training_log, "epoch,steps,step_limit,seconds,epoch_kind,catch_fraction,record,best_hunter_score,hunter_avg,prey_avg,actor_loss,critic_loss,updates,action_std,alive_prey,hunters_culled,preys_culled,hunter_generation,prey_generation,hunter_hof_count,prey_hof_count,rendered,prey_only_mode,nn_hidden,nn_layers,nn_params\n");
    snprintf(path, sizeof(path), "%s/agents_log.csv", session_dir);
    agents_log = fopen(path, "w");
    if(agents_log != NULL) fprintf(agents_log, "epoch,agent,role,frozen,score,fitness,alive\n");
    snprintf(path, sizeof(path), "%s/evolution_log.csv", session_dir);
    evolution_log = fopen(path, "w");
    if(evolution_log != NULL) fprintf(evolution_log, "epoch,group,type,target,source,target_fitness,source_fitness\n");
    printf("  Session-Ordner: %s (Checkpoint alle %d Epochen)\n", session_dir, SAVE_EVERY_EPOCHS);
}

void persistence_end_session(int last_epoch){
    if(session_dir[0] == '\0') return;
    if(last_epoch > 0 && last_epoch != last_saved_epoch) persistence_save_checkpoint(last_epoch);
    if(training_log != NULL) fclose(training_log);
    if(agents_log != NULL) fclose(agents_log);
    if(evolution_log != NULL) fclose(evolution_log);
    training_log = agents_log = evolution_log = NULL;
}
