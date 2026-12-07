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
#define CHECKPOINT_VERSION 1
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
    int32_t hof_size;
    int32_t hunter_queue_count;
    int32_t prey_queue_count;
    int32_t all_time_best_valid;
    int32_t preys_are_team;
    double record;
    double hunter_hof_avg;
    double prey_hof_avg;
    double max_speed_hunter;
    double max_speed_prey;
} checkpoint_header;

typedef struct checkpoint_net_info{
    double score;
    int32_t descendant_count;
    int32_t origin;
} checkpoint_net_info;

static char session_dir[PATH_LENGTH / 2] = "";
static char selected_checkpoint[PATH_LENGTH] = "";
static FILE* training_log = NULL;
static FILE* agents_log = NULL;
static FILE* hof_log = NULL;
static int last_saved_epoch = 0;

static bool write_net(FILE* f, const neural_net* net, double score, int descendant_count, char origin){
    checkpoint_net_info info = {score, descendant_count, origin};
    return fwrite(&info, sizeof(info), 1, f) == 1
        && fwrite(net->p, sizeof(double), (size_t)nn_param_count, f) == (size_t)nn_param_count;
}

static bool read_net(FILE* f, neural_net* net, checkpoint_net_info* info){
    return fread(info, sizeof(*info), 1, f) == 1
        && fread(net->p, sizeof(double), (size_t)nn_param_count, f) == (size_t)nn_param_count;
}

static bool skip_nets(FILE* f, int count, int param_count){
    long long bytes = (long long)count * ((long long)sizeof(checkpoint_net_info) + (long long)param_count * (long long)sizeof(double));
    return _fseeki64(f, bytes, SEEK_CUR) == 0;
}

static bool write_queue(FILE* f, const neural_net* queue, const double* scores, const char* origins, int write, int count){
    for(int q = 0; q < count; q++){
        int idx = (write - count + q + HOF_QUEUE_SIZE) % HOF_QUEUE_SIZE;
        if(!write_net(f, &queue[idx], scores[idx], 0, origins[idx])) return false;
    }
    return true;
}

bool persistence_save_checkpoint(int epoch){
    if(session_dir[0] == '\0') return false;
    char path[PATH_LENGTH];
    snprintf(path, sizeof(path), "%s/checkpoint_epoch_%06d.bin", session_dir, epoch);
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
    header.hunter_queue_count = hof_queue_count;
    header.prey_queue_count = prey_hof_queue_count;
    header.all_time_best_valid = all_time_best_hunter_brain_valid;
    header.preys_are_team = preys_are_team;
    header.record = agents_per_time;
    header.hunter_hof_avg = last_epoch_hof_avg;
    header.prey_hof_avg = last_epoch_prey_hof_avg;
    header.max_speed_hunter = MAX_SPEED_HUNTER;
    header.max_speed_prey = MAX_SPEED_PREY;

    bool ok = fwrite(&header, sizeof(header), 1, f) == 1;
    for(int i = 0; ok && i < HOF_SIZE; i++) ok = write_net(f, &hunter_hof[i].brain, hunter_hof[i].score_sum, hunter_hof[i].descendant_count, hunter_hof[i].origin);
    for(int i = 0; ok && i < HOF_SIZE; i++) ok = write_net(f, &prey_hof[i].brain, prey_hof[i].score_sum, prey_hof[i].descendant_count, prey_hof[i].origin);
    ok = ok && write_queue(f, hunter_hof_queue, hunter_hof_queue_scores, hunter_hof_queue_origins, hof_queue_write, hof_queue_count);
    ok = ok && write_queue(f, prey_hof_queue, prey_hof_queue_scores, prey_hof_queue_origins, prey_hof_queue_write, prey_hof_queue_count);
    if(ok && all_time_best_hunter_brain_valid) ok = write_net(f, &all_time_best_hunter_brain, agents_per_time, 0, 'B');
    for(int i = 0; ok && i < COUNT_AGENTS; i++){
        ok = write_net(f, agents[i].brain, is_hunter(i) ? hunter_score[i] : agents[i].score, agents[i].hof_parent_index, is_hunter(i) ? 'H' : 'P');
    }
    for(int i = 0; ok && i < COUNT_AGENTS; i++) ok = write_net(f, &critics[i], 0.0, 0, 'C');
    ok = (fclose(f) == 0) && ok;

    if(ok){
        last_saved_epoch = epoch;
        printf("  Checkpoint gespeichert: %s\n", path);
    } else {
        printf("  Fehler beim Schreiben des Checkpoints: %s\n", path);
    }
    return ok;
}

static void log_hof(int epoch, const char* group, const hunter_hof_entry* hof){
    for(int i = 0; i < HOF_SIZE; i++){
        fprintf(hof_log, "%d,%s,%d,%c,%.10g,%d\n", epoch, group, i, hof[i].origin, hof[i].score_sum, hof[i].descendant_count);
    }
}

void persistence_log_epoch(int epoch, double seconds, bool rendered){
    if(session_dir[0] == '\0') return;
    if(training_log != NULL){
        fprintf(training_log, "%d,%d,%.4f,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%d,%.6g,%d,%d,%d,%d,%d,%d,%d,%d\n",
                epoch, last_epoch_steps, seconds, agents_per_time, capt, last_epoch_hof_avg, last_epoch_prey_hof_avg,
                last_epoch_actor_loss, last_epoch_critic_loss, last_epoch_rl_updates, current_action_std, alive_prey,
                (int)last_epoch_culled, (int)last_epoch_prey_culled, hof_queue_count, prey_hof_queue_count, (int)rendered, (int)prey_only_mode, current_step_limit);
        fflush(training_log);
    }
    if(agents_log != NULL){
        for(int i = 0; i < COUNT_AGENTS; i++){
            fprintf(agents_log, "%d,%d,%s,%d,%.10g,%d\n", epoch, i, is_hunter(i) ? "hunter" : "prey", agents[i].hof_parent_index,
                    is_hunter(i) ? hunter_score[i] : agents[i].score, is_hunter(i) ? 1 : (int)!agents[i].tot);
        }
        fflush(agents_log);
    }
    if(hof_log != NULL){
        log_hof(epoch, "hunter", hunter_hof);
        log_hof(epoch, "prey", prey_hof);
        fflush(hof_log);
    }
    if(epoch % SAVE_EVERY_EPOCHS == 0) persistence_save_checkpoint(epoch);
}

static bool read_header(const char* path, checkpoint_header* header){
    FILE* f = fopen(path, "rb");
    if(f == NULL) return false;
    bool ok = fread(header, sizeof(*header), 1, f) == 1
        && memcmp(header->magic, CHECKPOINT_MAGIC, sizeof(header->magic)) == 0
        && header->version == CHECKPOINT_VERSION;
    fclose(f);
    return ok;
}

static bool find_last_checkpoint(const char* session_name, char* path, size_t path_size, checkpoint_header* header){
    char dir_path[PATH_LENGTH / 2];
    snprintf(dir_path, sizeof(dir_path), "%s/%s", PERSIST_DIR, session_name);
    DIR* dir = opendir(dir_path);
    if(dir == NULL) return false;
    int best_epoch = -1;
    struct dirent* entry;
    while((entry = readdir(dir)) != NULL){
        int epoch;
        if(sscanf(entry->d_name, "checkpoint_epoch_%d.bin", &epoch) == 1 && epoch > best_epoch) best_epoch = epoch;
    }
    closedir(dir);
    if(best_epoch < 0) return false;
    snprintf(path, path_size, "%s/checkpoint_epoch_%06d.bin", dir_path, best_epoch);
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
    for(int i = 0; i < name_count && listed < MAX_LISTED_CHECKPOINTS; i++){
        if(!find_last_checkpoint(names[i], paths[listed], sizeof(paths[listed]), &headers[listed])) continue;
        const checkpoint_header* h = &headers[listed];
        if(h->nn_input != NN_INPUT || h->nn_output != NN_OUTPUT || h->nn_hidden > NN_MAX_HIDDEN || h->nn_layers > NN_MAX_LAYERS) continue;
        if(listed == 0) printf("Gespeicherte Netze (%s):\n", PERSIST_DIR);
        printf("  [%d] %s | Epoche %d | %d Agenten, %d Jaeger | Netz %dx%d | Rekord %.4f | Hunter-AVG %.4f | Prey-AVG %.4f\n",
               listed + 1, names[i], h->epoch, h->count_agents, h->hunter_count, h->nn_hidden, h->nn_layers,
               h->record, h->hunter_hof_avg, h->prey_hof_avg);
        listed++;
    }
    for(int i = 0; i < name_count; i++) free(names[i]);
    free(names);
    if(listed == 0) return;

    char line[64];
    printf("Netze laden? (Enter = neu starten, 1-%d = laden): ", listed);
    fflush(stdout);
    if(fgets(line, sizeof(line), stdin) == NULL) return;
    int choice = atoi(line);
    if(choice < 1 || choice > listed) return;

    const checkpoint_header* h = &headers[choice - 1];
    snprintf(selected_checkpoint, sizeof(selected_checkpoint), "%s", paths[choice - 1]);
    if(h->nn_hidden != NN_HIDDEN_RT || h->nn_layers != NN_LAYERS_RT){
        printf("  Netzgroesse wird vom Checkpoint uebernommen: %d Neuronen, %d Hidden Layer\n", h->nn_hidden, h->nn_layers);
        NN_HIDDEN_RT = h->nn_hidden;
        NN_LAYERS_RT = h->nn_layers;
        nn_update_layout();
        config_save(CONFIG_FILE);
    }
}

static bool load_checkpoint(const char* path){
    checkpoint_header header;
    if(!read_header(path, &header) || header.param_count != nn_param_count) return false;
    FILE* f = fopen(path, "rb");
    if(f == NULL) return false;
    bool ok = _fseeki64(f, (long long)sizeof(header), SEEK_SET) == 0;
    checkpoint_net_info info;
    neural_net* net = malloc(sizeof(neural_net));
    if(net == NULL){ fclose(f); return false; }

    for(int group = 0; ok && group < 2; group++){
        hunter_hof_entry* hof = group == 0 ? hunter_hof : prey_hof;
        for(int i = 0; ok && i < header.hof_size; i++){
            ok = read_net(f, net, &info);
            if(!ok || i >= HOF_SIZE) continue;
            memcpy(hof[i].brain.p, net->p, sizeof(double) * (size_t)nn_param_count);
            hof[i].origin = (char)info.origin;
            hof[i].score_sum = 0.0;
            hof[i].descendant_count = 0;
        }
    }
    ok = ok && skip_nets(f, header.hunter_queue_count + header.prey_queue_count + (header.all_time_best_valid ? 1 : 0) + header.count_agents, header.param_count);

    bool critics_loaded = false;
    if(ok && header.count_agents == COUNT_AGENTS && header.hunter_count == HUNTER_COUNT){
        for(int i = 0; ok && i < COUNT_AGENTS; i++){
            ok = read_net(f, net, &info);
            if(ok) memcpy(critics[i].p, net->p, sizeof(double) * (size_t)nn_param_count);
        }
        critics_loaded = ok;
    }
    free(net);
    fclose(f);
    if(ok){
        printf("  Netze geladen: %s (Hall of Fame%s)\n", path, critics_loaded ? " + Critics" : ", Critics neu wegen anderer Agentenzahl");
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
    snprintf(session_dir, sizeof(session_dir), "%s/session_%s", PERSIST_DIR, stamp);
    for(int n = 2; _mkdir(session_dir) != 0 && n <= 9; n++){
        snprintf(session_dir, sizeof(session_dir), "%s/session_%s_%d", PERSIST_DIR, stamp, n);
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
        fprintf(info, "hof_size=%d\nhof_queue_size=%d\nstichproben_groesse=%d\nmerz_faktor=%g\n", HOF_SIZE, HOF_QUEUE_SIZE, STICHPROBEN_GROESSE, MERZ_FAKTOR);
        fprintf(info, "rl_gamma=%g\nactor_lr=%g\ncritic_lr=%g\naction_std=%g\nvalue_clip=%g\ngrad_clip=%g\n", RL_GAMMA, ACTOR_LR, CRITIC_LR, ACTION_STD, VALUE_CLIP, GRAD_CLIP);
        fprintf(info, "dt=%g\nmax_steps_per_epoch=%d\nsight_radius=%g\nbody_radius=%g\nborder_length=%g\neat_tolerance=%g\n", DT, MAX_STEPS_PER_EPOCH, SIGHT_RADIUS, BODY_RADIUS, BORDER_LENGTH, EAT_TOLERANCE);
        fprintf(info, "start_steps_per_epoch=%d\nsave_every_epochs=%d\n", START_STEPS_PER_EPOCH, SAVE_EVERY_EPOCHS);
        fclose(info);
    }

    snprintf(path, sizeof(path), "%s/training_log.csv", session_dir);
    training_log = fopen(path, "w");
    if(training_log != NULL) fprintf(training_log, "epoch,steps,seconds,record,best_hunter_score,hunter_hof_avg,prey_hof_avg,actor_loss,critic_loss,updates,action_std,alive_prey,hunters_culled,preys_culled,hunter_queue_count,prey_queue_count,rendered,prey_only_mode,step_limit\n");
    snprintf(path, sizeof(path), "%s/agents_log.csv", session_dir);
    agents_log = fopen(path, "w");
    if(agents_log != NULL) fprintf(agents_log, "epoch,agent,role,hof_parent,score,alive\n");
    snprintf(path, sizeof(path), "%s/hof_log.csv", session_dir);
    hof_log = fopen(path, "w");
    if(hof_log != NULL) fprintf(hof_log, "epoch,group,slot,origin,score_sum,descendant_count\n");
    printf("  Session-Ordner: %s (Checkpoint alle %d Epochen)\n", session_dir, SAVE_EVERY_EPOCHS);
}

void persistence_end_session(int last_epoch){
    if(session_dir[0] == '\0') return;
    if(last_epoch > 0 && last_epoch != last_saved_epoch) persistence_save_checkpoint(last_epoch);
    if(training_log != NULL) fclose(training_log);
    if(agents_log != NULL) fclose(agents_log);
    if(hof_log != NULL) fclose(hof_log);
    training_log = agents_log = hof_log = NULL;
}
