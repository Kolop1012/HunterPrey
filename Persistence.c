#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <windows.h>
#include <direct.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"
#include "Training.h"
#include "Persistence.h"

#define CHECKPOINT_MAGIC "HPNETCK1"
#define CHECKPOINT_VERSION 2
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
static FILE* training_log = NULL;
static FILE* agents_log = NULL;
static FILE* evolution_log = NULL;
static int last_saved_epoch = 0;

static bool write_net(const nn_layout* layout, FILE* f, const neural_net* net, double score, int number, char origin){
    checkpoint_net_info info = {score, number, origin};
    return fwrite(&info, sizeof(info), 1, f) == 1
        && fwrite(net->p, sizeof(double), (size_t)layout->param_count, f) == (size_t)layout->param_count;
}

static bool read_params(const nn_layout* layout, FILE* f, double* params, checkpoint_net_info* info){
    return fread(info, sizeof(*info), 1, f) == 1
        && fread(params, sizeof(double), (size_t)layout->param_count, f) == (size_t)layout->param_count;
}

static bool skip_nets(FILE* f, int count, int param_count){
    long long bytes = (long long)count * ((long long)sizeof(checkpoint_net_info) + (long long)param_count * (long long)sizeof(double));
    return _fseeki64(f, bytes, SEEK_CUR) == 0;
}

bool persistence_save_checkpoint(arena* a, int epoch){
    if(session_dir[0] == '\0') return false;
    char path[PATH_LENGTH];
    snprintf(path, sizeof(path), "%s/checkpoint_epoch_%06d_%dx%d.bin", session_dir, epoch, a->layout.hidden, a->layout.layers);
    FILE* f = fopen(path, "wb");
    if(f == NULL){
        printf("  Checkpoint konnte nicht gespeichert werden: %s\n", path);
        return false;
    }

    checkpoint_header header = {0};
    memcpy(header.magic, CHECKPOINT_MAGIC, sizeof(header.magic));
    header.version = CHECKPOINT_VERSION;
    header.epoch = epoch;
    header.nn_input = a->layout.input;
    header.nn_output = a->layout.output;
    header.nn_hidden = a->layout.hidden;
    header.nn_layers = a->layout.layers;
    header.param_count = a->layout.param_count;
    header.count_agents = a->count_agents;
    header.hunter_count = a->cfg.hunter_count;
    header.hof_size = HOF_SIZE;
    header.hunter_hof_count = a->hunter_hof.count;
    header.prey_hof_count = a->prey_hof.count;
    header.preys_are_team = a->cfg.preys_are_team;
    header.record = a->record_hunter_score;
    header.hunter_avg = a->last_epoch_hunter_avg;
    header.prey_avg = a->last_epoch_prey_avg;
    header.max_speed_hunter = a->cfg.max_speed_hunter;
    header.max_speed_prey = a->cfg.max_speed_prey;

    bool ok = fwrite(&header, sizeof(header), 1, f) == 1;
    for(int i = 0; ok && i < a->hunter_hof.count; i++) ok = write_net(&a->layout, f, &a->hunter_hof.brains[i], a->hunter_hof.fitness[i], a->hunter_hof.epoch[i], 'A');
    for(int i = 0; ok && i < a->prey_hof.count; i++) ok = write_net(&a->layout, f, &a->prey_hof.brains[i], a->prey_hof.fitness[i], a->prey_hof.epoch[i], 'A');
    for(int i = 0; ok && i < a->count_agents; i++) ok = write_net(&a->layout, f, &a->brains[sim_brain_slot(a, i)], a->agents[i].score, i, sim_is_hunter(a, i) ? 'H' : 'P');
    for(int i = 0; ok && i < a->count_agents; i++) ok = write_net(&a->layout, f, &a->critics[sim_brain_slot(a, i)], 0.0, i, 'C');
    ok = (fclose(f) == 0) && ok;

    if(ok){
        last_saved_epoch = epoch;
        printf("  Checkpoint gespeichert: %s\n", path);
    } else {
        printf("  Fehler beim Schreiben des Checkpoints: %s\n", path);
    }
    return ok;
}

void persistence_log_epoch(arena* a, int epoch, double seconds, bool rendered){
    if(session_dir[0] == '\0') return;
    static const char* kind_names[] = {"normal", "hof_hunters", "hof_preys"};
    if(training_log != NULL){
        fprintf(training_log, "%d,%d,%d,%.4f,%s,%.6g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%d,%.6g,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
                epoch, a->last_epoch_steps, a->current_step_limit, seconds, kind_names[a->last_epoch_kind], a->last_epoch_catch_fraction,
                a->record_hunter_score, a->best_hunter_score, a->last_epoch_hunter_avg, a->last_epoch_prey_avg,
                a->last_epoch_actor_loss, a->last_epoch_critic_loss, a->last_epoch_rl_updates, a->current_action_std, a->alive_prey,
                (int)a->last_epoch_culled, (int)a->last_epoch_prey_culled, a->hunter_generation, a->prey_generation,
                a->hunter_hof.count, a->prey_hof.count, (int)rendered, a->layout.hidden, a->layout.layers, a->layout.param_count);
        fflush(training_log);
    }
    if(agents_log != NULL){
        for(int i = 0; i < a->count_agents; i++){
            fprintf(agents_log, "%d,%d,%s,%d,%.10g,%.6g,%d\n", epoch, i, sim_is_hunter(a, i) ? "hunter" : "prey", (int)a->agent_frozen[i],
                    a->agents[i].score, a->agent_fitness[i], sim_is_hunter(a, i) ? 1 : (int)!a->agents[i].tot);
        }
        fflush(agents_log);
    }
    if(evolution_log != NULL && a->evolution_event_count > 0){
        for(int i = 0; i < a->evolution_event_count; i++){
            const evolution_event* event = &a->evolution_events[i];
            fprintf(evolution_log, "%d,%s,%s,%d,%d,%.6g,%.6g\n", epoch, event->group == 'H' ? "hunter" : "prey",
                    event->type == 'H' ? "hall_of_fame" : (event->type == 'M' ? "mutated_copy" : "copy"),
                    event->target, event->source, event->target_fitness, event->source_fitness);
        }
        fflush(evolution_log);
    }
    if(a->cfg.save_every_epochs > 0 && epoch % a->cfg.save_every_epochs == 0) persistence_save_checkpoint(a, epoch);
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
    char pattern[PATH_LENGTH];
    snprintf(pattern, sizeof(pattern), "%s/checkpoint_epoch_*.bin", dir_path);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if(h == INVALID_HANDLE_VALUE) return false;
    int best_epoch = -1;
    char best_name[PATH_LENGTH] = "";
    do {
        int epoch;
        bool matches = sscanf(fd.cFileName, "checkpoint_epoch_%d_%*dx%*d.bin", &epoch) == 1 || sscanf(fd.cFileName, "checkpoint_epoch_%d.bin", &epoch) == 1;
        if(matches && epoch > best_epoch){
            best_epoch = epoch;
            snprintf(best_name, sizeof(best_name), "%s", fd.cFileName);
        }
    } while(FindNextFileA(h, &fd));
    FindClose(h);
    if(best_epoch < 0) return false;
    snprintf(path, path_size, "%s/%s", dir_path, best_name);
    return read_header(path, header);
}

static int compare_names_descending(const void* a, const void* b){
    return strcmp(*(const char* const*)b, *(const char* const*)a);
}

int persistence_list_sessions(int nn_hidden, int nn_layers, int nn_input, session_option* out, int max_count){
    char pattern[PATH_LENGTH];
    snprintf(pattern, sizeof(pattern), "%s/*", PERSIST_DIR);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if(h == INVALID_HANDLE_VALUE) return 0;

    char** names = NULL;
    int name_count = 0;
    do {
        if(!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        if(strncmp(fd.cFileName, "session_", 8) != 0) continue;
        char** grown = realloc(names, sizeof(char*) * (size_t)(name_count + 1));
        if(grown == NULL) break;
        names = grown;
        names[name_count] = strdup(fd.cFileName);
        if(names[name_count] == NULL) break;
        name_count++;
    } while(FindNextFileA(h, &fd));
    FindClose(h);
    qsort(names, (size_t)name_count, sizeof(char*), compare_names_descending);

    int listed = 0;
    for(int i = 0; i < name_count && listed < max_count; i++){
        checkpoint_header header;
        char path[PATH_LENGTH];
        if(!find_last_checkpoint(names[i], path, sizeof(path), &header)) continue;
        if(header.nn_input != nn_input || header.nn_output != NN_OUTPUT
           || header.nn_hidden != nn_hidden || header.nn_layers != nn_layers) continue;
        session_option* o = &out[listed++];
        snprintf(o->session, sizeof(o->session), "%s", names[i]);
        snprintf(o->path, sizeof(o->path), "%s", path);
        o->epoch = header.epoch;
        o->count_agents = header.count_agents;
        o->hunter_count = header.hunter_count;
        o->nn_hidden = header.nn_hidden;
        o->nn_layers = header.nn_layers;
        o->nn_input = header.nn_input;
        o->record = header.record;
        o->hunter_avg = header.hunter_avg;
        o->prey_avg = header.prey_avg;
    }
    for(int i = 0; i < name_count; i++) free(names[i]);
    free(names);
    return listed;
}

static bool read_hall_of_fame(const nn_layout* layout, FILE* f, hall_of_fame* hof, int count){
    checkpoint_net_info info;
    double* params = malloc(sizeof(double) * (size_t)layout->param_count);
    if(params == NULL) return false;
    bool ok = true;
    hof->count = 0;
    for(int i = 0; ok && i < count; i++){
        ok = read_params(layout, f, params, &info);
        if(!ok || i >= HOF_SIZE) continue;
        memcpy(hof->brains[i].p, params, sizeof(double) * (size_t)layout->param_count);
        hof->fitness[i] = info.score;
        hof->epoch[i] = info.number;
        hof->count = i + 1;
    }
    free(params);
    return ok;
}

// Verteilt gespeicherte Netze einer Gruppe reihum auf die kompakten Sippen-Slots
// (Hunter: ab 0, Preys: ab SIPPEN_MAX), auch bei anderer Agentenzahl.
static void assign_loaded_group(const nn_layout* layout, neural_net* dest, int slot_base, int sippen, const double* saved, int saved_first, int saved_count){
    for(int s = 0; s < sippen; s++){
        const double* source = saved + (size_t)(saved_first + s % saved_count) * (size_t)layout->param_count;
        memcpy(dest[slot_base + s].p, source, sizeof(double) * (size_t)layout->param_count);
    }
}

static bool load_checkpoint(arena* a, const char* path){
    checkpoint_header header;
    if(!read_header(path, &header) || header.param_count != a->layout.param_count) return false;
    FILE* f = fopen(path, "rb");
    if(f == NULL) return false;
    int saved_hunters = header.hunter_count;
    int saved_preys = header.count_agents - header.hunter_count;
    int hunter_tribes = sim_sippen_count(&a->cfg, a->cfg.hunter_count);
    int prey_tribes = sim_sippen_count(&a->cfg, a->count_agents_base - a->cfg.hunter_count);
    checkpoint_net_info info;
    double* saved = malloc(sizeof(double) * (size_t)header.count_agents * (size_t)a->layout.param_count);
    bool ok = saved != NULL && _fseeki64(f, (long long)sizeof(header), SEEK_SET) == 0;
    bool critics_loaded = false;

    if(ok && header.version == 1){
        // Altes Format: die Hall of Fame war die Population, aus der alle Agenten geklont wurden.
        ok = read_hall_of_fame(&a->layout, f, &a->hunter_hof, header.hof_size) && read_hall_of_fame(&a->layout, f, &a->prey_hof, header.hof_size);
        if(ok && a->hunter_hof.count > 0 && a->prey_hof.count > 0){
            for(int s = 0; s < hunter_tribes; s++) copy_brain(&a->layout, &a->brains[s], &a->hunter_hof.brains[s % a->hunter_hof.count]);
            for(int s = 0; s < prey_tribes; s++) copy_brain(&a->layout, &a->brains[SIPPEN_MAX + s], &a->prey_hof.brains[s % a->prey_hof.count]);
        } else {
            ok = false;
        }
        a->hunter_hof.count = 0;
        a->prey_hof.count = 0;
        ok = ok && skip_nets(f, header.hunter_hof_count + header.prey_hof_count + (header.all_time_best_valid ? 1 : 0) + header.count_agents, header.param_count);
        if(ok && header.count_agents == a->count_agents && header.hunter_count == a->cfg.hunter_count){
            for(int s = 0; ok && s < header.hunter_count; s++) ok = read_params(&a->layout, f, a->critics[s % hunter_tribes].p, &info);
            for(int s = 0; ok && s < saved_preys; s++) ok = read_params(&a->layout, f, a->critics[SIPPEN_MAX + s % prey_tribes].p, &info);
            critics_loaded = ok;
        }
    } else if(ok){
        ok = read_hall_of_fame(&a->layout, f, &a->hunter_hof, header.hunter_hof_count) && read_hall_of_fame(&a->layout, f, &a->prey_hof, header.prey_hof_count);
        for(int i = 0; ok && i < header.count_agents; i++) ok = read_params(&a->layout, f, saved + (size_t)i * (size_t)a->layout.param_count, &info);
        if(ok){
            assign_loaded_group(&a->layout, a->brains, 0, hunter_tribes, saved, 0, saved_hunters);
            assign_loaded_group(&a->layout, a->brains, SIPPEN_MAX, prey_tribes, saved, saved_hunters, saved_preys);
        }
        for(int i = 0; ok && i < header.count_agents; i++) ok = read_params(&a->layout, f, saved + (size_t)i * (size_t)a->layout.param_count, &info);
        if(ok){
            assign_loaded_group(&a->layout, a->critics, 0, hunter_tribes, saved, 0, saved_hunters);
            assign_loaded_group(&a->layout, a->critics, SIPPEN_MAX, prey_tribes, saved, saved_hunters, saved_preys);
            critics_loaded = true;
        }
    }
    free(saved);
    fclose(f);
    if(ok){
        printf("  Netze geladen: %s (%d Hunter, %d Preys%s, Hall of Fame %d/%d)\n", path, saved_hunters, saved_preys,
               critics_loaded ? " mit Critics" : ", Critics neu", a->hunter_hof.count, a->prey_hof.count);
    }
    return ok;
}

void persistence_begin_session(arena* a, unsigned seed, const char* checkpoint_path){
    bool loaded = false;
    if(checkpoint_path != NULL && checkpoint_path[0] != '\0'){
        loaded = load_checkpoint(a, checkpoint_path);
        if(!loaded) printf("  Checkpoint konnte nicht geladen werden, Training startet mit Zufallsnetzen: %s\n", checkpoint_path);
    }

    time_t now = time(NULL);
    char stamp[32];
    strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", localtime(&now));
    _mkdir(PERSIST_DIR);
    snprintf(session_dir, sizeof(session_dir), "%s/session_%s_%dx%d", PERSIST_DIR, stamp, a->layout.hidden, a->layout.layers);
    for(int n = 2; _mkdir(session_dir) != 0 && n <= 9; n++){
        snprintf(session_dir, sizeof(session_dir), "%s/session_%s_%dx%d_%d", PERSIST_DIR, stamp, a->layout.hidden, a->layout.layers, n);
    }
    DWORD attr = GetFileAttributesA(session_dir);
    if(attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY)){
        printf("  Session-Ordner konnte nicht angelegt werden, es wird nichts gespeichert: %s\n", session_dir);
        session_dir[0] = '\0';
        return;
    }

    char path[PATH_LENGTH];
    snprintf(path, sizeof(path), "%s/session_config.cfg", session_dir);
    cfg_save_file(&a->cfg, path);

    snprintf(path, sizeof(path), "%s/session_info.txt", session_dir);
    FILE* info = fopen(path, "w");
    if(info != NULL){
        fprintf(info, "start=%s\nseed=%u\nloaded_checkpoint=%s\n", stamp, seed, loaded ? checkpoint_path : "");
        fprintf(info, "nn_input=%d\nnn_output=%d\nnn_hidden=%d\nnn_layers=%d\nnn_param_count=%d\n", a->layout.input, a->layout.output, a->layout.hidden, a->layout.layers, a->layout.param_count);
        fprintf(info, "hof_size=%d\nstichproben_groesse=%d\nmerz_faktor=%g\nmutation_strength=%g\nhof_epoch_probability=%g\n", HOF_SIZE, a->cfg.stichproben_groesse, a->cfg.merz_faktor, a->cfg.mutation_strength, a->cfg.hof_epoch_probability);
        fprintf(info, "step_reward=%g\ncatch_reward=%g\nrarity_bonus=%g\nfirst_contact_bonus=%g\nassist_bonus=%g\nassist_cap=%d\nwall_penalty=%g\naction_z_clip=%g\n", a->cfg.step_reward, a->cfg.catch_reward, a->cfg.rarity_bonus, a->cfg.first_contact_bonus, a->cfg.assist_bonus, a->cfg.assist_cap, a->cfg.wall_penalty, a->cfg.action_z_clip);
        fprintf(info, "rl_gamma=%g\nactor_lr=%g\ncritic_lr=%g\naction_std=%g\nvalue_clip=%g\ngrad_clip=%g\n", a->cfg.rl_gamma, a->cfg.actor_lr, a->cfg.critic_lr, a->cfg.action_std, a->cfg.value_clip, a->cfg.grad_clip);
        fprintf(info, "dt=%g\nmax_steps_per_epoch=%d\nsight_radius=%g\nhunter_sight_factor=%g\nbody_radius=%g\nborder_length=%g\neat_tolerance=%g\n", a->cfg.dt, a->cfg.max_steps_per_epoch, a->cfg.sight_radius, a->cfg.hunter_sight_factor, a->cfg.body_radius, a->cfg.border_length, a->cfg.eat_tolerance);
        fprintf(info, "start_steps_per_epoch=%d\nsave_every_epochs=%d\n", a->cfg.start_steps_per_epoch, a->cfg.save_every_epochs);
        fclose(info);
    }

    snprintf(path, sizeof(path), "%s/training_log.csv", session_dir);
    training_log = fopen(path, "w");
    if(training_log != NULL) fprintf(training_log, "epoch,steps,step_limit,seconds,epoch_kind,catch_fraction,record,best_hunter_score,hunter_avg,prey_avg,actor_loss,critic_loss,updates,action_std,alive_prey,hunters_culled,preys_culled,hunter_generation,prey_generation,hunter_hof_count,prey_hof_count,rendered,nn_hidden,nn_layers,nn_params\n");
    snprintf(path, sizeof(path), "%s/agents_log.csv", session_dir);
    agents_log = fopen(path, "w");
    if(agents_log != NULL) fprintf(agents_log, "epoch,agent,role,frozen,score,fitness,alive\n");
    snprintf(path, sizeof(path), "%s/evolution_log.csv", session_dir);
    evolution_log = fopen(path, "w");
    if(evolution_log != NULL) fprintf(evolution_log, "epoch,group,type,target,source,target_fitness,source_fitness\n");
    printf("  Session-Ordner: %s (Checkpoint alle %d Epochen)\n", session_dir, a->cfg.save_every_epochs);
}

void persistence_end_session(arena* a, int last_epoch){
    if(session_dir[0] == '\0') return;
    if(last_epoch > 0 && last_epoch != last_saved_epoch) persistence_save_checkpoint(a, last_epoch);
    if(training_log != NULL) fclose(training_log);
    if(agents_log != NULL) fclose(agents_log);
    if(evolution_log != NULL) fclose(evolution_log);
    training_log = agents_log = evolution_log = NULL;
}
