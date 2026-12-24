#include <stdio.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <windows.h>
#include "../Model/Config.h"
#include "../Model/NeuralLogic.h"
#include "../Model/Simulation.h"
#include "../Model/Training.h"
#include "../Model/Persistence.h"
#include "../View/View.h"
#include "../Model/Evolution.h"
#include "../Model/EvoLineage.h"
#include "App.h"

app_state app;

static evo_lineage app_lineage_data;
static bool app_lineage_ready = false;

const evo_lineage* app_lineage(void){
    return app_lineage_ready ? &app_lineage_data : NULL;
}

evo_lineage* app_lineage_rw(void){
    return app_lineage_ready ? &app_lineage_data : NULL;
}

static bool evo_view_stale = true;

void app_prepare_evo_view(void){
    if(app.evo == NULL || !evo_view_stale) return;
    evo_prepare_view(app.evo);
    evo_view_stale = false;
}

static void toggle_render_mode(void){
    app.force_render = !app.force_render;
    if(app.force_render){
        printf("  [V] Rendering aktiviert\n");
    } else {
        app.a->cfg.render_start_epoch = 2000000000;
        app.pending_cfg.render_start_epoch = app.a->cfg.render_start_epoch;
        app.skip_current_epoch = true;
        printf("  [V] Fast Training aktiviert\n");
    }
}

// Evolutions-Modus: V schaltet zwischen gezeichneter Welt und schnellem Durchlauf (das Dashboard laeuft weiter).
static void toggle_evo_render(void){
    app.evo_render = !app.evo_render;
    if(app.evo_render) app.render_running = true;   // ein geschlossenes Fenster kommt wieder
    dashboard_set_rendering(app.evo_render);
    printf("  [V] %s\n", app.evo_render ? "Rendering aktiviert" : "Fast Training aktiviert");
}

void app_pump_input(void){
    static bool v_prev_state = false;
    bool v_now = (GetAsyncKeyState('V') & 0x8000) != 0;
    if(v_now && !v_prev_state && app.evo != NULL) toggle_evo_render();
    else if(v_now && !v_prev_state && app.a != NULL) toggle_render_mode();
    v_prev_state = v_now;
    view_pump_events();
}

void app_apply_pending(HWND parent){
    if(app.a == NULL) return;
    wchar_t report[512];
    if(cfg_validate_report(&app.pending_cfg, report, 512) > 0) printf("Config angepasst: %ls\n", report);
    bool needs_restart = false;
    for(int i = 0; i < cfg_param_count(); i++){
        const cfg_param* p = cfg_param_at(i);
        if(p->apply != CFG_RESTART || cfg_get(&app.pending_cfg, p) == cfg_get(&app.a->cfg, p)) continue;
        // Max. Agenten aendert nur im Everything-Mode die Netzform; sonst gilt es ab der naechsten Epoche.
        if(strcmp(p->key, "agent_input_cap") == 0 && !app.a->cfg.everything_mode && !app.pending_cfg.everything_mode) continue;
        needs_restart = true;
    }
    // Die Input-Groesse kann sich auch ueber andere Parameter aendern (Hive-Mind: Anzahl Jaeger).
    if(cfg_nn_input(&app.pending_cfg) != cfg_nn_input(&app.a->cfg)) needs_restart = true;
    if(cfg_hunter_slots(&app.pending_cfg) != app.a->hunter_slots) needs_restart = true;   // Hunter-Plaetze
    if(needs_restart){
        int answer = MessageBoxW(parent,
            L"Die Netzform wurde geaendert. Alle Netze und der Trainingsstand werden zurueckgesetzt. Fortfahren?",
            L"Neustart des Trainings", MB_YESNO | MB_ICONWARNING | MB_TOPMOST);
        if(answer != IDYES){
            app.pending_cfg = app.a->cfg;
            return;
        }
        app.a->cfg = app.pending_cfg;
        arena_reset_all(app.a);
        app.pending_valid = false;
        app.selected_agent = -1;
        printf("  Netzform geaendert (Encoder %dx%d, GRU %d), Training zurueckgesetzt\n", app.a->layout.hidden, app.a->layout.layers, app.a->layout.memory);
        return;
    }
    // LIVE-Parameter wirken sofort, der Rest beim naechsten Epochenbeginn.
    for(int i = 0; i < cfg_param_count(); i++){
        const cfg_param* p = cfg_param_at(i);
        if(p->apply == CFG_LIVE) cfg_set(&app.a->cfg, p, cfg_get(&app.pending_cfg, p));
    }
    app.pending_valid = true;
}

static int find_auto(const sim_config* cfg, const char* key){
    for(int k = 0; k < cfg->auto_count; k++) if(strcmp(cfg->autos[k].key, key) == 0) return k;
    return -1;
}

int app_auto_state(const char* key){
    if(app.a == NULL) return 0;
    int k = find_auto(&app.a->cfg, key);
    if(k < 0) return 0;
    return app.a->cfg.autos[k].bypass ? 2 : 1;
}

int app_toggle_auto_bypass(const char* key){
    if(app.a == NULL) return -1;
    int k = find_auto(&app.a->cfg, key);
    if(k < 0) return -1;
    bool on = !app.a->cfg.autos[k].bypass;
    app.a->cfg.autos[k].bypass = on;
    int kp = find_auto(&app.pending_cfg, key);
    if(kp >= 0) app.pending_cfg.autos[kp].bypass = on;
    printf("  Automatisierung %s: %s\n", key, on ? "Bypass (Wert von Hand)" : "laeuft wieder");
    return on ? 1 : 0;
}

void app_fix_selection(arena* a, bool always_new){
    if(app.selected_agent < 0 || a == NULL) return;
    bool want_hunter = app.selected_is_hunter != 0;
    int cur = app.selected_agent;
    bool valid = !always_new && cur < a->count_agents
        && sim_is_hunter(a, cur) == want_hunter
        && (want_hunter || !a->agents[cur].tot);
    if(valid) return;
    int matching = 0;
    for(int i = 0; i < a->count_agents; i++)
        if(sim_is_hunter(a, i) == want_hunter && (want_hunter || !a->agents[i].tot)) matching++;
    if(matching == 0){
        app.selected_agent = -1;
        return;
    }
    int target = rand() % matching;
    for(int i = 0; i < a->count_agents; i++){
        if(sim_is_hunter(a, i) != want_hunter || (!want_hunter && a->agents[i].tot)) continue;
        if(target-- == 0){
            app.selected_agent = i;
            return;
        }
    }
}

void app_run_evo(void){
    evo_world* w = app.evo;
    evo_lineage_init(&app_lineage_data);
    app_lineage_ready = true;
    for(int e = 1; e <= w->cfg.epochs; e++){
        double t0 = omp_get_wtime();
        evo_epoch_begin(w, e);
        evo_view_stale = true;
        if(e == w->cfg.render_start_epoch) app.evo_render = true;
        bool rendered = false;
        for(int s = 0; s < w->cfg.evo_epoch_steps; s++){
            evo_step(w);
            evo_view_stale = true;
            if(app.evo_render && app.render_running){
                if(s % 50 == 0){
                    evo_update_stats(w);   // Kennzahlen fuer die Anzeige
                    evo_view_stale = false;
                }
                view_evo_frame(w, e);
                rendered = true;
                if(s % 16 == 0) app_pump_input();
            } else if(s % 128 == 0){
                app_pump_input();
            }
        }
        evo_epoch_end(w, e, omp_get_wtime() - t0);
        evo_view_stale = true;
        app_prepare_evo_view();
        if(w->cfg.evo_lineage && evo_lineage_due(&app_lineage_data, e)) evo_lineage_record(&app_lineage_data, w, e);
        if(app.evo_live_cluster) view_cluster_show(w, NULL);   // Live-Cluster: neu rechnen, Fenster auffrischen
        dashboard_record_evo_epoch(w, e, omp_get_wtime() - t0, rendered);
        view_dashboard_repaint();
        app.last_epoch_done = e;
    }
}

void app_run(void){
    arena* a = app.a;
    for(int e = 0; e < a->cfg.epochs; e++){
        app_pump_input();
        if(app.pending_valid){
            a->cfg = app.pending_cfg;
            cfg_validate(&a->cfg);
            app.pending_valid = false;
        }
        app.skip_current_epoch = false;
        bool render = (app.force_render || (e + 1) >= a->cfg.render_start_epoch) && app.render_running;
        double epoch_start = omp_get_wtime();
        if(arena_epoch_begin(a, e + 1)){
            app_fix_selection(a, true);
            while(arena_epoch_running(a) && (!render || !app.skip_current_epoch)){
                app_pump_input();
                if(app.force_render && !render) break;
                int step = arena_epoch_step(a);
                if(render) view_arena_frame(a, e + 1, step);
            }
        }
        arena_epoch_end(a, e + 1);
        double epoch_seconds = omp_get_wtime() - epoch_start;
        char culled_str[64] = "";
        if(a->last_epoch_culled || a->last_epoch_prey_culled){
            if(a->last_epoch_culled && a->last_epoch_prey_culled){
                snprintf(culled_str, sizeof(culled_str), " - Hunters GEMERZT! Preys GEMERZT!");
            } else if(a->last_epoch_culled){
                snprintf(culled_str, sizeof(culled_str), " - Hunters GEMERZT!");
            } else {
                snprintf(culled_str, sizeof(culled_str), " - Preys GEMERZT!");
            }
        }
        printf("Epoche %d | Fangquote: %.1f%% | Rekord: %.4f | Hunter-AVG: %.4f | Prey-AVG: %.4f | ActorLoss: %.6f | Updates: %d | Geboren: %d | LR %.2g, N-Step %.1f%s%s\n",
               e + 1, 100.0 * a->last_epoch_catch_fraction, a->record_hunter_score, a->last_epoch_hunter_avg, a->last_epoch_prey_avg, a->last_epoch_actor_loss, a->last_epoch_rl_updates, a->last_epoch_born_prey,
               a->mean_actor_lr, a->mean_n_step,
               a->last_epoch_kind == EPOCH_HOF_HUNTERS ? " [HOF-Hunter]" : (a->last_epoch_kind == EPOCH_HOF_PREYS ? " [HOF-Preys]"
               : (a->last_epoch_kind == EPOCH_ANCHOR_PREYS ? " [Anker-Test Hunter]" : (a->last_epoch_kind == EPOCH_ANCHOR_HUNTERS ? " [Anker-Test Preys]" : ""))), culled_str);
        for(int g = 0; g < 2; g++){
            if(!isnan(a->last_anchor_score[g])) printf("  Anker-Test %s: %.3f\n", g == 0 ? "Hunter" : "Preys", a->last_anchor_score[g]);
            if(a->last_epoch_plateau[g]) printf("  Plateau bei den %s erkannt%s\n", g == 0 ? "Huntern" : "Preys",
                                                a->cfg.pbt_architecture ? ": naechste Generation bekommt Formmutationen" : "");
        }
        if(a->last_epoch_grew) printf("  Net2Net: alle Netze gewachsen auf Encoder %dx%d, GRU %d (%d Parameter)\n", a->layout.hidden, a->layout.layers, a->layout.memory, a->layout.param_count);
        persistence_log_epoch(a, e + 1, epoch_seconds, render);
        dashboard_record_epoch(a, e + 1, epoch_seconds, render);
        app.last_epoch_done = e + 1;
    }
    view_dashboard_repaint();
}
