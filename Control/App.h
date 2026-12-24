#ifndef APP_H
#define APP_H

#include <stdbool.h>
#include <windows.h>
#include "../Model/Config.h"
#include "../Model/Simulation.h"

typedef enum { DASH_METRICS, DASH_PARAMS } dashboard_mode;

// Controller-Zustand: Eingaben der Views landen hier, die Hauptschleife
// (app_run) verarbeitet sie und steuert Model (arena) und View.
typedef struct app_state{
    arena* a;                 // aktuell genau eine Arena; spaeter Array fuer Multi-Arena (NULL im Evolutions-Modus)
    struct evo_world* evo;    // Evolutions-Modus (sonst NULL)
    sim_config pending_cfg;   // gewuenschte Config (param_adjust_view schreibt hier rein)
    bool pending_valid;       // CFG_EPOCH-Aenderungen uebernehmen beim naechsten Epochenbeginn
    bool render_running;      // Arena-Fenster offen
    bool force_render;        // V-Taste: Rendern erzwingen
    bool evo_render;          // Evolutions-Modus: Welt zeichnen (V schaltet um)
    bool evo_live_cluster;    // Evolutions-Modus: Cluster-Analyse nach jeder Epoche (Knopf im Dashboard)
    bool skip_current_epoch;  // Enter: Epoche abbrechen
    int selected_agent;       // Agent fuer die AgentPOV-Ansicht (-1 = keiner)
    int selected_is_hunter;   // Rolle der Auswahl, damit sie epochenuebergreifend erhalten bleibt
    dashboard_mode dashboard_mode;
    int last_epoch_done;
} app_state;

extern app_state app;

// Hotkeys + Fenster-Nachrichten; aus dem Step-Loop heraus aufgerufen.
void app_pump_input(void);

// Aktualisiert den kombinierten Evolutions-Snapshot nur nach einer Aenderung der Welt.
void app_prepare_evo_view(void);

// Abstammungs-Protokoll (nur im Evolutions-Modus; NULL, solange die Hauptschleife nicht laeuft)
struct evo_lineage;
const struct evo_lineage* app_lineage(void);
struct evo_lineage* app_lineage_rw(void);   // schreibender Zugriff (Markierung/Verfolgung aus der Abstammungs-Ansicht)

// Aus dem param_adjust_view: pending_cfg wurde von der View befuellt.
// LIVE-Parameter wirken sofort, EPOCH-Parameter beim naechsten Epochenbeginn,
// RESTART-Parameter (Netzform) nach Rueckfrage mit vollem Reset.
void app_apply_pending(HWND parent);
// Bypass einer Automatisierung umschalten (laufende Arena + pending_cfg). -1 = Parameter nicht automatisiert, sonst neuer Zustand.
int app_toggle_auto_bypass(const char* key);
// 0 = nicht automatisiert, 1 = automatisiert, 2 = automatisiert, aber im Bypass
int app_auto_state(const char* key);

// Haelt die AgentPOV-Auswahl aufrecht: waegelt einen zufaelligen Agenten
// derselben Rolle (Hunter/Prey), wenn immer_new gesetzt ist oder die aktuelle
// Auswahl ungueltig wurde (Index weg, Prey gestorben).
void app_fix_selection(arena* a, bool always_new);

void app_run(void);
// Hauptschleife des Evolutions-Modus (app.evo)
void app_run_evo(void);

#endif
