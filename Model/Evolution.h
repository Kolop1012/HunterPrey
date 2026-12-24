#ifndef EVOLUTION_H
#define EVOLUTION_H

// Evolutions-Modus: eine eigene Welt ohne Backpropagation. Jeder Agent hat ein Genom (Koerper, Fortpflanzung,
// Mutation) und ein eigenes Netz (Gewichte + Form werden vererbt). Energie ist die einzige Waehrung: sie entsteht
// nur im Gras, Preys grasen, Hunter fressen Preys, alles andere kostet. Fitness = Nachkommen.
// Fester Ablauf je Step: Sinne + Netz (parallel) -> Bewegung + Kosten (parallel) -> Grasen, Fressen, Tod,
// Fortpflanzung, Zuwanderung, Graswachstum (seriell). Kein GUI-Code hier.

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include "Config.h"
#include "NeuralLogic.h"

#define EVO_HUNTER 0
#define EVO_PREY   1

// Feste Kerneingaben plus Eingaben je Nachbar-Slot: Naehe-Vektor x/y, Geschwindigkeit x/y, relative Masse,
// Aussehen (3 Werte).
#define EVO_CORE_INPUT 5
#define EVO_SIZE_MIN 0.2
#define EVO_SIZE_MAX 5.0
#define EVO_SLOT_VALUES 8
// Anhang: 4 Wand-Abstaende, eigene Geschwindigkeit x/y, eigene Energie, Gras hier,
// mittlere Grasdichte im Sichtfenster, Richtung zu mehr Gras x/y (rechte minus linke bzw. untere minus obere Haelfte)
#define EVO_TAIL 11
#define EVO_SENSOR_INPUT (NN_NEIGHBOURS * EVO_SLOT_VALUES + EVO_TAIL)
#define EVO_INPUT (EVO_CORE_INPUT + EVO_SENSOR_INPUT)

// Gene. Die Abwaegungen (Kosten, Geschwindigkeit, Wendigkeit) sind fest verdrahtet, siehe evo_body_*() in Evolution.c.
typedef struct evo_genome{
    double size;        // Masse (1 = Grundgroesse): mehr Speicher, schneller, aber traeger und teurer
    double muscle;      // 0..1: Muskelbudget Hoechstgeschwindigkeit (1) gegen Wendigkeit (0)
    double sight;       // x Grund-Sichtweite, Kosten ~ sight^2
    double threshold;   // fruchtbar ab diesem Anteil der Kapazitaet
    double invest;      // Anteil der eigenen Energie fuers Kind
    double fertility;   // Steps seit Geburt bzw. letzter Fortpflanzung, bis man wieder fruchtbar ist
    double mutation;    // eigene Mutationsstaerke (vererbt und selbst mutiert)
    bool   sexual;      // true: nur mit Partner (beide sexuell, fruchtbar, in Fressreichweite); false: Teilung
    double wiring;      // 0..1: Anteil "Verbindung hinzufuegen" (Rest: entfernen) bei Verbindungs-Mutationen
    double hebb_rate;   // Staerke des Hebb-Lernens (0 = Gewichte bleiben wie geerbt)
    double hebb[4];     // Regel dw = rate * (A*pre*post + B*pre + C*post + D), nur fuer vorhandene Verbindungen
    double look[3];     // Aussehen 0..1: Ecken (3..8), Zacken (Vieleck -> Stern), Farbton innerhalb der Artfarbe
    double pref[3];     // bevorzugtes Aussehen eines Partners
    double tolerance;   // Partner wird akzeptiert, wenn |pref - Aussehen des Partners| <= tolerance (>= 1.74 = jeder)
    // Mutation & Lernen als Gene (nur benutzt mit evo_genetic_mutation; sonst gelten die Config-Werte)
    double mut_weights; // erwartete Gewichts-Mutationen je Geburt (x Mutations-Gen)
    double mut_sigma;   // Schrittweite einer Gewichts-Mutation
    double mut_struct;  // erwartete Verbindungs-Mutationen je Geburt (x Mutations-Gen)
    double arch_prob;   // Wahrscheinlichkeit einer Formmutation je Geburt
    double arch_step;   // Neuronen je Formmutation (gerundet, >= 1)
    double arch_noise;  // Rauschen auf die Eingaenge neuer Neuronen (x mut_sigma)
    double hebb_mut;    // Schrittweite, mit der die Hebb-Staerke mutiert
    double hebb_clip;   // Hebb-Lernen haelt jedes Gewicht innerhalb +-hebb_clip
    int    inputs;      // Anzahl aktiver Netzeingaenge (5 Pflichtsinne bis EVO_INPUT)
    bool   grass_precision; // false: Mittel der bedeckten Zellen, true: einzelne Zelle unter der Mitte
    // Eigene Mutationsrate je Gen (nur benutzt mit evo_gene_rates): Faktor auf die Mutationsstaerke dieses Gens.
    // Index = Gen-Index wie in evo_genome_values, danach Encoder-Breite, Schichten, GRU (EVO_RATE_HIDDEN ...).
    // Start 1 = unveraendert; vererbt wie ein Gen, mutiert normalverteilt mit evo_rate_mutation.
    double rate[34];
} evo_genome;

#define EVO_GENES 31   // Anzahl Gen-Werte in der Statistik (siehe evo_gene_names)
#define EVO_RATE_HIDDEN EVO_GENES
#define EVO_RATE_LAYERS (EVO_GENES + 1)
#define EVO_RATE_MEMORY (EVO_GENES + 2)
#define EVO_RATE_COUNT (EVO_GENES + 3)
_Static_assert(sizeof(((evo_genome*)0)->rate) / sizeof(double) == EVO_RATE_COUNT, "rate[] passt nicht zu EVO_RATE_COUNT");
extern const char* evo_gene_names[EVO_GENES];
void evo_genome_values(const evo_genome* g, double* v);      // die EVO_GENES Gen-Werte in der Reihenfolge von evo_gene_names
bool evo_mates_accept(const evo_genome* a, const evo_genome* b);   // wuerden sich beide als Partner akzeptieren?
// Netz-Ausgaenge: Wunsch x/y, optional Paarung und Investition, zuletzt optional Hunter-Groesse.
int  evo_output_count(const sim_config* c);
int  evo_mate_index(const sim_config* c);
int  evo_invest_index(const sim_config* c);
int  evo_pump_index(const sim_config* c, int species);
#define EVO_INVEST_MIN 0.02
#define EVO_INVEST_MAX 0.95

typedef struct evo_agent{
    bool       alive;
    int        species;          // EVO_HUNTER / EVO_PREY
    double     pos[2], vel[2];
    double     energy;
    long long  age;
    long long  since_birth_given;  // Steps seit der letzten eigenen Fortpflanzung (bzw. seit Geburt)
    evo_genome g;
    neural_net_f brain;          // das Netz, mit dem der Agent handelt (float; aendert sich durch Hebb-Lernen)
    neural_net born;             // das geerbte Netz; Kinder erben dieses, nicht das Gelernte (Darwin, nicht Lamarck)
    float*     h;                // GRU-Zustand (brain.L.memory Werte)
    float*     h_next;
    int        h_cap;
    int        synapses;         // vorhandene Verbindungen (Gewichte != 0) im geerbten Netz
    int        graze_cell;       // Startzelle der aktuellen Weide (-1 = keine)
    int        graze_steps;      // Steps mit Ueberlappung zur urspruenglichen Weide
    double     graze_pos[2], graze_radius;
    double     age_debt;         // angesammeltes Zusatz-Altern durch Hunger (ganze Steps wandern nach age)
    double     wish[2];          // Netz-Ausgabe dieses Steps
    int        wall_rebound[2];  // Richtung nach Wandkontakt, bis wieder Abstand zur Wand besteht
    double     mate;             // Paarungssignal, auf 0..1 abgebildet
    double     mate_previous;    // Vorwert fuer die geforderte Flanke von <= 0.1 auf >= 0.9
    bool       mate_pending;     // Flanke bleibt bis zu einer erfolgreichen Geburt vorgemerkt
    double     invest_net;       // vom Netz gewuenschte Investition 0.02..0.95 (nur mit evo_invest_output)
    double     pump_size, pump_next; // aktuelle und naechste Hunter-Masse, 0 wenn Pumpen aus
    double     log_size;         // log der aktuellen Masse fuer Groessen-Inputs
    uint64_t   rng;
    int        generation;
    int        children;
    long long  id;
    int        lin2;             // Linie des zweiten Elternteils (nur bei Paarung, sonst -1; nach einer Protokoll-Epoche wieder -1)
    int        lin;              // Abstammungs-Linie (Cluster-Linie der letzten Protokoll-Epoche), vom Elternteil geerbt; -1 = keine
    bool       lin_track, lin_mark; // Laufzeit-Hervorhebung; kein genetisches Merkmal
} evo_agent;

// Gras-Physik eines Gebiets: die allgemeinen Werte oder (mit evo_quadrants) die eines Quadranten.
typedef struct evo_grass_cfg{
    double grass_max, growth, seed, noise_scale, speck, threshold, contrast, shift;
} evo_grass_cfg;

// Welt-Drift durch Zuwanderung (evo_world_drift / evo_world_drift_all, Tabelle drift_table in Evolution.c):
// die ersten EVO_DRIFT_BASIC Werte driften mit evo_world_drift, alle EVO_DRIFT_COUNT mit evo_world_drift_all.
#define EVO_DRIFT_BASIC 17
#define EVO_DRIFT_COUNT 82
const char* evo_drift_name(int k);   // Registry-Schluessel des k-ten Drift-Werts

// Stagnation: veraendert sich die Population noch? Ereignisse je Art, siehe update_stagnation().
enum { EVO_STAG_BIRTHS, EVO_STAG_EATEN, EVO_STAG_STARVED, EVO_STAG_AGED, EVO_STAG_IMMIGRANTS, EVO_STAG_EVENTS };

typedef enum { EVO_PHASE_BASELINE, EVO_PHASE_EASY, EVO_PHASE_RAMP, EVO_PHASE_NORMAL } evo_phase;

typedef struct evo_species_stats{
    int    alive;
    long long births, deaths_eaten, deaths_starved, deaths_age, immigrants;
    // Ueberlebensdauer = Lebens-Steps / Todesfaelle (Sterberate-Schaetzung, zaehlt Lebende mit)
    double base_exposure, base_deaths;     // Zufalls-Basislinie (erste evo_baseline_steps)
    double ema_exposure, ema_deaths;       // gleitend ueber evo_survival_window
    double mean[EVO_GENES];                // Gen-Mittel, Reihenfolge wie evo_gene_names
    double mean_hidden, mean_memory, mean_layers, mean_energy, mean_age;
    double mean_density;                   // Anteil vorhandener Verbindungen
    double mean_speed;                     // Tempo / eigenes Hoechsttempo (0 = steht, 1 = Vollgas)
    double mate_share;                     // Anteil mit Paarungssignal >= 0.9; ohne evo_mate_output 1
    double mean_invest_net;                // mittlere Investition laut Netz (nur mit evo_invest_output)
    int    alive_q[4];                     // Lebende je Quadrant (0 oben links .. 3 unten rechts)
    int    max_generation;
} evo_species_stats;

#define EVO_GRID_PER_CELL 4.0   // mittlere Agenten je Zelle des Raumgitters
#define EVO_GRID_MAX 1024       // hoechstens so viele Zellen je Seite

typedef struct evo_world{
    sim_config cfg;                  // wie eingestellt (Eingaben, Automatisierung)
    sim_config eff;                  // womit die Welt rechnet: cfg mit den Drift-Faktoren, jeden Step neu
    bool       is_composite;
    int        quarter_index;        // -1 fuer die normale Welt, sonst 0..3
    struct evo_world* quarter_worlds[4];
    int        max_agents;           // Geburten-Grenze (lebende Agenten)
    int        slots;                // Array-Groesse = max_agents + Reserve fuer Zuwanderer
    evo_agent* agents;
    int        count;                // hoechster benutzter Index + 1 (schrumpft am Step-Ende, wenn oben nur Tote liegen)
    int        alive_n[2];           // Lebende je Art (spawn/kill fuehren sie mit)
    int*       free_heap;            // freie Plaetze als Min-Heap: spawn nimmt den kleinsten; veraltete Eintraege (>= count oder lebend) werden verworfen
    int        free_n, free_cap;
    int        pending[2];           // in diesem Step beschlossene, noch nicht eingesetzte Geburten je Art (reproduce)
    long long  step;
    long long  next_id;
    uint64_t   rng;
    uint64_t   serial_rng;           // unabhaengiger Zustand fuer rand() je isolierter Welt

    // Gras
    int        grid;
    double*    grass;                // aktuelle Energie je Zelle
    double*    fertility;            // 0..1, aus dem Rauschen
    double*    zshift;               // Verschiebung des Rauschens je Zelle (waechst beim Abgrasen)
    double*    zshift_tmp;
    double     noise_seed;
    double*    grass_sat;
    unsigned char* cell_q;           // Quadrant je Graszelle (0 oben links .. 3 unten rechts)
    evo_grass_cfg gq[4];             // Gras-Physik je Quadrant (ohne evo_quadrants alle gleich), jeden Step aktualisiert
    double     grass_total;          // Gras-Energie der ganzen Karte (nach Wachstum und Begrenzung, jeden Step)
    double     grass_limit;          // Grenze mit evo_grass_cap (sonst 0)
    double     grass_ref;            // groesste Gras-Energie je Zelle aller Gebiete (Normierung der Sinne und der Anzeige)            // Summen-Tabelle (grid+1)^2 des Grases, jeden Step neu: Fenster-Mittel in O(1)

    // Raumgitter fuer die Nachbarsuche
    int        sgrid;                // Zellen je Seite; build_grid passt das jeden Step an die Dichte an (EVO_GRID_PER_CELL)
    double     scell;
    double     max_radius;           // groesster Koerperradius der Lebenden (Reichweite der Fress- und Partnersuche)
    int*       cell_start;           // [2 * sgrid^2 + 1]: Eintraege von Art s in Zelle c liegen in cell_start[s*cells + c] .. [s*cells + c + 1]
    int*       cell_items;
    double*    cell_pos;             // [2 * slots] Position je Eintrag von cell_items (zusammenhaengend, fuer die Nachbarsuche)
    unsigned char* cell_sp;          // [slots] Art je Eintrag von cell_items
    int*       agent_cell;

    float*     inputs;               // [slots * EVO_INPUT]

    evo_phase  phase;
    long long  phase_since;
    long long  last_birth[2];        // Step der letzten Geburt je Art (fuer die Zuwanderung)
    double     immigrant_energy[2];  // artspezifische Startenergie nach Migrations-Balance
    double     migration_scale[4];   // Startwerte zum Normieren der additiven Balance-Schritte
    bool       migration_balance_on;
    double     easy;                 // 0 = voll leicht, 1 = normal (Uebergang)
    evo_species_stats st[2];
    double     auto_start[CFG_AUTO_MAX];
    double     drift_log[EVO_DRIFT_COUNT];   // Welt-Drift: log des Faktors je Wert (Zufallslauf, ein Schritt je Zuwanderer)
    double     drift_f[EVO_DRIFT_COUNT];     // geltender Faktor (1 = keine Drift), jeden Step aktualisiert

    // Stagnation (alle evo_stagnation_window Steps neu bewertet)
    double     stagnation;                      // 0 = lebendig .. 1 = steht (Mittel beider Arten)
    double     stag_species[2];
    double     stag_steps[2];                   // Lebens-Steps je Ereignis im letzten Fenster (-1 = kein Ereignis)
    long long  stag_count[2][EVO_STAG_EVENTS];  // Ereignisse im letzten Fenster je Art und Sorte
    double     stag_drift;                      // Schrittweite der letzten Drift durch Stagnation (0 = keine)
    long long  stag_since;                      // Beginn des laufenden Fensters
    long long  stag_start[2][EVO_STAG_EVENTS];  // Zaehlerstaende bei Fensterbeginn
    double     stag_exposure[2];                // Lebens-Steps je Art im laufenden Fenster

    // Verlauf fuer die Anzeige: alle EVO_HIST_EVERY Steps die Populationen
    #define EVO_HIST_MAX 2000
    #define EVO_HIST_EVERY 100
    int        hist_count;
    float      hist_pop[2][EVO_HIST_MAX];

    FILE*      log;
    char       session_dir[512];
} evo_world;

evo_world* evo_create(const sim_config* cfg, unsigned seed);
void       evo_destroy(evo_world* w);
void       evo_step(evo_world* w);
// Kombinierte, schreibgeschuetzte Momentaufnahme fuer Anzeige und Cluster; nur bei Bedarf aufrufen.
void       evo_prepare_view(evo_world* w);
// Epochenbeginn: Automatisierungen anwenden, bei evo_reset_epochs Welt neu aufsetzen.
void       evo_epoch_begin(evo_world* w, int epoch);
// Epochenende: Statistik ausrechnen, CSV-Zeile schreiben.
void       evo_epoch_end(evo_world* w, int epoch, double seconds);
void       evo_update_stats(evo_world* w);
void       evo_open_log(evo_world* w, const char* root_dir, unsigned seed);
const char* evo_phase_name(evo_phase p);

// Abgeleitete Koerperwerte (feste Abwaegungen)
double evo_mass(const evo_agent* a);
double evo_radius(const evo_world* w, const evo_agent* a);
double evo_top_speed(const evo_world* w, const evo_agent* a);
double evo_agility(const evo_world* w, const evo_agent* a);
double evo_sight(const evo_world* w, const evo_agent* a);
double evo_capacity(const evo_world* w, const evo_agent* a);
// Ueberlebensdauer (Steps) einer Art: gleitend bzw. Basislinie
double evo_survival(const evo_world* w, int species);
double evo_baseline_survival(const evo_world* w, int species);
double evo_fertility_at(const evo_world* w, int cx, int cy);
// Groesste Gras-Energie je Zelle (fuer Normierung und Anzeige)
double evo_grass_reference(const evo_world* w);

#endif
