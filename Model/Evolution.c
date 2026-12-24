#include <math.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <direct.h>
#include <omp.h>
#include "Evolution.h"
#include "Movement.h"

// Kleine Startnetze liefern oft fast null; die Paarungs-Ausgabe muss trotzdem beide Schwellenbereiche erreichen.
#define EVO_MATE_OUTPUT_GAIN 64.0

// ===== Zufall (eigener Zustand je Welt und je Agent, damit die parallelen Schleifen nichts teilen) =====

static uint64_t xs_next(uint64_t* s){
    uint64_t x = *s ? *s : 0x9E3779B97F4A7C15ull;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1Dull;
}
static double urand(uint64_t* s){ return (double)(xs_next(s) >> 11) * (1.0 / 9007199254740992.0); }
static double grand(uint64_t* s){
    double u1 = urand(s), u2 = urand(s);
    if(u1 < 1e-300) u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}
static double clampd(double v, double lo, double hi){ return v < lo ? lo : (v > hi ? hi : v); }

// ===== Rauschen (3D Value-Noise + fBm). z ist die "Zeit"-Achse: Verschieben entlang z laesst die Flecken wandern. =====

static double hash3(int x, int y, int z, uint32_t seed){
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + (uint32_t)z * 2147483647u + seed * 974634337u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return (double)h / 4294967295.0;
}
static double smooth(double t){ return t * t * (3.0 - 2.0 * t); }
static double lerp(double a, double b, double t){ return a + (b - a) * t; }
static int pmod(int a, int p){
    if(p <= 0) return a;
    int r = a % p;
    return r < 0 ? r + p : r;
}
// period > 0: Gitter wiederholt sich alle period Einheiten in x und y (kachelbar, fuer die Welt ohne Waende).
static double vnoise(double x, double y, double z, uint32_t seed, int period){
    int xi = (int)floor(x), yi = (int)floor(y), zi = (int)floor(z);
    double tx = smooth(x - xi), ty = smooth(y - yi), tz = smooth(z - zi);
    int x0 = pmod(xi, period), x1 = pmod(xi + 1, period), y0 = pmod(yi, period), y1 = pmod(yi + 1, period);
    double c[2];
    for(int dz = 0; dz < 2; dz++){
        double a = lerp(hash3(x0, y0, zi + dz, seed), hash3(x1, y0, zi + dz, seed), tx);
        double b = lerp(hash3(x0, y1, zi + dz, seed), hash3(x1, y1, zi + dz, seed), tx);
        c[dz] = lerp(a, b, ty);
    }
    return lerp(c[0], c[1], tz);
}
static double fbm(double x, double y, double z, int octaves, uint32_t seed, int period){
    double sum = 0.0, amp = 1.0, norm = 0.0, f = 1.0;
    for(int o = 0; o < octaves; o++){
        sum += amp * vnoise(x * f, y * f, z * f, seed + (uint32_t)o * 101u, period > 0 ? period * (int)f : 0);
        norm += amp;
        amp *= 0.5;
        f *= 2.0;
    }
    return sum / norm;
}

// ===== Welt-Drift =====
// Jeder Zuwanderer laesst Welt-Werte, die kein Gen bestimmt, einen Zufallsschritt im Logarithmus machen
// (Standardabweichung evo_drift_strength, begrenzt auf +-ln(evo_drift_limit)).
//   evo_world_drift:     die ersten EVO_DRIFT_BASIC Werte; die Quadranten-Werte folgen dem Faktor ihres allgemeinen Werts.
//   evo_world_drift_all: alle EVO_DRIFT_COUNT Werte, jeder mit eigenem Faktor.
// w->cfg bleibt, wie es eingestellt ist (Eingaben und Automatisierung wirken weiter); die Welt rechnet mit
// w->eff = w->cfg, darin jeder Drift-Wert x drift_f (auf den Bereich der Registry begrenzt). Alles in dieser
// Datei liest w->eff; nur Aufbau, Automatisierung und Speichern benutzen w->cfg.

typedef struct { const char* key; int share; bool gene_switch; } drift_entry;
// share: Faktor dieses Eintrags gilt, wenn nur evo_world_drift an ist (-1 = dann keine Drift)
// gene_switch: mit evo_genetic_mutation ist der Wert ein Gen-Startwert und driftet nicht
#define DQ(q) {"evo_q" #q "_grass_max", 0, false}, {"evo_q" #q "_grass_growth", 1, false}, \
              {"evo_q" #q "_grass_seed", 2, false}, {"evo_q" #q "_shift_rate", 3, false}
#define DN(q) {"evo_q" #q "_noise_scale", -1, false}, {"evo_q" #q "_speck_amount", -1, false}, \
              {"evo_q" #q "_fertile_threshold", -1, false}, {"evo_q" #q "_grass_contrast", -1, false}
static const drift_entry drift_table[] = {
    {"evo_grass_max", 0, false}, {"evo_grass_growth", 1, false}, {"evo_grass_seed", 2, false}, {"evo_shift_rate", 3, false},
    {"evo_cost_base", 4, false}, {"evo_cost_move", 5, false}, {"evo_cost_turn", 6, false}, {"evo_cost_sight", 7, false},
    {"evo_cost_neuron", 8, false}, {"evo_cost_synapse", 9, false}, {"evo_graze_rate", 10, false},
    {"evo_graze_efficiency", 11, false}, {"evo_catch_efficiency", 12, false}, {"evo_body_value", 13, false},
    {"evo_max_age", 14, false}, {"evo_birth_overhead", 15, false}, {"evo_predation_size_ratio", 16, false},
    DQ(1), DQ(2), DQ(3), DQ(4),
    // nur mit evo_world_drift_all
    {"evo_noise_scale", -1, false}, {"evo_speck_amount", -1, false}, {"evo_fertile_threshold", -1, false},
    {"evo_grass_contrast", -1, false}, {"evo_shift_diffusion", -1, false},
    DN(1), DN(2), DN(3), DN(4),
    {"max_speed_hunter", -1, false}, {"max_speed_prey", -1, false}, {"hunter_agility", -1, false}, {"prey_agility", -1, false},
    {"sight_radius", -1, false}, {"hunter_sight_factor", -1, false}, {"body_radius", -1, false}, {"eat_tolerance", -1, false},
    {"evo_speed_range", -1, false}, {"evo_capacity", -1, false}, {"evo_start_energy", -1, false},
    {"evo_immigrant_energy", -1, false}, {"evo_min_birth_energy", -1, false}, {"evo_hunter_share", -1, false},
    {"evo_graze_move_penalty", -1, false}, {"evo_graze_dwell", -1, false}, {"evo_crowding", -1, false},
    {"evo_hunger_aging", -1, false}, {"evo_action_noise", -1, false},
    {"evo_weight_mutations", -1, true}, {"evo_weight_sigma", -1, true}, {"evo_struct_mutations", -1, true},
    {"evo_arch_mutation", -1, true}, {"evo_arch_step", -1, true}, {"evo_arch_noise", -1, true},
    {"evo_hebb_mut", -1, true}, {"evo_hebb_clip", -1, true}, {"evo_rate_mutation", -1, false},
};
_Static_assert(sizeof(drift_table) / sizeof(drift_table[0]) == EVO_DRIFT_COUNT, "EVO_DRIFT_COUNT passt nicht zu drift_table");

const char* evo_drift_name(int k){ return drift_table[k].key; }

static bool migration_balance_controls_parameter(const char* key){
    static const char* const controlled[] = {
        "evo_graze_efficiency", "evo_catch_efficiency", "max_speed_prey", "max_speed_hunter",
        "prey_agility", "hunter_agility", "evo_predation_size_ratio", "evo_immigrant_energy"
    };
    for(int i = 0; i < (int)(sizeof(controlled) / sizeof(controlled[0])); i++){
        if(strcmp(key, controlled[i]) == 0) return true;
    }
    return false;
}

static double drift_limit_log(const evo_world* w){ return w->cfg.evo_drift_limit > 1.0 ? log(w->cfg.evo_drift_limit) : 0.0; }

// w->eff aus w->cfg und den Drift-Faktoren neu bilden (jeden Step: Config und Schalter sind live aenderbar).
static void refresh_drift(evo_world* w){
    static const cfg_param* params[EVO_DRIFT_COUNT];
    static bool looked_up = false;
    if(!looked_up){
        for(int k = 0; k < EVO_DRIFT_COUNT; k++){
            params[k] = cfg_param_find(drift_table[k].key);
            if(params[k] == NULL) printf("  Welt-Drift: unbekannter Schluessel %s\n", drift_table[k].key);
        }
        looked_up = true;
    }
    double lim = drift_limit_log(w);
    bool basic = w->cfg.evo_world_drift, all = w->cfg.evo_world_drift_all;
    w->eff = w->cfg;
    for(int k = 0; k < EVO_DRIFT_COUNT; k++){
        const cfg_param* p = params[k];
        int src = all ? k : (basic ? drift_table[k].share : -1);
        if(p == NULL || (drift_table[k].gene_switch && w->cfg.evo_genetic_mutation)) src = -1;
        if(w->cfg.evo_migration_balance && migration_balance_controls_parameter(drift_table[k].key)) src = -1;
        double f = src >= 0 ? exp(clampd(w->drift_log[src], -lim, lim)) : 1.0;
        w->drift_f[k] = f;
        if(f == 1.0) continue;
        double v = clampd(cfg_get(&w->cfg, p) * f, p->min, p->max);
        cfg_set(&w->eff, p, p->type == CFG_T_INT ? floor(v + 0.5) : v);
    }
}

// Jeder driftende Welt-Wert macht einen Schritt der Groesse sigma (ein Zuwanderer: evo_drift_strength).
static void drift_world(evo_world* w, double sigma){
    double lim = drift_limit_log(w);
    int n = w->cfg.evo_world_drift_all ? EVO_DRIFT_COUNT : EVO_DRIFT_BASIC;
    for(int k = 0; k < n; k++){
        if(w->cfg.evo_migration_balance && migration_balance_controls_parameter(drift_table[k].key)) continue;
        w->drift_log[k] = clampd(w->drift_log[k] + sigma * grand(&w->rng), -lim, lim);
    }
}

// Gras-Physik je Quadrant aus der Konfiguration lesen (live aenderbar, daher jeden Step).
static void refresh_grass_cfg(evo_world* w){
    const sim_config* c = &w->eff;
    double ref = 0.0;
    refresh_drift(w);
    for(int q = 0; q < 4; q++){
        evo_grass_cfg* g = &w->gq[q];
        if(c->evo_quadrants){
            g->grass_max = c->evo_q_grass_max[q]; g->growth = c->evo_q_grass_growth[q]; g->seed = c->evo_q_grass_seed[q];
            g->noise_scale = c->evo_q_noise_scale[q]; g->speck = c->evo_q_speck_amount[q];
            g->threshold = c->evo_q_fertile_threshold[q]; g->contrast = c->evo_q_grass_contrast[q]; g->shift = c->evo_q_shift_rate[q];
        } else {
            g->grass_max = c->evo_grass_max; g->growth = c->evo_grass_growth; g->seed = c->evo_grass_seed;
            g->noise_scale = c->evo_noise_scale; g->speck = c->evo_speck_amount;
            g->threshold = c->evo_fertile_threshold; g->contrast = c->evo_grass_contrast; g->shift = c->evo_shift_rate;
        }
        if(g->grass_max > ref) ref = g->grass_max;
    }
    w->grass_ref = ref > 1e-12 ? ref : 1.0;
}

double evo_grass_reference(const evo_world* w){ return w->grass_ref; }

// Fruchtbarkeit einer Zelle: grosse Flecken (fBm ueber der Schwelle) + kleine Sprenkel (hochfrequent, nur die Spitzen).
double evo_fertility_at(const evo_world* w, int cx, int cy){
    const sim_config* c = &w->eff;
    const evo_grass_cfg* gc = &w->gq[w->cell_q[cy * w->grid + cx]];
    // Ohne Waende muss das Rauschen am Rand nahtlos weitergehen: ganzzahlige Fleckenzahl je Seite, Gitter periodisch.
    int period = c->evo_wrap ? (int)floor(gc->noise_scale + 0.5) : 0;
    if(c->evo_wrap && period < 1) period = 1;
    double scale = c->evo_wrap ? (double)period : gc->noise_scale;
    // Mit Quadranten ist jeder Quadrant eine eigene alte Arena: eigene Koordinaten (0..1 ueber den Quadranten),
    // "Flecken je Seite" bezogen auf die Quadranten-Seite, eigenes Rauschen.
    int q = w->cell_q[cy * w->grid + cx];
    int half = w->grid / 2;
    int lx = cx, ly = cy, gx = w->grid, gy = w->grid;
    if(c->evo_quadrants){
        lx = cx >= half ? cx - half : cx;
        ly = cy >= half ? cy - half : cy;
        gx = cx >= half ? w->grid - half : half;
        gy = cy >= half ? w->grid - half : half;
    }
    double u = ((double)lx + 0.5) / (double)gx * scale;
    double v = ((double)ly + 0.5) / (double)gy * scale;
    double z = w->zshift[cy * w->grid + cx];
    uint32_t seed = (uint32_t)w->noise_seed + (c->evo_quadrants ? (uint32_t)q * 7919u : 0u);
    double base = fbm(u, v, z, c->evo_noise_octaves, seed, period);
    double thr = gc->threshold;
    double f = clampd((base - thr) / (1.0 - thr + 1e-9), 0.0, 1.0);
    double s = vnoise(u * 9.0, v * 9.0, z * 3.0, seed + 7777u, period * 9);
    if(s > 0.82) f += gc->speck * (s - 0.82) / 0.18;
    return clampd(f, 0.0, 1.0);
}

// Fruchtbarkeit aller Zellen: Rauschen (+ Sprenkel), optional auf die staerkste Stelle normiert und mit dem
// Kontrast-Exponenten geschaerft (wenige dichte Flecken, dazwischen fast nichts).
static void recompute_fertility(evo_world* w){
    int cells = w->grid * w->grid;
    refresh_grass_cfg(w);
    double mx[4] = {0.0, 0.0, 0.0, 0.0};   // Normierung je Gebiet (ohne Quadranten sind alle vier gleich)
    // je Zelle unabhaengig (kein Zufall): parallel, Ergebnis gleich wie seriell
    #pragma omp parallel for schedule(static) reduction(max:mx[:4])
    for(int cy = 0; cy < w->grid; cy++){
        for(int cx = 0; cx < w->grid; cx++){
            int k = cy * w->grid + cx;
            w->fertility[k] = evo_fertility_at(w, cx, cy);
            int q = w->eff.evo_quadrants ? w->cell_q[k] : 0;
            if(w->fertility[k] > mx[q]) mx[q] = w->fertility[k];
        }
    }
    #pragma omp parallel for schedule(static)
    for(int k = 0; k < cells; k++){
        int q = w->eff.evo_quadrants ? w->cell_q[k] : 0;
        const evo_grass_cfg* gc = &w->gq[w->cell_q[k]];
        double norm = (w->eff.evo_grass_normalize && mx[q] > 1e-9) ? 1.0 / mx[q] : 1.0;
        double f = w->fertility[k] * norm;
        if(gc->contrast != 1.0 && f > 0.0) f = pow(f, gc->contrast);
        w->fertility[k] = f;
        double cap = f * gc->grass_max;
        if(w->grass[k] > cap) w->grass[k] = cap;
    }
}

// Abgrasen erhoeht zshift der Zelle; die Glaettung verteilt das auf die Nachbarn, damit ganze Flecken wandern.
static void diffuse_shift(evo_world* w){
    double d = w->eff.evo_shift_diffusion;
    if(d <= 0.0) return;
    int G = w->grid;
    #pragma omp parallel for schedule(static)
    for(int cy = 0; cy < G; cy++){
        for(int cx = 0; cx < G; cx++){
            double sum = 0.0;
            int n = 0;
            bool wrap = w->eff.evo_wrap;
            if(cx > 0 || wrap){ sum += w->zshift[cy * G + pmod(cx - 1, G)]; n++; }
            if(cx < G - 1 || wrap){ sum += w->zshift[cy * G + pmod(cx + 1, G)]; n++; }
            if(cy > 0 || wrap){ sum += w->zshift[pmod(cy - 1, G) * G + cx]; n++; }
            if(cy < G - 1 || wrap){ sum += w->zshift[pmod(cy + 1, G) * G + cx]; n++; }
            double z = w->zshift[cy * G + cx];
            w->zshift_tmp[cy * G + cx] = z + d * (sum / (double)n - z);
        }
    }
    double* t = w->zshift; w->zshift = w->zshift_tmp; w->zshift_tmp = t;
}

static int cell_of(const evo_world* w, double x, double y){
    double L = w->eff.border_length;
    int cx = (int)(x / L * w->grid), cy = (int)(y / L * w->grid);
    cx = cx < 0 ? 0 : (cx >= w->grid ? w->grid - 1 : cx);
    cy = cy < 0 ? 0 : (cy >= w->grid ? w->grid - 1 : cy);
    return cy * w->grid + cx;
}

// ===== Welt ohne Waende (Torus) =====

// Kuerzester Abstand entlang einer Achse (ueber den Rand, wenn die Welt keine Waende hat).
static inline double wrap_delta(const evo_world* w, double d){
    if(!w->eff.evo_wrap) return d;
    double L = w->eff.border_length;
    if(d > 0.5 * L) d -= L;
    else if(d < -0.5 * L) d += L;
    return d;
}

static void graze_bounds(double pos, double radius, double cell, int grid, bool wrap, int* lo, int* hi){
    if(radius >= 0.5 * cell * grid){
        *lo = 0;
        *hi = grid - 1;
        return;
    }
    *lo = (int)floor((pos - radius) / cell);
    *hi = (int)floor((pos + radius) / cell);
    if(wrap && *hi - *lo + 1 >= grid){
        *lo = 0;
        *hi = grid - 1;
    } else if(!wrap){
        if(*lo < 0) *lo = 0;
        if(*hi >= grid) *hi = grid - 1;
    }
}

static bool graze_covers(const evo_world* w, const evo_agent* a, int x, int y, double cell, double radius){
    double dx = fabs(wrap_delta(w, (x + 0.5) * cell - a->pos[0])) - 0.5 * cell;
    double dy = fabs(wrap_delta(w, (y + 0.5) * cell - a->pos[1])) - 0.5 * cell;
    if(dx < 0.0) dx = 0.0;
    if(dy < 0.0) dy = 0.0;
    return dx * dx + dy * dy < radius * radius;
}

// Zellbereich [*lo, *hi] um Zelle c mit Radius range im Raumgitter; mit Torus ueber den Rand (Index dann mit
// scell_wrap() abbilden), ohne Torus am Rand abgeschnitten. Nie doppelt, wenn das Fenster die ganze Welt umfasst.
static void cell_span(const evo_world* w, int c, int range, int* lo, int* hi){
    *lo = c - range;
    *hi = c + range;
    if(w->eff.evo_wrap){
        if(*hi - *lo + 1 >= w->sgrid){ *lo = 0; *hi = w->sgrid - 1; }
    } else {
        if(*lo < 0) *lo = 0;
        if(*hi > w->sgrid - 1) *hi = w->sgrid - 1;
    }
}
static inline int scell_wrap(const evo_world* w, int g){ return pmod(g, w->sgrid); }

// ===== Koerper: feste Abwaegungen =====

static const evo_world* agent_world(const evo_world* w, const evo_agent* a){
    if(!w->is_composite) return w;
    double mid = w->cfg.border_length * 0.5;
    int q = (a->pos[0] >= mid ? 1 : 0) + (a->pos[1] >= mid ? 2 : 0);
    return w->quarter_worlds[q];
}

double evo_mass(const evo_agent* a){ return a->pump_size > 0.0 ? a->pump_size : a->g.size; }
double evo_radius(const evo_world* w, const evo_agent* a){ return agent_world(w, a)->eff.body_radius * sqrt(evo_mass(a)); }
static double base_speed(const evo_world* w, int species){ return species == EVO_HUNTER ? w->eff.max_speed_hunter : w->eff.max_speed_prey; }
// Groesse: schneller (m^0.25), aber traeger (m^-0.25). Muskel: 0 = wendig, 1 = schnell.
double evo_top_speed(const evo_world* w, const evo_agent* a){
    w = agent_world(w, a);
    return base_speed(w, a->species) * (0.5 + (w->eff.evo_speed_range - 0.5) * a->g.muscle) * pow(evo_mass(a), 0.25);
}
double evo_agility(const evo_world* w, const evo_agent* a){
    w = agent_world(w, a);
    double base = a->species == EVO_HUNTER ? w->eff.hunter_agility : w->eff.prey_agility;
    return clampd(base * (1.5 - a->g.muscle) * pow(evo_mass(a), -0.25), 0.001, 1.0);
}
double evo_sight(const evo_world* w, const evo_agent* a){
    w = agent_world(w, a);
    double base = w->eff.sight_radius * (a->species == EVO_HUNTER ? w->eff.hunter_sight_factor : 1.0);
    return base * a->g.sight;
}
double evo_capacity(const evo_world* w, const evo_agent* a){ return agent_world(w, a)->eff.evo_capacity * evo_mass(a); }
static double evo_available_speed(const evo_world* w, const evo_agent* a){
    return evo_top_speed(w, a) * energy_fraction(a->energy, evo_capacity(w, a));
}
static int brain_neurons(const evo_agent* a){ return a->brain.L.hidden * a->brain.L.layers + a->brain.L.memory; }

const char* evo_gene_names[EVO_GENES] = {"size", "muscle", "sight", "threshold", "invest", "fertility", "mutation", "sexual",
                                         "wiring", "hebb_rate", "hebb_a", "hebb_b", "hebb_c", "hebb_d",
                                         "look_corners", "look_spikes", "look_shade", "pref_corners", "pref_spikes", "pref_shade",
                                         "tolerance", "mut_weights", "mut_sigma", "mut_struct", "arch_prob", "arch_step",
                                         "arch_noise", "hebb_mut", "hebb_clip", "inputs", "grass_precision"};

// Mutations- und Lern-Parameter: mit evo_genetic_mutation aus dem Genom, sonst fest aus der Config
static double gm_weights(const evo_world* w, const evo_genome* g){ return w->eff.evo_genetic_mutation ? g->mut_weights : w->eff.evo_weight_mutations; }
static double gm_sigma(const evo_world* w, const evo_genome* g){ return w->eff.evo_genetic_mutation ? g->mut_sigma : w->eff.evo_weight_sigma; }
static double gm_struct(const evo_world* w, const evo_genome* g){ return w->eff.evo_genetic_mutation ? g->mut_struct : w->eff.evo_struct_mutations; }
static double gm_arch_prob(const evo_world* w, const evo_genome* g){ return w->eff.evo_genetic_mutation ? g->arch_prob : w->eff.evo_arch_mutation; }
static int    gm_arch_step(const evo_world* w, const evo_genome* g){
    int s = w->eff.evo_genetic_mutation ? (int)lround(g->arch_step) : w->eff.evo_arch_step;
    return s > 0 ? s : 1;
}
static double gm_arch_noise(const evo_world* w, const evo_genome* g){ return w->eff.evo_genetic_mutation ? g->arch_noise : w->eff.evo_arch_noise; }
static double gm_hebb_mut(const evo_world* w, const evo_genome* g){ return w->eff.evo_genetic_mutation ? g->hebb_mut : w->eff.evo_hebb_mut; }
static double gm_hebb_clip(const evo_world* w, const evo_genome* g){ return w->eff.evo_genetic_mutation ? g->hebb_clip : w->eff.evo_hebb_clip; }

static void genome_values(const evo_genome* g, double* v){
    v[0] = g->size; v[1] = g->muscle; v[2] = g->sight; v[3] = g->threshold; v[4] = g->invest; v[5] = g->fertility;
    v[6] = g->mutation; v[7] = g->sexual ? 1.0 : 0.0; v[8] = g->wiring; v[9] = g->hebb_rate;
    v[21] = g->mut_weights; v[22] = g->mut_sigma; v[23] = g->mut_struct; v[24] = g->arch_prob; v[25] = g->arch_step;
    v[26] = g->arch_noise; v[27] = g->hebb_mut; v[28] = g->hebb_clip; v[29] = g->inputs;
    v[30] = g->grass_precision ? 1.0 : 0.0;
    for(int k = 0; k < 4; k++) v[10 + k] = g->hebb[k];
    for(int k = 0; k < 3; k++){ v[14 + k] = g->look[k]; v[17 + k] = g->pref[k]; }
    v[20] = g->tolerance;
}

// Aussehens-Abstand (0 .. sqrt(3)) zwischen einer Vorliebe und einem Aussehen
static double look_distance(const double* pref, const double* look){
    double d2 = 0.0;
    for(int k = 0; k < 3; k++){ double d = pref[k] - look[k]; d2 += d * d; }
    return sqrt(d2);
}
// Beide muessen zustimmen: jeder vergleicht sein bevorzugtes Aussehen mit dem des anderen.
static bool mates_accept(const evo_genome* a, const evo_genome* b){
    return look_distance(a->pref, b->look) <= a->tolerance && look_distance(b->pref, a->look) <= b->tolerance;
}

void evo_genome_values(const evo_genome* g, double* v){ genome_values(g, v); }

int evo_output_count(const sim_config* c){ return 2 + (c->evo_mate_output ? 1 : 0) + (c->evo_invest_output ? 1 : 0); }
int evo_pump_index(const sim_config* c, int species){ return c->evo_hunter_pumping && species == EVO_HUNTER ? evo_output_count(c) : -1; }
static int species_output_count(const sim_config* c, int species){ return evo_output_count(c) + (evo_pump_index(c, species) >= 0); }
static double pump_mass(double output){
    return EVO_SIZE_MIN + (EVO_SIZE_MAX - EVO_SIZE_MIN) * (clampd(output, -1.0, 1.0) + 1.0) * 0.5;
}

// Sensoren, Encoder-Neuronen aller Schichten, GRU-Zustaende und Ausgaenge; Gates sind keine eigenen Neuronen.
static int prey_neuron_limit(const sim_config* c, double size){
    double t = clampd((size - EVO_SIZE_MIN) / (EVO_SIZE_MAX - EVO_SIZE_MIN), 0.0, 1.0);
    return (int)floor(c->evo_prey_neurons_min + t * (c->evo_prey_neurons_max - c->evo_prey_neurons_min) + 1e-9);
}

static void limit_prey_shape(const sim_config* c, int species, double size, nn_layout* shape){
    if(species != EVO_PREY || !c->evo_prey_size_neurons) return;
    int budget = prey_neuron_limit(c, size), room = budget - shape->output;
    if(shape->input > room - 2) shape->input = room - 2;
    room -= shape->input;
    if(shape->memory > room - 1) shape->memory = room - 1;
    if(shape->hidden > room - shape->memory) shape->hidden = room - shape->memory;
    int layers = (room - shape->memory) / shape->hidden;
    if(shape->layers > layers) shape->layers = layers;
}

static void limit_prey_inputs(const sim_config* c, int species, evo_genome* g){
    if(species == EVO_PREY && c->evo_prey_size_neurons){
        int max_inputs = prey_neuron_limit(c, g->size) - evo_output_count(c) - 2;
        if(g->inputs > max_inputs) g->inputs = max_inputs;
    }
}
int evo_mate_index(const sim_config* c){ return c->evo_mate_output ? 2 : -1; }
int evo_invest_index(const sim_config* c){ return c->evo_invest_output ? 2 + (c->evo_mate_output ? 1 : 0) : -1; }

// Investition bei einer Geburt: vom Netz (evo_invest_output) oder vom Gen
static double invest_of(const evo_world* w, const evo_agent* a){
    return w->eff.evo_invest_output ? a->invest_net : a->g.invest;
}
bool evo_mates_accept(const evo_genome* a, const evo_genome* b){ return mates_accept(a, b); }

// Verbindungen = Gewichte ungleich 0. Biases zaehlen nicht als Verbindung (jedes Neuron hat einen).
static int count_synapses(const neural_net* n){
    int c = 0;
    for(int k = 0; k < n->L.param_count; k++) if(nn_is_weight(&n->L, k) && n->p[k] != 0.0) c++;
    return c;
}
static int count_weights(const nn_layout* L){
    return L->param_count - L->layers * L->hidden - 3 * L->memory - L->output;
}

static void ensure_output_connections(evo_world* w, neural_net* net){
    const nn_layout* L = &net->L;
    for(int o = 0; o < L->output; o++){
        bool connected = false;
        for(int m = 0; m < L->memory; m++){
            if(NN_W_OUT(L, net, o, m) != 0.0){ connected = true; break; }
        }
        if(!connected){
            int m = (int)(urand(&w->rng) * L->memory);
            if(m >= L->memory) m = L->memory - 1;
            double v = (2.0 * urand(&w->rng) - 1.0) * w->eff.evo_init_scale;
            NN_W_OUT(L, net, o, m) = v != 0.0 ? v : 1e-9;
        }
    }
}

static void resize_brain_inputs(neural_net* net, int inputs, double noise, uint64_t* rng){
    if(inputs == net->L.input) return;
    nn_layout next_layout = net->L;
    next_layout.input = inputs;
    nn_update_layout(&next_layout);
    neural_net resized = {0};
    nn_alloc(&resized, &next_layout);
    int common = inputs < net->L.input ? inputs : net->L.input;
    for(int h = 0; h < net->L.hidden; h++){
        for(int i = 0; i < common; i++) NN_W_IN(&next_layout, &resized, h, i) = NN_W_IN(&net->L, net, h, i);
        for(int i = common; i < inputs; i++){
            double v = noise * grand(rng);
            NN_W_IN(&next_layout, &resized, h, i) = v != 0.0 ? v : 1e-9;
        }
    }
    size_t tail = (size_t)(net->L.param_count - net->L.off_w_h);
    memcpy(resized.p + next_layout.off_w_h, net->p + net->L.off_w_h, tail * sizeof(double));
    nn_free(net);
    *net = resized;
}

static void clamp_meta_genes(evo_genome* g);

static void clamp_genome(evo_genome* g){
    g->size = clampd(g->size, EVO_SIZE_MIN, EVO_SIZE_MAX);
    g->muscle = clampd(g->muscle, 0.0, 1.0);
    g->sight = clampd(g->sight, 0.1, 4.0);
    g->threshold = clampd(g->threshold, 0.05, 1.0);
    g->invest = clampd(g->invest, EVO_INVEST_MIN, EVO_INVEST_MAX);
    g->fertility = clampd(g->fertility, 10.0, 1e7);
    g->mutation = clampd(g->mutation, 1e-4, 0.5);
    g->wiring = clampd(g->wiring, 0.0, 1.0);
    g->hebb_rate = clampd(g->hebb_rate, 0.0, 1.0);
    for(int k = 0; k < 4; k++) g->hebb[k] = clampd(g->hebb[k], -2.0, 2.0);
    for(int k = 0; k < 3; k++){ g->look[k] = clampd(g->look[k], 0.0, 1.0); g->pref[k] = clampd(g->pref[k], 0.0, 1.0); }
    g->tolerance = clampd(g->tolerance, 0.0, 2.0);
    g->inputs = (int)clampd((double)g->inputs, EVO_CORE_INPUT, EVO_INPUT);
    clamp_meta_genes(g);
}

// Mutations-Gene: Untergrenzen > 0, damit ein Faktor-Schritt sie veraendern kann; Obergrenzen gegen Ausreisser
static void clamp_meta_genes(evo_genome* g){
    g->mut_weights = clampd(g->mut_weights, 0.1, 1e4);
    g->mut_sigma = clampd(g->mut_sigma, 1e-3, 3.0);
    g->mut_struct = clampd(g->mut_struct, 0.1, 1e4);
    g->arch_prob = clampd(g->arch_prob, 1e-4, 1.0);
    g->arch_step = clampd(g->arch_step, 1.0, 16.0);
    g->arch_noise = clampd(g->arch_noise, 1e-3, 10.0);
    g->hebb_mut = clampd(g->hebb_mut, 1e-5, 0.5);
    g->hebb_clip = clampd(g->hebb_clip, 0.01, 100.0);
}

static evo_genome default_genome(const evo_world* w, int species, uint64_t* rng){
    const sim_config* c = &w->eff;
    evo_genome g;
    g.size = 1.0;
    g.muscle = 0.5;
    g.sight = 1.0;
    g.threshold = c->evo_threshold_start;
    g.invest = c->evo_invest_start;
    g.fertility = species == EVO_HUNTER ? c->evo_fertility_hunter : c->evo_fertility_prey;
    g.mutation = c->evo_mutation_start;
    g.sexual = urand(rng) < c->evo_sexual_start;
    g.wiring = c->evo_wiring_start;
    g.hebb_rate = c->evo_hebb_start;
    g.hebb[0] = 1.0;   // Start: reine Hebb-Regel "was zusammen feuert, verstaerkt sich"
    g.hebb[1] = g.hebb[2] = g.hebb[3] = 0.0;
    // Aussehen um die Mitte gestreut; die Vorliebe ist zu Beginn das eigene Aussehen
    for(int k = 0; k < 3; k++){
        g.look[k] = clampd(0.5 + c->evo_look_spread * (2.0 * urand(rng) - 1.0), 0.0, 1.0);
        g.pref[k] = g.look[k];
    }
    g.tolerance = c->evo_tolerance_start;
    g.mut_weights = c->evo_weight_mutations;
    g.mut_sigma = c->evo_weight_sigma;
    g.mut_struct = c->evo_struct_mutations;
    g.arch_prob = c->evo_arch_mutation;
    g.arch_step = c->evo_arch_step;
    g.arch_noise = c->evo_arch_noise;
    g.hebb_mut = c->evo_hebb_mut;
    g.hebb_clip = c->evo_hebb_clip;
    g.inputs = EVO_CORE_INPUT;
    g.grass_precision = false;
    for(int k = 0; k < EVO_RATE_COUNT; k++) g.rate[k] = 1.0;
    clamp_meta_genes(&g);
    return g;
}

#define EVO_RATE_MIN 0.01
#define EVO_RATE_MAX 20.0

static void clamp_rates(evo_genome* g){
    for(int k = 0; k < EVO_RATE_COUNT; k++) g->rate[k] = clampd(g->rate[k], EVO_RATE_MIN, EVO_RATE_MAX);
}

// Jede Rate macht einen eigenen normalverteilten Schritt (additiv, Standardabweichung rate_mut). Die Raten haben
// keine eigene Rate: kein rekursives Wachstum.
static void mutate_rates(evo_genome* g, double rate_mut, uint64_t* rng){
    for(int k = 0; k < EVO_RATE_COUNT; k++) g->rate[k] += rate_mut * grand(rng);
    clamp_rates(g);
}

// Mutationsstaerke je Gen: sigma, mit Gen-Raten sigma x Rate des Gens.
static void strengths(const evo_genome* g, double sigma, double rate_mut, double* s){
    for(int k = 0; k < EVO_RATE_COUNT; k++) s[k] = rate_mut >= 0.0 ? sigma * g->rate[k] : sigma;
}

// Mutation: Groessen mit Faktor (log-normal), Anteile additiv, Schalter kippt mit Wahrscheinlichkeit = Mutationsstaerke.
// meta: auch die Mutations- und Lern-Gene (nur mit evo_genetic_mutation; sonst keine Zufallszahlen dafuer, damit
// Laeufe ohne den Schalter genau wie vorher ablaufen)
// rate_mut >= 0: eigene Mutationsrate je Gen (s[k] = sigma x Rate), danach mutieren die Raten; < 0: wie bisher.
static void mutate_genome_r(evo_genome* g, double sigma, uint64_t* rng, bool meta, double rate_mut){
    double s[EVO_RATE_COUNT];
    strengths(g, sigma, rate_mut, s);
    g->size *= exp(s[0] * grand(rng));
    g->sight *= exp(s[2] * grand(rng));
    g->fertility *= exp(s[5] * grand(rng));
    g->mutation *= exp(s[6] * grand(rng));
    g->muscle += s[1] * grand(rng);
    g->threshold += s[3] * grand(rng);
    g->invest += s[4] * grand(rng);
    if(urand(rng) < s[29]) g->inputs += urand(rng) < 0.5 ? -1 : 1;
    if(urand(rng) < s[7]) g->sexual = !g->sexual;
    if(urand(rng) < s[30]) g->grass_precision = !g->grass_precision;
    g->wiring += s[8] * grand(rng);
    for(int k = 0; k < 4; k++) g->hebb[k] += s[10 + k] * grand(rng);
    for(int k = 0; k < 3; k++){ g->look[k] += s[14 + k] * grand(rng); g->pref[k] += s[17 + k] * grand(rng); }
    g->tolerance += s[20] * grand(rng);
    if(meta){
        g->mut_weights *= exp(s[21] * grand(rng));
        g->mut_sigma *= exp(s[22] * grand(rng));
        g->mut_struct *= exp(s[23] * grand(rng));
        g->arch_prob *= exp(s[24] * grand(rng));
        g->arch_step *= exp(s[25] * grand(rng));
        g->arch_noise *= exp(s[26] * grand(rng));
        g->hebb_mut *= exp(s[27] * grand(rng));
        g->hebb_clip *= exp(s[28] * grand(rng));
    }
    if(rate_mut >= 0.0) mutate_rates(g, rate_mut, rng);
    clamp_genome(g);
}
static void mutate_genome(evo_genome* g, double sigma, uint64_t* rng, bool meta){ mutate_genome_r(g, sigma, rng, meta, -1.0); }

// Hebb-Staerke: Mutationsstaerke sigma (mit Gen-Raten sigma x Rate des Gens, Index 9)
static void mutate_hebb_rate(evo_genome* g, double sigma, double step, uint64_t* rng){
    g->hebb_rate += step * (sigma / 0.05) * grand(rng);
    clamp_genome(g);
}

// Ganzzahlige Netzwerk-Gene: Auf-/Abrunden, Mindestwert und begrenztes Wachstum pro Zuwanderung.
static int immigrant_count(int center, double sigma, int minimum, int maximum, uint64_t* rng){
    int step = center / 4 + (center % 4 != 0);
    if(step < 4) step = 4;
    int lo = center - minimum > step ? center - step : minimum;
    int hi = maximum - center > step ? center + step : maximum;
    double v = (double)center + 2.0 * sqrt(sigma) * sqrt((double)center) * grand(rng);
    if(v <= lo) return lo;
    if(v >= hi) return hi;
    return (int)floor(v + 0.5);
}

// Zuwanderer: jedes stetige Gen unabhaengig normalverteilt um den Ausgangswert.
// rate_mut >= 0: eigene Mutationsrate je Gen (Streuung sigma x Rate des Gens), danach mutieren die Raten.
static void mutate_immigrant_r(evo_genome* g, double sigma, double hebb_step, uint64_t* rng, bool meta, double rate_mut){
    double s[EVO_RATE_COUNT];
    strengths(g, sigma, rate_mut, s);
    g->size += s[0] * fmax(fabs(g->size), 0.2) * grand(rng);
    g->sight += s[2] * fmax(fabs(g->sight), 0.1) * grand(rng);
    g->fertility += s[5] * fmax(fabs(g->fertility), 10.0) * grand(rng);
    g->mutation += s[6] * fmax(fabs(g->mutation), 1e-4) * grand(rng);
    g->muscle += s[1] * grand(rng);
    g->threshold += s[3] * grand(rng);
    g->invest += s[4] * grand(rng);
    g->wiring += s[8] * grand(rng);
    g->hebb_rate += s[9] * (fmax(hebb_step, 1e-5) / 0.05) * grand(rng);
    for(int k = 0; k < 4; k++) g->hebb[k] += s[10 + k] * grand(rng);
    for(int k = 0; k < 3; k++){ g->look[k] += s[14 + k] * grand(rng); g->pref[k] += s[17 + k] * grand(rng); }
    g->tolerance += s[20] * grand(rng);
    if(meta){
        g->mut_weights += s[21] * fmax(fabs(g->mut_weights), 0.1) * grand(rng);
        g->mut_sigma += s[22] * fmax(fabs(g->mut_sigma), 1e-3) * grand(rng);
        g->mut_struct += s[23] * fmax(fabs(g->mut_struct), 0.1) * grand(rng);
        g->arch_prob += s[24] * fmax(fabs(g->arch_prob), 1e-4) * grand(rng);
        g->arch_step += s[25] * fmax(fabs(g->arch_step), 1.0) * grand(rng);
        g->arch_noise += s[26] * fmax(fabs(g->arch_noise), 1e-3) * grand(rng);
        g->hebb_mut += s[27] * fmax(fabs(g->hebb_mut), 1e-5) * grand(rng);
        g->hebb_clip += s[28] * fmax(fabs(g->hebb_clip), 0.01) * grand(rng);
    }
    g->inputs = immigrant_count(g->inputs, s[29], EVO_CORE_INPUT, EVO_INPUT, rng);
    double sex_flip = s[7] > 0.0 ? clampd(s[7], 0.01, 0.5) : 0.0;
    if(urand(rng) < sex_flip) g->sexual = !g->sexual;
    if(urand(rng) < s[30]) g->grass_precision = !g->grass_precision;
    if(rate_mut >= 0.0) mutate_rates(g, rate_mut, rng);
    clamp_genome(g);
}
static void mutate_immigrant(evo_genome* g, double sigma, double hebb_step, uint64_t* rng, bool meta){
    mutate_immigrant_r(g, sigma, hebb_step, rng, meta, -1.0);
}

static long long immigrant_param_count(int input, int hidden, int layers, int memory, int output){
    long long h = hidden, l = layers, m = memory;
    return h * input + (l - 1) * h * h + l * h + 3 * m * h + 3 * m * m
         + 3 * m + (long long)output * m + output;
}

// Hoechstens eine Verdopplung grosser Netze je Zuwanderung; kleine Netze duerfen auf 4096 Parameter wachsen.
// dim_sigma (optional, 3 Werte): eigene Streuung fuer Encoder-Breite, Schichten, GRU (Gen-Raten)
static void immigrant_shape_r(nn_layout* shape, int* inputs, double sigma, const double* dim_sigma, uint64_t* rng){
    int want[4] = {
        *inputs,
        immigrant_count(shape->hidden, dim_sigma ? dim_sigma[0] : sigma, 1, INT_MAX, rng),
        immigrant_count(shape->layers, dim_sigma ? dim_sigma[1] : sigma, 1, INT_MAX, rng),
        immigrant_count(shape->memory, dim_sigma ? dim_sigma[2] : sigma, 1, INT_MAX, rng)
    };
    int values[4] = {shape->input, shape->hidden, shape->layers, shape->memory};
    long long base = immigrant_param_count(values[0], values[1], values[2], values[3], shape->output);
    long long limit = base > INT_MAX / 2 ? INT_MAX : 2 * base;
    if(limit < 4096) limit = 4096;
    for(int k = 0; k < 4; k++){
        int original = values[k];
        values[k] = want[k];
        if(immigrant_param_count(values[0], values[1], values[2], values[3], shape->output) > limit){
            int lo = original, hi = want[k];
            while(lo < hi){
                int mid = lo + (int)(((long long)hi - lo + 1) / 2);
                values[k] = mid;
                if(immigrant_param_count(values[0], values[1], values[2], values[3], shape->output) <= limit) lo = mid;
                else hi = mid - 1;
            }
            values[k] = lo;
        }
    }
    *inputs = shape->input = values[0];
    shape->hidden = values[1]; shape->layers = values[2]; shape->memory = values[3];
}
static void immigrant_shape(nn_layout* shape, int* inputs, double sigma, uint64_t* rng){
    immigrant_shape_r(shape, inputs, sigma, NULL, rng);
}

static int poisson(double lambda, uint64_t* rng){
    if(lambda <= 0.0) return 0;
    if(lambda > 50.0){
        int v = (int)floor(lambda + sqrt(lambda) * grand(rng) + 0.5);
        return v < 0 ? 0 : v;
    }
    double l = exp(-lambda), p = 1.0;
    int k = 0;
    do { k++; p *= urand(rng); } while(p > l);
    return k - 1;
}

// Mutation des geerbten Netzes:
//  - Gewichts-Mutationen (Anzahl ~ Poisson(Mutations-Gen x evo_weight_mutations)): nur vorhandene Verbindungen und
//    Biases bekommen einen Schritt N(0, evo_weight_sigma); fehlende Verbindungen bleiben fehlend.
//  - Verbindungs-Mutationen (~ Poisson(Mutations-Gen x evo_struct_mutations)): mit Wahrscheinlichkeit = Verdrahtungs-
//    Gen eine fehlende Verbindung anlegen (Zufallsgewicht), sonst eine vorhandene entfernen (Gewicht 0).
//  - Formmutation: mit evo_arch_mutation +-1 Neuron/Schicht.
#define EVO_PICK_TRIES 32
// Gewichts- und Verbindungs-Mutationen. Nur der eigene Zufallsstrom rng: laeuft parallel je Geburt.
static void mutate_weights_evo(const evo_world* w, neural_net* net, const evo_genome* g, double mutation, uint64_t* rng){
    double wiring = g->wiring, sigma_w = gm_sigma(w, g);
    const nn_layout* L = &net->L;
    int P = L->param_count;
    int n_w = poisson(mutation * gm_weights(w, g), rng);
    for(int m = 0; m < n_w; m++){
        for(int t = 0; t < EVO_PICK_TRIES; t++){
            int k = (int)(urand(rng) * P);
            if(k >= P) k = P - 1;
            if(nn_is_weight(L, k) && net->p[k] == 0.0) continue;
            double v = net->p[k] + sigma_w * grand(rng);
            net->p[k] = (v == 0.0 && nn_is_weight(L, k)) ? 1e-9 : v;
            break;
        }
    }
    int n_s = poisson(mutation * gm_struct(w, g), rng);
    for(int m = 0; m < n_s; m++){
        bool add = urand(rng) < wiring;
        for(int t = 0; t < EVO_PICK_TRIES; t++){
            int k = (int)(urand(rng) * P);
            if(k >= P) k = P - 1;
            if(!nn_is_weight(L, k) || (net->p[k] != 0.0) == add) continue;
            if(add){
                double v = sigma_w * grand(rng);
                net->p[k] = v != 0.0 ? v : 1e-9;
            } else {
                net->p[k] = 0.0;
            }
            break;
        }
    }
}

static void noise_arch_growth(evo_world* w, neural_net* net, const evo_genome* g, int H0, int M0){
    double s = gm_arch_noise(w, g) * gm_sigma(w, g);
    const nn_layout* L = &net->L;
    if(s > 0.0 && L->hidden > H0){
        for(int h = H0; h < L->hidden; h++){
            for(int i = 0; i < L->input; i++) if(NN_W_IN(L, net, h, i) != 0.0) NN_W_IN(L, net, h, i) += s * grand(&w->rng);
        }
    }
    if(s > 0.0 && L->memory > M0){
        for(int gate = 0; gate < 3; gate++){
            for(int m = M0; m < L->memory; m++){
                for(int k = 0; k < L->hidden; k++) if(NN_GRU_W(L, net, gate, m, k) != 0.0) NN_GRU_W(L, net, gate, m, k) += s * grand(&w->rng);
                for(int k = 0; k < L->memory; k++) if(NN_GRU_U(L, net, gate, m, k) != 0.0) NN_GRU_U(L, net, gate, m, k) += s * grand(&w->rng);
            }
        }
    }
}

// Formmutation (+-Neuronen oder Schicht). nn_reshape zieht Zufall aus rand(), daher nur seriell.
static void mutate_arch_evo(evo_world* w, neural_net* net, const evo_genome* g, int species){
    if(species == EVO_PREY && w->eff.evo_prey_size_neurons){
        nn_layout fit = net->L;
        limit_prey_shape(&w->eff, species, g->size, &fit);
        if(fit.hidden != net->L.hidden || fit.layers != net->L.layers || fit.memory != net->L.memory)
            nn_reshape(net, NULL, fit.hidden, fit.layers, fit.memory);
    }
    if(w->eff.evo_gene_rates){
        // Eigene Rate je Dimension: Breite, Schichten, GRU wuerfeln unabhaengig (Wahrscheinlichkeit = Formmutation/3 x Rate)
        double base = gm_arch_prob(w, g) / 3.0;
        int H = net->L.hidden, LY = net->L.layers, M = net->L.memory, step = gm_arch_step(w, g);
        int H0 = H, M0 = M, LY0 = LY;
        if(urand(&w->rng) < clampd(base * g->rate[EVO_RATE_HIDDEN], 0.0, 1.0)){
            H += urand(&w->rng) < 0.5 ? step : -step;
            if(H < 1) H = 1;
        }
        if(urand(&w->rng) < clampd(base * g->rate[EVO_RATE_LAYERS], 0.0, 1.0)){
            LY += urand(&w->rng) < 0.5 ? 1 : -1;
            if(LY < 1) LY = 1;
        }
        if(urand(&w->rng) < clampd(base * g->rate[EVO_RATE_MEMORY], 0.0, 1.0)){
            M += urand(&w->rng) < 0.5 ? step : -step;
            if(M < 1) M = 1;
        }
        nn_layout fit = net->L;
        fit.hidden = H; fit.layers = LY; fit.memory = M;
        limit_prey_shape(&w->eff, species, g->size, &fit);
        H = fit.hidden; LY = fit.layers; M = fit.memory;
        if(H != H0 || M != M0 || LY != LY0) nn_reshape(net, NULL, H, LY, M);
        noise_arch_growth(w, net, g, H0, M0);
        return;
    }
    if(urand(&w->rng) < gm_arch_prob(w, g)){
        int H = net->L.hidden, LY = net->L.layers, M = net->L.memory;
        int kind = (int)(urand(&w->rng) * 3.0);
        int step = gm_arch_step(w, g);
        // 50/50: eine neue Schicht startet als Identitaet und kostet fast nichts; ein Wachstums-Uebergewicht wuerde die
        // Schichtzahl ohne Selektion nach oben treiben. Ob groesser lohnt, entscheiden die Energiekosten.
        int dir = urand(&w->rng) < 0.5 ? 1 : -1;
        if(kind == 0) H = H + dir * step < 2 ? 2 : H + dir * step;
        else if(kind == 1) M = M + dir * step < 1 ? 1 : M + dir * step;
        else LY = LY + dir < 1 ? 1 : LY + dir;
        nn_layout fit = net->L;
        fit.hidden = H; fit.layers = LY; fit.memory = M;
        limit_prey_shape(&w->eff, species, g->size, &fit);
        H = fit.hidden; LY = fit.layers; M = fit.memory;
        int H0 = net->L.hidden, M0 = net->L.memory;
        if(H != net->L.hidden || M != net->L.memory || LY != net->L.layers) nn_reshape(net, NULL, H, LY, M);
        noise_arch_growth(w, net, g, H0, M0);
    }
}

static void reshape_immigrant(evo_world* w, neural_net* net, const evo_genome* g, const nn_layout* shape){
    int H0 = net->L.hidden, M0 = net->L.memory;
    if(shape->hidden != H0 || shape->layers != net->L.layers || shape->memory != M0){
        nn_reshape(net, NULL, shape->hidden, shape->layers, shape->memory);
        noise_arch_growth(w, net, g, H0, M0);
    }
}

static void mutate_brain_evo(evo_world* w, neural_net* net, const evo_genome* g, double mutation, const nn_layout* shape){
    resize_brain_inputs(net, g->inputs, gm_sigma(w, g), &w->rng);
    mutate_weights_evo(w, net, g, mutation, &w->rng);
    reshape_immigrant(w, net, g, shape);
}

// Zufallsnetz mit nur evo_connect_start der moeglichen Verbindungen.
static void prune_brain(evo_world* w, neural_net* net){
    for(int k = 0; k < net->L.param_count; k++){
        if(nn_is_weight(&net->L, k) && urand(&w->rng) >= w->eff.evo_connect_start) net->p[k] = 0.0;
    }
}

static void ensure_h(evo_agent* a){
    int m = a->brain.L.memory;
    if(a->h_cap < m){
        free(a->h);
        free(a->h_next);
        a->h = calloc((size_t)m, sizeof(float));
        a->h_next = calloc((size_t)m, sizeof(float));
        a->h_cap = m;
    } else {
        memset(a->h, 0, sizeof(float) * (size_t)m);
    }
}

// Freie Plaetze: Min-Heap, damit spawn wie frueher den kleinsten freien Index bekommt, aber in O(log n) statt
// mit einer Suche durch alle Agenten (das machte Geburten bei vielen Agenten quadratisch teuer).
static void free_rebuild(evo_world* w);
static void free_push(evo_world* w, int i){
    if(w->free_n == w->free_cap){ free_rebuild(w); if(w->agents[i].alive || i >= w->count) return; }
    int k = w->free_n++;
    while(k > 0){
        int parent = (k - 1) / 2;
        if(w->free_heap[parent] <= i) break;
        w->free_heap[k] = w->free_heap[parent];
        k = parent;
    }
    w->free_heap[k] = i;
}
static int free_pop(evo_world* w){
    int top = w->free_heap[0], last = w->free_heap[--w->free_n], k = 0;
    for(;;){
        int c = 2 * k + 1;
        if(c >= w->free_n) break;
        if(c + 1 < w->free_n && w->free_heap[c + 1] < w->free_heap[c]) c++;
        if(last <= w->free_heap[c]) break;
        w->free_heap[k] = w->free_heap[c];
        k = c;
    }
    if(w->free_n > 0) w->free_heap[k] = last;
    return top;
}
// Heap voll (zu viele veraltete Eintraege): neu aus allen toten Plaetzen unter count aufbauen.
static void free_rebuild(evo_world* w){
    w->free_n = 0;
    for(int i = 0; i < w->count && w->free_n < w->free_cap; i++) if(!w->agents[i].alive) w->free_heap[w->free_n++] = i;   // aufsteigend = gueltiger Min-Heap
}
static int free_slot(evo_world* w){
    while(w->free_n > 0){
        int i = free_pop(w);
        if(i < w->count && !w->agents[i].alive) return i;
    }
    if(w->count < w->slots) return w->count++;
    return -1;
}
// Nach Toden am oberen Ende: count zuruecknehmen, damit die Schleifen ueber count keine leeren Plaetze ablaufen
// (nach einem Bevoelkerungs-Hoch lagen sonst fuer immer Hunderttausende Tote im Bereich).
static void trim_count(evo_world* w){
    while(w->count > 0 && !w->agents[w->count - 1].alive) w->count--;
}

static int alive_count(const evo_world* w, int species){ return w->alive_n[species]; }

// Legt einen Agenten an. brain == NULL: Zufallsnetz in Startform.
// Handelndes Netz aus dem geerbten anlegen, Verbindungen zaehlen, GRU-Zustand leeren (je Agent unabhaengig).
static void spawn_finish(evo_agent* a){
    nn_f_from(&a->brain, &a->born);
    a->synapses = count_synapses(&a->born);
    ensure_h(a);
}

// take: brain wird uebernommen (mit dem alten Netz des Platzes getauscht; der Aufrufer gibt es frei) statt kopiert.
// take macht ausserdem spawn_finish nicht: das holt reproduce fuer alle Kinder parallel nach.
static evo_agent* spawn_net(evo_world* w, int species, const evo_genome* g, neural_net* brain, bool take, double x, double y, double energy, int generation){
    if(w->quarter_index >= 0 && w->alive_n[0] + w->alive_n[1] >= w->max_agents) return NULL;
    int i = free_slot(w);
    if(i < 0) return NULL;
    evo_agent* a = &w->agents[i];
    a->alive = true;
    a->species = species;
    w->alive_n[species]++;
    a->g = *g;
    a->pump_size = species == EVO_HUNTER && w->eff.evo_hunter_pumping ? g->size : 0.0;
    a->pump_next = a->pump_size;
    a->log_size = log(g->size);
    double r = w->eff.body_radius * sqrt(g->size);
    if(w->eff.evo_wrap){
        double L = w->eff.border_length;
        a->pos[0] = x - L * floor(x / L);
        a->pos[1] = y - L * floor(y / L);
    } else {
        a->pos[0] = clampd(x, r, w->eff.border_length - r);
        a->pos[1] = clampd(y, r, w->eff.border_length - r);
    }
    a->vel[0] = a->vel[1] = 0.0;
    a->wall_rebound[0] = a->wall_rebound[1] = 0;
    a->age = 0;
    a->since_birth_given = 0;
    a->children = 0;
    a->mate = 0.0;   // wird im ersten Step vom Netz gesetzt
    a->mate_previous = 0.0;
    a->mate_pending = false;
    a->invest_net = g->invest;
    a->generation = generation;
    a->lin = a->lin2 = -1;
    a->lin_track = a->lin_mark = false;
    a->id = w->quarter_index >= 0 ? 4 * w->next_id++ + w->quarter_index : w->next_id++;
    a->rng = xs_next(&w->rng) | 1ull;
    if(brain != NULL && take){
        neural_net t = a->born; a->born = *brain; *brain = t;
    } else if(brain != NULL){
        copy_brain(&a->born, brain);
    } else {
        nn_layout L = nn_make_layout(EVO_INPUT, w->eff.nn_hidden, w->eff.nn_layers, w->eff.nn_memory);
        L.input = g->inputs;
        nn_update_layout(&L);
        if(species_output_count(&w->eff, species) != L.output){
            L.output = species_output_count(&w->eff, species);
            nn_update_layout(&L);
        }
        limit_prey_shape(&w->eff, species, g->size, &L);
        nn_update_layout(&L);
        nn_alloc(&a->born, &L);
        randomize_brain(&a->born, w->eff.evo_init_scale);
        if(L.output > 2){
            // randomize_brain setzt Ausgang 2 als Critic-Wert auf 0; hier ist er Paarungsbereitschaft oder
            // Investition und startet zufaellig wie die beiden Bewegungs-Ausgaenge
            double limit = w->eff.evo_init_scale * sqrt(6.0 / (double)(L.memory + L.output));
            for(int m = 0; m < L.memory; m++) NN_W_OUT(&L, &a->born, 2, m) = (2.0 * urand(&w->rng) - 1.0) * limit;
        }
        prune_brain(w, &a->born);
    }
    resize_brain_inputs(&a->born, g->inputs, gm_sigma(w, g), &w->rng);
    ensure_output_connections(w, &a->born);
    if(!take) spawn_finish(a);
    double cap = evo_capacity(w, a);
    a->energy = a->pump_size > 0.0 || energy < cap ? energy : cap;
    a->wish[0] = a->wish[1] = 0.0;
    a->graze_cell = -1;
    a->graze_steps = 0;
    a->age_debt = 0.0;
    return a;
}
static evo_agent* spawn(evo_world* w, int species, const evo_genome* g, const neural_net* brain, double x, double y, double energy, int generation){
    return spawn_net(w, species, g, (neural_net*)brain, false, x, y, energy, generation);
}

static void kill(evo_world* w, evo_agent* a, int cause){
    a->alive = false;
    w->alive_n[a->species]--;
    free_push(w, (int)(a - w->agents));
    evo_species_stats* s = &w->st[a->species];
    if(cause == 0) s->deaths_eaten++;
    else if(cause == 1) s->deaths_starved++;
    else s->deaths_age++;
}

// ===== Leichter Modus =====

static double cost_factor(const evo_world* w){ return lerp(w->eff.evo_easy_cost_factor, 1.0, w->easy); }
static double grass_factor(const evo_world* w){ return lerp(w->eff.evo_easy_grass_factor, 1.0, w->easy); }

double evo_survival(const evo_world* w, int species){
    const evo_species_stats* s = &w->st[species];
    return s->ema_deaths > 1e-9 ? s->ema_exposure / s->ema_deaths : s->ema_exposure;
}
double evo_baseline_survival(const evo_world* w, int species){
    const evo_species_stats* s = &w->st[species];
    return s->base_deaths > 0.0 ? s->base_exposure / s->base_deaths : s->base_exposure;
}

const char* evo_phase_name(evo_phase p){
    switch(p){
        case EVO_PHASE_BASELINE: return "Basislinie (leicht)";
        case EVO_PHASE_EASY:     return "leicht";
        case EVO_PHASE_RAMP:     return "Uebergang";
        default:                 return "normal";
    }
}

static void set_phase(evo_world* w, evo_phase p){
    w->phase = p;
    w->phase_since = w->step;
    printf("  Evolution Step %lld: Phase %s", w->step, evo_phase_name(p));
    if(p == EVO_PHASE_EASY){
        printf(" (Basislinie Ueberlebensdauer: Hunter %.0f, Preys %.0f Steps)", evo_baseline_survival(w, EVO_HUNTER), evo_baseline_survival(w, EVO_PREY));
    } else if(p == EVO_PHASE_RAMP){
        printf(" (Ueberlebensdauer jetzt: Hunter %.0f, Preys %.0f Steps)", evo_survival(w, EVO_HUNTER), evo_survival(w, EVO_PREY));
    }
    printf("\n");
}

// Basislinie: Zufallsnetze in der leichten Welt. Sie gilt nach evo_baseline_steps, sobald jede Art mindestens
// EVO_BASE_MIN_DEATHS Todesfaelle hat (sonst ist die Rate nicht messbar), spaetestens nach dem 10-fachen.
#define EVO_BASE_MIN_DEATHS 10
static void update_phase(evo_world* w){
    const sim_config* c = &w->eff;
    long long in_phase = w->step - w->phase_since;
    if(w->phase == EVO_PHASE_BASELINE){
        bool enough = w->st[0].base_deaths >= EVO_BASE_MIN_DEATHS && w->st[1].base_deaths >= EVO_BASE_MIN_DEATHS;
        if(w->step >= c->evo_baseline_steps && (enough || w->step >= 10LL * c->evo_baseline_steps)) set_phase(w, EVO_PHASE_EASY);
    } else if(w->phase == EVO_PHASE_EASY){
        bool better = true;
        for(int s = 0; s < 2; s++) better = better && evo_survival(w, s) >= c->evo_easy_target * evo_baseline_survival(w, s);
        // das gleitende Mittel braucht ein Fenster, bis es nicht mehr von der Basislinie gepraegt ist
        if((better && in_phase >= c->evo_survival_window) || w->step >= c->evo_easy_max_steps) set_phase(w, EVO_PHASE_RAMP);
    } else if(w->phase == EVO_PHASE_RAMP){
        w->easy = c->evo_easy_ramp_steps > 0 ? clampd((double)in_phase / (double)c->evo_easy_ramp_steps, 0.0, 1.0) : 1.0;
        if(w->easy >= 1.0) set_phase(w, EVO_PHASE_NORMAL);
    }
    if(w->phase == EVO_PHASE_BASELINE || w->phase == EVO_PHASE_EASY) w->easy = 0.0;
    if(w->phase == EVO_PHASE_NORMAL) w->easy = 1.0;
}

// ===== Stagnation =====
// Veraendert sich die Population noch? Alle evo_stagnation_window Steps je Art:
//   Ereignisse = Geburten + gefressen + verhungert + an Alter gestorben + Zuwanderer (im Fenster)
//   Steps je Ereignis = Lebens-Steps der Art im Fenster / Ereignisse (so lange lebt ein Agent im Mittel, bis ihn
//                       ein Ereignis trifft)
//   Stagnation der Art = Steps je Ereignis / (evo_stagnation_scale x Hoechstalter), hoechstens 1 (kein Ereignis: 1).
//                       Massstab 0.5: 1 heisst, jeder stirbt nur noch an Alter und wird genau einmal ersetzt.
// Stagnation der Welt = Mittel beider Arten. Ueber evo_stagnation_threshold driftet die Welt (wenn ein
// Drift-Schalter an ist) am Fensterende um evo_stagnation_drift x Ueberschuss (0..1), auch ohne Zuwanderung.
// Nicht waehrend der Basislinie: dort ist noch niemand alt genug zum Sterben, das waere keine Stagnation.
static void update_stagnation(evo_world* w){
    const sim_config* c = &w->eff;
    for(int s = 0; s < 2; s++) w->stag_exposure[s] += w->st[s].alive;
    if(w->step - w->stag_since < c->evo_stagnation_window) return;

    w->stagnation = 0.0;
    for(int s = 0; s < 2; s++){
        const evo_species_stats* st = &w->st[s];
        long long now[EVO_STAG_EVENTS] = {st->births, st->deaths_eaten, st->deaths_starved, st->deaths_age, st->immigrants};
        long long events = 0;
        for(int k = 0; k < EVO_STAG_EVENTS; k++){
            w->stag_count[s][k] = now[k] - w->stag_start[s][k];
            w->stag_start[s][k] = now[k];
            events += w->stag_count[s][k];
        }
        w->stag_steps[s] = events > 0 ? w->stag_exposure[s] / (double)events : -1.0;
        w->stag_species[s] = events > 0 ? clampd(w->stag_steps[s] / (c->evo_stagnation_scale * c->evo_max_age), 0.0, 1.0) : 1.0;
        w->stagnation += 0.5 * w->stag_species[s];
        w->stag_exposure[s] = 0.0;
    }
    w->stag_since = w->step;

    double thr = c->evo_stagnation_threshold;
    double excess = thr < 1.0 ? clampd((w->stagnation - thr) / (1.0 - thr), 0.0, 1.0) : 0.0;
    bool drifting = (c->evo_world_drift || c->evo_world_drift_all) && w->phase != EVO_PHASE_BASELINE;
    w->stag_drift = drifting ? c->evo_stagnation_drift * excess : 0.0;
    if(w->stag_drift > 0.0) drift_world(w, w->stag_drift);
}

// ===== Aufbau =====

static void place_initial(evo_world* w){
    for(int s = 0; s < 2; s++){
        int n = s == EVO_HUNTER ? w->eff.evo_start_hunters : w->eff.evo_start_prey;
        for(int k = 0; k < n; k++){
            evo_genome g = default_genome(w, s, &w->rng);
            double L = w->eff.border_length;
            evo_agent* a = spawn(w, s, &g, NULL, urand(&w->rng) * L, urand(&w->rng) * L, w->eff.evo_start_energy * w->eff.evo_capacity * g.size, 0);
            if(a == NULL && w->quarter_index >= 0) break;
        }
    }
}

// Gras-Energie der ganzen Karte zaehlen und mit evo_grass_cap auf die Grenze kuerzen: Bedarf = Gras, das
// evo_max_agents Agenten der Groesse 1 ganz fuellt (Kapazitaet / Gras->Energie), mal evo_grass_cap_share.
// Gekuerzt wird jede Zelle im gleichen Verhaeltnis, das Muster bleibt.
static void cap_grass(evo_world* w){
    const sim_config* c = &w->eff;
    int cells = w->grid * w->grid;
    double total = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:total)
    for(int k = 0; k < cells; k++) total += w->grass[k];
    w->grass_limit = 0.0;
    if(c->evo_grass_cap && c->evo_graze_efficiency > 0.0){
        w->grass_limit = c->evo_grass_cap_share * (double)w->max_agents * c->evo_capacity / c->evo_graze_efficiency;
        if(total > w->grass_limit){
            double f = total > 0.0 ? w->grass_limit / total : 0.0;
            #pragma omp parallel for schedule(static)
            for(int k = 0; k < cells; k++) w->grass[k] *= f;
            total = w->grass_limit;
        }
    }
    w->grass_total = total;
}

static void reset_grass(evo_world* w){
    int G = w->grid;
    for(int k = 0; k < G * G; k++) w->zshift[k] = 0.0;
    recompute_fertility(w);
    for(int k = 0; k < G * G; k++) w->grass[k] = w->fertility[k] * w->gq[w->cell_q[k]].grass_max;
    cap_grass(w);
}

static void capture_migration_scale(evo_world* w){
    w->migration_scale[0] = w->cfg.evo_graze_efficiency;
    w->migration_scale[1] = w->cfg.evo_catch_efficiency;
    w->migration_scale[2] = w->cfg.max_speed_prey;
    w->migration_scale[3] = w->cfg.max_speed_hunter;
}

static evo_world* evo_create_single(const sim_config* cfg, unsigned seed, int quarter){
    evo_world* w = calloc(1, sizeof(evo_world));
    if(w == NULL) return NULL;
    w->quarter_index = quarter;
    w->cfg = *cfg;
    w->immigrant_energy[EVO_HUNTER] = cfg->evo_immigrant_energy;
    w->immigrant_energy[EVO_PREY] = cfg->evo_immigrant_energy;
    capture_migration_scale(w);
    w->migration_balance_on = cfg->evo_migration_balance;
    w->eff = *cfg;
    for(int k = 0; k < EVO_DRIFT_COUNT; k++) w->drift_f[k] = 1.0;
    w->rng = ((uint64_t)seed << 1) ^ 0xA5A5A5A55A5A5A5Aull;
    w->serial_rng = ((uint64_t)seed << 1) ^ 0xC6BC279692B5CC83ull;
    w->noise_seed = (double)(seed % 100000u);
    w->max_agents = cfg->evo_max_agents;
    // Reserve, damit Zuwanderer auch in einer vollen Welt Platz finden (sonst kann eine Art aussterben)
    w->slots = w->max_agents + cfg->evo_min_prey + cfg->evo_min_hunters + 16;
    w->agents = calloc((size_t)w->slots, sizeof(evo_agent));
    w->free_cap = 2 * w->slots;
    w->free_heap = malloc(sizeof(int) * (size_t)w->free_cap);
    w->grid = cfg->evo_grid;
    size_t cells = (size_t)w->grid * (size_t)w->grid;
    w->grass = calloc(cells, sizeof(double));
    w->fertility = calloc(cells, sizeof(double));
    w->zshift = calloc(cells, sizeof(double));
    w->zshift_tmp = calloc(cells, sizeof(double));
    w->grass_sat = calloc((size_t)(w->grid + 1) * (size_t)(w->grid + 1), sizeof(double));
    w->cell_q = calloc(cells, 1);
    if(w->cell_q){
        for(int cy = 0; cy < w->grid; cy++){
            for(int cx = 0; cx < w->grid; cx++) w->cell_q[cy * w->grid + cx] = (unsigned char)((cx >= w->grid / 2 ? 1 : 0) + (cy >= w->grid / 2 ? 2 : 0));
        }
    }
    refresh_grass_cfg(w);
    w->inputs = calloc((size_t)w->slots * EVO_INPUT, sizeof(float));
    // Raumgitter: Groesse waehlt build_grid jeden Step nach der Dichte; Platz fuer die feinste Teilung
    w->sgrid = 1;
    w->scell = cfg->border_length;
    w->cell_start = calloc(2 * (size_t)EVO_GRID_MAX * EVO_GRID_MAX + 1, sizeof(int));
    w->cell_items = calloc((size_t)w->slots, sizeof(int));
    w->cell_pos = calloc((size_t)w->slots * 2, sizeof(double));
    w->cell_sp = calloc((size_t)w->slots, 1);
    w->agent_cell = calloc((size_t)w->slots, sizeof(int));
    if(!w->agents || !w->free_heap || !w->grass || !w->grass_sat || !w->cell_q || !w->fertility || !w->zshift || !w->zshift_tmp || !w->inputs || !w->cell_start || !w->cell_items || !w->cell_pos || !w->cell_sp || !w->agent_cell){
        evo_destroy(w);
        return NULL;
    }
    srand(seed);
    reset_grass(w);
    place_initial(w);
    w->phase = EVO_PHASE_BASELINE;
    w->easy = 0.0;
    for(int k = 0; k < cfg->auto_count; k++){
        const cfg_param* p = cfg_param_find(cfg->autos[k].key);
        w->auto_start[k] = p != NULL ? cfg_get(cfg, p) : 0.0;
    }
    return w;
}

static int quarter_share(int total, int quarter){
    return total / 4 + (quarter < total % 4 ? 1 : 0);
}

static void quarter_config(sim_config* dst, const sim_config* src, int q){
    *dst = *src;
    dst->evo_isolated_quarters = false;
    dst->border_length = src->border_length * 0.5;
    dst->evo_grid = (src->evo_grid + 1) / 2;
    dst->evo_max_agents = quarter_share(src->evo_max_agents, q);
    dst->evo_start_hunters = quarter_share(src->evo_start_hunters, q);
    dst->evo_start_prey = quarter_share(src->evo_start_prey, q);
    dst->evo_min_hunters = quarter_share(src->evo_min_hunters, q);
    dst->evo_min_prey = quarter_share(src->evo_min_prey, q);
    if(src->evo_quadrants){
        dst->evo_grass_max = src->evo_q_grass_max[q];
        dst->evo_grass_growth = src->evo_q_grass_growth[q];
        dst->evo_grass_seed = src->evo_q_grass_seed[q];
        dst->evo_noise_scale = src->evo_q_noise_scale[q];
        dst->evo_speck_amount = src->evo_q_speck_amount[q];
        dst->evo_fertile_threshold = src->evo_q_fertile_threshold[q];
        dst->evo_grass_contrast = src->evo_q_grass_contrast[q];
        dst->evo_shift_rate = src->evo_q_shift_rate[q];
    }
    dst->evo_quadrants = false;
    dst->auto_count = 0;
    for(int k = 0; k < src->auto_count; k++){
        cfg_automation au = src->autos[k];
        if(strcmp(au.key, "evo_min_hunters") == 0 || strcmp(au.key, "evo_min_prey") == 0) continue;
        if(strncmp(au.key, "evo_q", 5) == 0 && au.key[5] >= '1' && au.key[5] <= '4' && au.key[6] == '_'){
            if(!src->evo_quadrants || au.key[5] != '1' + q) continue;
            char key[sizeof(au.key)];
            snprintf(key, sizeof(key), "evo_%s", au.key + 7);
            snprintf(au.key, sizeof(au.key), "%s", key);
        } else if(src->evo_quadrants){
            static const char* const grass_keys[] = {
                "evo_grass_max", "evo_grass_growth", "evo_grass_seed", "evo_noise_scale",
                "evo_speck_amount", "evo_fertile_threshold", "evo_grass_contrast", "evo_shift_rate"
            };
            bool ignored = false;
            for(size_t j = 0; j < sizeof(grass_keys) / sizeof(grass_keys[0]); j++)
                if(strcmp(au.key, grass_keys[j]) == 0) ignored = true;
            if(ignored) continue;
        }
        dst->autos[dst->auto_count++] = au;
    }
}

static void composite_metrics(evo_world* w){
    w->grass_total = w->grass_limit = w->stagnation = w->stag_drift = w->easy = 0.0;
    for(int k = 0; k < EVO_DRIFT_COUNT; k++) w->drift_f[k] = 0.0;
    for(int s = 0; s < 2; s++){
        evo_species_stats* st = &w->st[s];
        st->alive = w->alive_n[s] = 0;
        st->births = st->deaths_eaten = st->deaths_starved = st->deaths_age = st->immigrants = 0;
        st->base_exposure = st->base_deaths = st->ema_exposure = st->ema_deaths = 0.0;
        st->max_generation = 0;
        w->stag_species[s] = w->stag_steps[s] = 0.0;
        for(int k = 0; k < EVO_STAG_EVENTS; k++) w->stag_count[s][k] = 0;
    }
    for(int q = 0; q < 4; q++){
        evo_world* c = w->quarter_worlds[q];
        w->grass_total += c->grass_total;
        w->grass_limit += c->grass_limit;
        w->stagnation += c->stagnation * 0.25;
        w->stag_drift += c->stag_drift * 0.25;
        w->easy += c->easy * 0.25;
        for(int k = 0; k < EVO_DRIFT_COUNT; k++) w->drift_f[k] += c->drift_f[k] * 0.25;
        for(int s = 0; s < 2; s++){
            evo_species_stats* st = &w->st[s];
            const evo_species_stats* cs = &c->st[s];
            st->alive += c->alive_n[s];
            w->alive_n[s] += c->alive_n[s];
            st->alive_q[q] = c->alive_n[s];
            st->births += cs->births; st->deaths_eaten += cs->deaths_eaten;
            st->deaths_starved += cs->deaths_starved; st->deaths_age += cs->deaths_age;
            st->immigrants += cs->immigrants;
            st->base_exposure += cs->base_exposure; st->base_deaths += cs->base_deaths;
            st->ema_exposure += cs->ema_exposure; st->ema_deaths += cs->ema_deaths;
            if(cs->max_generation > st->max_generation) st->max_generation = cs->max_generation;
            w->stag_species[s] += c->stag_species[s] * 0.25;
            w->stag_steps[s] += c->stag_steps[s] * 0.25;
            for(int k = 0; k < EVO_STAG_EVENTS; k++) w->stag_count[s][k] += c->stag_count[s][k];
        }
    }
    w->step = w->quarter_worlds[0]->step;
    w->phase = w->quarter_worlds[0]->phase;
}

void evo_prepare_view(evo_world* w){
    if(!w->is_composite) return;
    int n = 0, G = w->grid, half = G / 2;
    w->grass_ref = 0.0;
    for(int q = 0; q < 4; q++){
        const evo_world* c = w->quarter_worlds[q];
        double x = (q & 1) ? w->cfg.border_length * 0.5 : 0.0;
        double y = (q & 2) ? w->cfg.border_length * 0.5 : 0.0;
        for(int i = 0; i < c->count; i++){
            if(!c->agents[i].alive) continue;
            w->agents[n] = c->agents[i];
            w->agents[n].pos[0] += x;
            w->agents[n].pos[1] += y;
            memcpy(w->inputs + (size_t)n * EVO_INPUT, c->inputs + (size_t)i * EVO_INPUT, sizeof(float) * EVO_INPUT);
            n++;
        }
        int ox = (q & 1) ? half : 0, oy = (q & 2) ? half : 0;
        for(int cy = 0; cy < half; cy++){
            for(int cx = 0; cx < half; cx++){
                int dst = (oy + cy) * G + ox + cx, src = cy * half + cx;
                w->grass[dst] = c->grass[src];
                w->fertility[dst] = c->fertility[src];
                w->cell_q[dst] = (unsigned char)q;
            }
        }
        w->gq[q] = c->gq[0];
        if(c->grass_ref > w->grass_ref) w->grass_ref = c->grass_ref;
    }
    if(w->grass_ref <= 1e-12) w->grass_ref = 1.0;
    w->count = n;
}

evo_world* evo_create(const sim_config* cfg, unsigned seed){
    if(!cfg->evo_isolated_quarters) return evo_create_single(cfg, seed, -1);
    evo_world* w = calloc(1, sizeof(evo_world));
    if(w == NULL) return NULL;
    w->is_composite = true;
    w->quarter_index = -1;
    w->cfg = w->eff = *cfg;
    w->max_agents = cfg->evo_max_agents;
    for(int k = 0; k < cfg->auto_count; k++){
        const cfg_param* p = cfg_param_find(cfg->autos[k].key);
        w->auto_start[k] = p != NULL ? cfg_get(cfg, p) : 0.0;
    }
    for(int q = 0; q < 4; q++){
        sim_config local;
        quarter_config(&local, cfg, q);
        w->quarter_worlds[q] = evo_create_single(&local, seed + 0x9E3779B9u * (unsigned)q, q);
        if(w->quarter_worlds[q] == NULL || w->quarter_worlds[q]->slots > INT_MAX - w->slots){
            evo_destroy(w);
            return NULL;
        }
        w->slots += w->quarter_worlds[q]->slots;
    }
    int half = w->quarter_worlds[0]->grid;
    if(half > INT_MAX / 2){ evo_destroy(w); return NULL; }
    w->grid = half * 2;
    size_t cells = (size_t)w->grid * (size_t)w->grid;
    w->agents = calloc((size_t)w->slots, sizeof(evo_agent));
    w->inputs = calloc((size_t)w->slots * EVO_INPUT, sizeof(float));
    w->grass = calloc(cells, sizeof(double));
    w->fertility = calloc(cells, sizeof(double));
    w->cell_q = calloc(cells, 1);
    if(!w->agents || !w->inputs || !w->grass || !w->fertility || !w->cell_q){
        evo_destroy(w);
        return NULL;
    }
    composite_metrics(w);
    evo_prepare_view(w);
    return w;
}

void evo_destroy(evo_world* w){
    if(w == NULL) return;
    if(w->is_composite){
        for(int q = 0; q < 4; q++) evo_destroy(w->quarter_worlds[q]);
        if(w->log) fclose(w->log);
        free(w->agents); free(w->inputs); free(w->grass); free(w->fertility); free(w->cell_q);
        free(w);
        return;
    }
    if(w->agents){
        for(int i = 0; i < w->slots; i++){
            nn_f_free(&w->agents[i].brain);
            nn_free(&w->agents[i].born);
            free(w->agents[i].h);
            free(w->agents[i].h_next);
        }
    }
    if(w->log) fclose(w->log);
    free(w->grass_sat);
    free(w->cell_q);
    free(w->agents); free(w->free_heap); free(w->grass); free(w->fertility); free(w->zshift); free(w->zshift_tmp); free(w->inputs);
    free(w->cell_start); free(w->cell_items); free(w->agent_cell); free(w->cell_pos); free(w->cell_sp);
    free(w);
}

// ===== Raumgitter =====

static int scell_of(const evo_world* w, double x, double y){
    int cx = (int)(x / w->scell), cy = (int)(y / w->scell);
    cx = cx < 0 ? 0 : (cx >= w->sgrid ? w->sgrid - 1 : cx);
    cy = cy < 0 ? 0 : (cy >= w->sgrid ? w->sgrid - 1 : cy);
    return cy * w->sgrid + cx;
}

// Raumgitter fuer die Nachbarsuche. Die Zellgroesse folgt der Dichte (im Mittel EVO_GRID_PER_CELL Agenten je
// Zelle), nicht der Sichtweite: Sicht, Fress- und Partnerreichweite durchsuchen jeweils so viele Zellen, wie ihre
// eigene Reichweite braucht. Mit festen Zellen in Grund-Sichtweite lagen bei hoher Dichte Hunderte Agenten in
// einer Zelle, und jede Suche lief sie alle ab, auch wenn die Reichweite nur einen Bruchteil der Zelle war.
static void build_grid(evo_world* w){
    int alive = w->alive_n[0] + w->alive_n[1];
    int target = (int)ceil(sqrt((double)alive / EVO_GRID_PER_CELL));
    target = target < 1 ? 1 : (target > EVO_GRID_MAX ? EVO_GRID_MAX : target);
    // nur bei deutlicher Aenderung umstellen (die Teilung muss die Weltlaenge genau treffen, wegen des Torus)
    if(target > w->sgrid * 5 / 4 || target < w->sgrid * 4 / 5 || w->scell != w->eff.border_length / (double)w->sgrid){
        w->sgrid = target;
        w->scell = w->eff.border_length / (double)w->sgrid;
    }
    int cells = w->sgrid * w->sgrid;
    int buckets = 2 * cells;   // erst alle Hunter-Zellen, dann alle Prey-Zellen
    memset(w->cell_start, 0, sizeof(int) * (size_t)(buckets + 1));
    double max_r = 0.0;
    for(int i = 0; i < w->count; i++){
        if(!w->agents[i].alive) continue;
        if(evo_mass(&w->agents[i]) > max_r) max_r = evo_mass(&w->agents[i]);
        int c = scell_of(w, w->agents[i].pos[0], w->agents[i].pos[1]);
        w->agent_cell[i] = c;
        w->cell_start[w->agents[i].species * cells + c + 1]++;
    }
    for(int c = 0; c < buckets; c++) w->cell_start[c + 1] += w->cell_start[c];
    int* fill = malloc(sizeof(int) * (size_t)buckets);
    memcpy(fill, w->cell_start, sizeof(int) * (size_t)buckets);
    for(int i = 0; i < w->count; i++){
        if(!w->agents[i].alive) continue;
        int q = fill[w->agents[i].species * cells + w->agent_cell[i]]++;
        w->cell_items[q] = i;
        // Kopie von Position und Art in Zellreihenfolge: die Nachbarsuche liest so zusammenhaengenden Speicher
        // statt fuer jeden Kandidaten eine andere Stelle im grossen Agenten-Feld
        w->cell_pos[2 * q] = w->agents[i].pos[0];
        w->cell_pos[2 * q + 1] = w->agents[i].pos[1];
        w->cell_sp[q] = (unsigned char)w->agents[i].species;
    }
    free(fill);
    w->max_radius = w->eff.body_radius * sqrt(max_r);
}

// Zellen im Umkreis der Reichweite reach um Agent a: Spanne, die search_cells() durchlaeuft.
static int reach_cells(const evo_world* w, double reach){
    int r = (int)ceil(reach / w->scell);
    return r < 1 ? 1 : r;
}

// ===== Sinne =====

// Summen-Tabelle: sat[(y)*(G+1)+x] = Gras aller Zellen mit cx < x und cy < y.
static void build_grass_sat(evo_world* w){
    int G = w->grid, S = G + 1;
    for(int x = 0; x <= G; x++) w->grass_sat[x] = 0.0;
    for(int y = 1; y <= G; y++){
        double row = 0.0;
        w->grass_sat[y * S] = 0.0;
        for(int x = 1; x <= G; x++){
            row += w->grass[(y - 1) * G + (x - 1)];
            w->grass_sat[y * S + x] = w->grass_sat[(y - 1) * S + x] + row;
        }
    }
}

// Mittleres Gras (0..1 von evo_grass_max) in den Zellen [x0, x1) x [y0, y1); leeres Fenster = 0.
static double grass_box_clamped(const evo_world* w, int x0, int y0, int x1, int y1);

// Mit Torus: das Fenster laeuft ueber den Rand und wird in bis zu 4 Teile zerlegt.
static double grass_box(const evo_world* w, int x0, int y0, int x1, int y1){
    if(!w->eff.evo_wrap) return grass_box_clamped(w, x0, y0, x1, y1);
    int G = w->grid;
    if(x1 - x0 >= G){ x0 = 0; x1 = G; }
    if(y1 - y0 >= G){ y0 = 0; y1 = G; }
    if(x1 <= x0 || y1 <= y0) return 0.0;
    int xs[2][2], ys[2][2], nx = 0, ny = 0;
    int a0 = pmod(x0, G), a1 = a0 + (x1 - x0);
    if(a1 <= G){ xs[0][0] = a0; xs[0][1] = a1; nx = 1; } else { xs[0][0] = a0; xs[0][1] = G; xs[1][0] = 0; xs[1][1] = a1 - G; nx = 2; }
    int b0 = pmod(y0, G), b1 = b0 + (y1 - y0);
    if(b1 <= G){ ys[0][0] = b0; ys[0][1] = b1; ny = 1; } else { ys[0][0] = b0; ys[0][1] = G; ys[1][0] = 0; ys[1][1] = b1 - G; ny = 2; }
    double sum = 0.0;
    for(int i = 0; i < nx; i++){
        for(int j = 0; j < ny; j++){
            int n = (xs[i][1] - xs[i][0]) * (ys[j][1] - ys[j][0]);
            sum += grass_box_clamped(w, xs[i][0], ys[j][0], xs[i][1], ys[j][1]) * (double)n;
        }
    }
    return sum / (double)((x1 - x0) * (y1 - y0));
}

static double grass_box_clamped(const evo_world* w, int x0, int y0, int x1, int y1){
    int G = w->grid, S = G + 1;
    x0 = x0 < 0 ? 0 : (x0 > G ? G : x0); x1 = x1 < 0 ? 0 : (x1 > G ? G : x1);
    y0 = y0 < 0 ? 0 : (y0 > G ? G : y0); y1 = y1 < 0 ? 0 : (y1 > G ? G : y1);
    int n = (x1 - x0) * (y1 - y0);
    if(n <= 0) return 0.0;
    double sum = w->grass_sat[y1 * S + x1] - w->grass_sat[y0 * S + x1] - w->grass_sat[y1 * S + x0] + w->grass_sat[y0 * S + x0];
    return sum / ((double)n * w->grass_ref);
}

static void insert_nearest(int* idx, double* dist, int n, int who, double d){
    if(d >= dist[n - 1]) return;
    int k = n - 1;
    while(k > 0 && dist[k - 1] > d){
        idx[k] = idx[k - 1];
        dist[k] = dist[k - 1];
        k--;
    }
    idx[k] = who;
    dist[k] = d;
}

// Die n naechsten Agenten der Art sp in Sichtweite von Agent i (aufsteigend nach Abstand, Rest -1 / 1e30).
// Sucht Ring um Ring um die eigene Zelle nach aussen und hoert auf, sobald alle n Plaetze belegt sind und der
// naechste Ring nichts Naeheres mehr enthalten kann (Ring k liegt mindestens (k-1) Zellen weit weg). So kostet ein
// Agent in dichtem Gedraenge nicht mehr alle Hunderte Nachbarn in Sichtweite, sondern nur die naechsten Ringe.
static void scan_items(const evo_world* w, int i, const evo_agent* a, int q0, int q1, double sight, int* idx, double* dist, int n){
    for(int q = q0; q < q1; q++){
        int o = w->cell_items[q];
        if(o == i) continue;
        double dx = wrap_delta(w, w->cell_pos[2 * q] - a->pos[0]), dy = wrap_delta(w, w->cell_pos[2 * q + 1] - a->pos[1]);
        double d2 = dx * dx + dy * dy;
        if(d2 > sight * sight) continue;   // Wurzel nur fuer Nachbarn in Sichtweite
        double d = sqrt(d2);
        if(d > sight) continue;
        insert_nearest(idx, dist, n, o, d);
    }
}
static void scan_cell(const evo_world* w, int i, const evo_agent* a, int cell, double sight, int* idx, double* dist, int n){
    scan_items(w, i, a, w->cell_start[cell], w->cell_start[cell + 1], sight, idx, dist, n);
}
static void nearest_of_species(const evo_world* w, int i, int sp, double sight, int* idx, double* dist, int n){
    const evo_agent* a = &w->agents[i];
    int G = w->sgrid, base = sp * G * G;
    int q0 = w->cell_start[base], q1 = w->cell_start[base + G * G];
    if(q0 == q1) return;   // keine Agenten dieser Art
    int range = (int)ceil(sight / w->scell);
    int cell = scell_of(w, a->pos[0], a->pos[1]);
    int cx = cell % G, cy = cell / G;
    long long window = (long long)(2 * range + 1) * (2 * range + 1);
    if((w->eff.evo_wrap && 2 * range + 1 >= G) || q1 - q0 <= window){
        // Fenster umfasst die ganze Welt, oder die Art ist so selten, dass alle ihre Agenten weniger sind als die
        // Zellen im Fenster (z. B. 3 Hunter): direkt alle pruefen statt Hunderte leerer Zellen abzulaufen
        scan_items(w, i, a, q0, q1, sight, idx, dist, n);
        return;
    }
    for(int k = 0; k <= range; k++){
        if(k >= 1 && dist[n - 1] <= (double)(k - 1) * w->scell) break;   // alle Plaetze belegt, weiter aussen nichts Naeheres
        for(int gy = cy - k; gy <= cy + k; gy++){
            int edge = gy == cy - k || gy == cy + k;
            int y = w->eff.evo_wrap ? pmod(gy, G) : gy;
            if(y < 0 || y >= G) continue;
            for(int gx = cx - k; gx <= cx + k; gx += edge || k == 0 ? 1 : 2 * k){
                int x = w->eff.evo_wrap ? pmod(gx, G) : gx;
                if(x < 0 || x >= G) continue;
                scan_cell(w, i, a, base + y * G + x, sight, idx, dist, n);
            }
        }
    }
}

static double grass_under_agent(const evo_world* w, const evo_agent* a){
    int center = cell_of(w, a->pos[0], a->pos[1]);
    if(a->g.grass_precision) return w->grass[center];
    int G = w->grid, x0, x1, y0, y1;
    double cell = w->eff.border_length / G, radius = evo_radius(w, a);
    graze_bounds(a->pos[0], radius, cell, G, w->eff.evo_wrap, &x0, &x1);
    graze_bounds(a->pos[1], radius, cell, G, w->eff.evo_wrap, &y0, &y1);
    if(x0 == x1 && y0 == y1) return w->grass[center];
    double total = 0.0;
    int n = 0;
    for(int y = y0; y <= y1; y++) for(int x = x0; x <= x1; x++){
        int cx = pmod(x, G), cy = pmod(y, G);
        if(!graze_covers(w, a, cx, cy, cell, radius)) continue;
        total += w->grass[cy * G + cx];
        n++;
    }
    return n > 0 ? total / n : w->grass[center];
}

// Fuellt die Inputs und gibt die Bereiche der Inputs zurueck, die nicht 0 sein koennen (besetzte Nachbar-Plaetze
// liegen am Anfang jeder Gruppe, nach Naehe sortiert; dazu die 11 Eigenwerte): ranges[2*k], ranges[2*k+1].
static int sense(const evo_world* w, int i, float* in, int active_inputs, int* ranges){
    const evo_agent* a = &w->agents[i];
    const sim_config* c = &w->eff;
    double sight = evo_sight(w, a);
    // Hunter: 27 Preys + 5 Hunter; Preys: 5 Hunter + 27 Preys (wie im RL-Modus)
    int n_prey = a->species == EVO_HUNTER ? NN_NEIGHBOURS - NN_SLOT_HUNTERS : NN_NEIGHBOURS - NN_SLOT_HUNTERS;
    int n_hunt = NN_SLOT_HUNTERS;
    int idx_p[NN_NEIGHBOURS], idx_h[NN_NEIGHBOURS];
    double d_p[NN_NEIGHBOURS], d_h[NN_NEIGHBOURS];
    for(int k = 0; k < NN_NEIGHBOURS; k++){ idx_p[k] = idx_h[k] = -1; d_p[k] = d_h[k] = 1e30; }
    nearest_of_species(w, i, EVO_PREY, sight, idx_p, d_p, n_prey);
    nearest_of_species(w, i, EVO_HUNTER, sight, idx_h, d_h, n_hunt);
    double vref = 1.5 * (c->max_speed_hunter > c->max_speed_prey ? c->max_speed_hunter : c->max_speed_prey);
    memset(in, 0, sizeof(float) * EVO_INPUT);
    double L = c->border_length;
    in[0] = idx_h[0] >= 0 ? clampd(d_h[0] / sight, 0.0, 1.0) : 1.0;
    in[1] = idx_p[0] >= 0 ? clampd(d_p[0] / sight, 0.0, 1.0) : 1.0;
    in[2] = 1.0;
    if(!c->evo_wrap){
        double wall = fmin(fmin(a->pos[0], L - a->pos[0]), fmin(a->pos[1], L - a->pos[1]));
        in[2] = clampd(wall / sight, 0.0, 1.0);
    }
    double cell_size = L / (double)w->grid;
    int gx0 = (int)(a->pos[0] / cell_size), gy0 = (int)(a->pos[1] / cell_size);
    double local_grass = clampd(grass_under_agent(w, a) / w->grass_ref, 0.0, 1.0);
    double nearest_grass = 1.0;
    int grass_range = (int)ceil(sight / cell_size);
    int gxlo = gx0 - grass_range, gxhi = gx0 + grass_range;
    int gylo = gy0 - grass_range, gyhi = gy0 + grass_range;
    if(c->evo_wrap && gxhi - gxlo + 1 >= w->grid){ gxlo = 0; gxhi = w->grid - 1; }
    else if(!c->evo_wrap){ if(gxlo < 0) gxlo = 0; if(gxhi >= w->grid) gxhi = w->grid - 1; }
    if(c->evo_wrap && gyhi - gylo + 1 >= w->grid){ gylo = 0; gyhi = w->grid - 1; }
    else if(!c->evo_wrap){ if(gylo < 0) gylo = 0; if(gyhi >= w->grid) gyhi = w->grid - 1; }
    for(int gy = gylo; gy <= gyhi; gy++){
        for(int gx = gxlo; gx <= gxhi; gx++){
            int cx = c->evo_wrap ? pmod(gx, w->grid) : gx;
            int cy = c->evo_wrap ? pmod(gy, w->grid) : gy;
            int cell = cy * w->grid + cx;
            if(w->grass[cell] < 0.1 * w->grass_ref) continue;
            double dx = wrap_delta(w, ((double)cx + 0.5) * cell_size - a->pos[0]);
            double dy = wrap_delta(w, ((double)cy + 0.5) * cell_size - a->pos[1]);
            double d = sqrt(dx * dx + dy * dy);
            if(d <= sight && d < nearest_grass * sight) nearest_grass = d / sight;
        }
    }
    in[3] = nearest_grass;
    in[4] = (float)local_grass;
    float* sensors = in + EVO_CORE_INPUT;
    for(int k = 0; k < NN_NEIGHBOURS; k++){
        int o;
        double d;
        bool hunter_slot = a->species == EVO_HUNTER ? k >= n_prey : k < n_hunt;
        if(hunter_slot){
            int j = a->species == EVO_HUNTER ? k - n_prey : k;
            o = idx_h[j]; d = d_h[j];
        } else {
            int j = a->species == EVO_HUNTER ? k : k - n_hunt;
            o = idx_p[j]; d = d_p[j];
        }
        if(o < 0) continue;
        const evo_agent* b = &w->agents[o];
        double closeness = d > 1e-9 ? (1.0 - d / sight) / d : 0.0;
        float* s = sensors + k * EVO_SLOT_VALUES;
        s[0] = wrap_delta(w, b->pos[0] - a->pos[0]) * closeness;
        s[1] = wrap_delta(w, b->pos[1] - a->pos[1]) * closeness;
        s[2] = b->vel[0] / vref;
        s[3] = b->vel[1] / vref;
        s[4] = clampd(b->log_size - a->log_size, -2.0, 2.0) * 0.5;
        for(int q = 0; q < 3; q++) s[5 + q] = 2.0 * b->g.look[q] - 1.0;   // Aussehen des Nachbarn
    }
    float* t = sensors + NN_NEIGHBOURS * EVO_SLOT_VALUES;
    // Wand-Abstaende (ohne Waende: immer "weit weg")
    t[0] = c->evo_wrap ? 1.0 : clampd((L - a->pos[1]) / sight, 0.0, 1.0);
    t[1] = c->evo_wrap ? 1.0 : clampd(a->pos[1] / sight, 0.0, 1.0);
    t[2] = c->evo_wrap ? 1.0 : clampd(a->pos[0] / sight, 0.0, 1.0);
    t[3] = c->evo_wrap ? 1.0 : clampd((L - a->pos[0]) / sight, 0.0, 1.0);
    double top = evo_top_speed(w, a);
    t[4] = a->vel[0] / top;
    t[5] = a->vel[1] / top;
    t[6] = a->pump_size > 0.0 ? energy_fraction(a->energy, evo_capacity(w, a)) : a->energy / evo_capacity(w, a);
    int G = w->grid;
    int gx = (int)(a->pos[0] / L * G), gy = (int)(a->pos[1] / L * G);
    gx = gx < 0 ? 0 : (gx >= G ? G - 1 : gx);
    gy = gy < 0 ? 0 : (gy >= G ? G - 1 : gy);
    t[7] = (float)local_grass;
    // Sichtfenster: Quadrat mit halber Kantenlaenge = Sichtweite (in Zellen), mindestens die Nachbarzellen
    int rc = (int)ceil(sight / L * G);
    if(rc < 1) rc = 1;
    int x0 = gx - rc, x1 = gx + rc + 1, y0 = gy - rc, y1 = gy + rc + 1;
    t[8] = grass_box(w, x0, y0, x1, y1);
    t[9] = grass_box(w, gx + 1, y0, x1, y1) - grass_box(w, x0, y0, gx, y1);   // rechts minus links
    t[10] = grass_box(w, x0, gy + 1, x1, y1) - grass_box(w, x0, y0, x1, gy);  // unten minus oben
    // besetzte Bereiche: je Gruppe die ersten Plaetze (Plaetze fuellen sich von vorn, leere sind genau 0)
    int nh = 0, np = 0;
    while(nh < n_hunt && idx_h[nh] >= 0) nh++;
    while(np < n_prey && idx_p[np] >= 0) np++;
    int first_h = a->species == EVO_HUNTER ? n_prey : 0, first_p = a->species == EVO_HUNTER ? 0 : n_hunt;
    int nr = 0;
    int start = EVO_CORE_INPUT + first_h * EVO_SLOT_VALUES;
    int end = EVO_CORE_INPUT + (first_h + nh) * EVO_SLOT_VALUES;
    if(end > active_inputs) end = active_inputs;
    if(nh > 0 && start < end){ ranges[2 * nr] = start; ranges[2 * nr + 1] = end; nr++; }
    start = EVO_CORE_INPUT + first_p * EVO_SLOT_VALUES;
    end = EVO_CORE_INPUT + (first_p + np) * EVO_SLOT_VALUES;
    if(end > active_inputs) end = active_inputs;
    if(np > 0 && start < end){ ranges[2 * nr] = start; ranges[2 * nr + 1] = end; nr++; }
    start = EVO_CORE_INPUT + NN_NEIGHBOURS * EVO_SLOT_VALUES;
    if(active_inputs > start){ ranges[2 * nr] = start; ranges[2 * nr + 1] = active_inputs; nr++; }
    return nr;
}

// ===== Fortpflanzung =====

static bool fertile(const evo_world* w, const evo_agent* a){
    return a->alive && (double)a->since_birth_given >= a->g.fertility && a->energy >= a->g.threshold * evo_capacity(w, a)
        && (!w->eff.evo_mate_output || a->mate_pending);
}

static double mate_distance(const evo_world* w, const evo_agent* a, const evo_agent* b){
    return w->eff.eat_tolerance * (evo_radius(w, a) + evo_radius(w, b)) / (2.0 * w->eff.body_radius);
}

// Geburten nur bis max_agents; keine Art darf die Welt allein fuellen (Preys hoechstens 90 %, Hunter hoechstens
// evo_hunter_share), sonst kann die andere weder geboren werden noch zuwandern.
static bool room_for(const evo_world* w, int species){
    int prey = w->alive_n[EVO_PREY] + w->pending[EVO_PREY], alive = prey + w->alive_n[EVO_HUNTER] + w->pending[EVO_HUNTER];
    if(alive >= w->max_agents) return false;
    if(species == EVO_PREY && prey >= (int)(0.9 * w->max_agents)) return false;
    if(species == EVO_HUNTER && alive - prey >= (int)(w->eff.evo_hunter_share * w->max_agents)) return false;
    return true;
}

// Eine Geburt in drei Teilen (reproduce): give_birth meldet seriell einen Auftrag an (Eltern, Platz frei);
// plan_birth (Gene, Lebensfaehigkeit, Energie) und build_child_brain laufen danach parallel, jeder Auftrag mit
// eigenem Zufallsstrom, daher unabhaengig von der Thread-Zahl; zuletzt bucht reproduce seriell die Energie und
// setzt die Kinder in die Welt. Jeder Elternteil steckt in hoechstens einem Auftrag, seine Werte aendern sich
// also nicht, waehrend die Auftraege parallel geplant werden. Nicht lebensfaehige Auftraege haben ihren Platz in
// room_for bis zum Ende des Steps belegt (nur knapp unter evo_max_agents spuerbar).
typedef struct birth_job{
    int ia, ib;           // Eltern (ib = -1: Teilung)
    uint64_t rng;
    bool viable;          // ab hier von plan_birth gesetzt
    evo_genome g;
    double sigma, x, y, energy, give_a, give_b;
    int first, second;    // Elternplatz des Netzes, zweiter Elternteil fuer die Gewichtsmischung (-1 = keiner)
    int species, gen;
    neural_net brain;
} birth_job;
typedef struct birth_list{ birth_job* v; int n, cap; } birth_list;

static void inherit_gru_state(evo_agent* child, const evo_agent* a, const evo_agent* b, double noise, uint64_t* rng){
    for(int m = 0; m < child->brain.L.memory; m++){
        double from_a = m < a->brain.L.memory ? a->h[m] : 0.0;
        double value = from_a;
        if(b != NULL){
            double from_b = m < b->brain.L.memory ? b->h[m] : 0.0;
            value = urand(rng) < 0.5 ? from_a : from_b;
        }
        child->h[m] = (float)clampd(value + noise * grand(rng), -1.0, 1.0);
    }
}

static void build_child_brain(const evo_world* w, birth_job* j){
    const neural_net* first = &w->agents[j->first].born;
    copy_brain(&j->brain, first);
    if(j->second >= 0){
        // gleiche Form: jedes Gewicht (und damit jede Verbindung) zufaellig von einem Elternteil
        const neural_net* second = &w->agents[j->second].born;
        if(first->L.param_count == second->L.param_count && first->L.hidden == second->L.hidden
           && first->L.layers == second->L.layers && first->L.memory == second->L.memory){
            for(int k = 0; k < j->brain.L.param_count; k++) if(urand(&j->rng) < 0.5) j->brain.p[k] = second->p[k];
        }
    }
    resize_brain_inputs(&j->brain, j->g.inputs, gm_sigma(w, &j->g), &j->rng);
    mutate_weights_evo(w, &j->brain, &j->g, j->sigma, &j->rng);
}

static void plan_birth(const evo_world* w, birth_job* j){
    int ia = j->ia, ib = j->ib;
    const evo_agent* a = &w->agents[ia];
    const evo_agent* b = ib >= 0 ? &w->agents[ib] : NULL;
    uint64_t* rng = &j->rng;
    j->viable = false;
    evo_genome g;
    double sigma;
    int first = ia, second = -1;
    if(b == NULL){
        g = a->g;
        sigma = a->g.mutation;
    } else {
        // wie in der Natur: jedes Gen zufaellig von einem Elternteil, Mutation mit dem Mittel beider Mutationsstaerken
        g.size      = urand(rng) < 0.5 ? a->g.size : b->g.size;
        g.muscle    = urand(rng) < 0.5 ? a->g.muscle : b->g.muscle;
        g.sight     = urand(rng) < 0.5 ? a->g.sight : b->g.sight;
        g.threshold = urand(rng) < 0.5 ? a->g.threshold : b->g.threshold;
        g.invest    = urand(rng) < 0.5 ? a->g.invest : b->g.invest;
        g.fertility = urand(rng) < 0.5 ? a->g.fertility : b->g.fertility;
        g.mutation  = urand(rng) < 0.5 ? a->g.mutation : b->g.mutation;
        g.sexual    = urand(rng) < 0.5 ? a->g.sexual : b->g.sexual;
        g.wiring    = urand(rng) < 0.5 ? a->g.wiring : b->g.wiring;
        g.hebb_rate = urand(rng) < 0.5 ? a->g.hebb_rate : b->g.hebb_rate;
        for(int k = 0; k < 4; k++) g.hebb[k] = urand(rng) < 0.5 ? a->g.hebb[k] : b->g.hebb[k];
        for(int k = 0; k < 3; k++){
            g.look[k] = urand(rng) < 0.5 ? a->g.look[k] : b->g.look[k];
            g.pref[k] = urand(rng) < 0.5 ? a->g.pref[k] : b->g.pref[k];
        }
        g.tolerance = urand(rng) < 0.5 ? a->g.tolerance : b->g.tolerance;
        g.inputs = urand(rng) < 0.5 ? a->g.inputs : b->g.inputs;
        g.grass_precision = urand(rng) < 0.5 ? a->g.grass_precision : b->g.grass_precision;
        // Mutations- und Lern-Gene: mit dem Schalter ebenfalls von einem zufaelligen Elternteil, sonst unveraendert
        // (ohne Zufallszahlen, damit Laeufe ohne Schalter wie vorher ablaufen)
        g.mut_weights = a->g.mut_weights; g.mut_sigma = a->g.mut_sigma; g.mut_struct = a->g.mut_struct;
        g.arch_prob = a->g.arch_prob; g.arch_step = a->g.arch_step; g.arch_noise = a->g.arch_noise;
        g.hebb_mut = a->g.hebb_mut; g.hebb_clip = a->g.hebb_clip;
        if(w->eff.evo_genetic_mutation){
            if(urand(rng) < 0.5) g.mut_weights = b->g.mut_weights;
            if(urand(rng) < 0.5) g.mut_sigma = b->g.mut_sigma;
            if(urand(rng) < 0.5) g.mut_struct = b->g.mut_struct;
            if(urand(rng) < 0.5) g.arch_prob = b->g.arch_prob;
            if(urand(rng) < 0.5) g.arch_step = b->g.arch_step;
            if(urand(rng) < 0.5) g.arch_noise = b->g.arch_noise;
            if(urand(rng) < 0.5) g.hebb_mut = b->g.hebb_mut;
            if(urand(rng) < 0.5) g.hebb_clip = b->g.hebb_clip;
        }
        if(w->eff.evo_gene_rates){
            // eigene Raten: wie die Gene, je Rate zufaellig von einem Elternteil
            for(int k = 0; k < EVO_RATE_COUNT; k++) g.rate[k] = urand(rng) < 0.5 ? a->g.rate[k] : b->g.rate[k];
        } else {
            memcpy(g.rate, a->g.rate, sizeof(g.rate));
        }
        sigma = 0.5 * (a->g.mutation + b->g.mutation);
        // Netze: das geerbte, nicht das im Leben Gelernte. Gleiche Form: jedes Gewicht (und damit jede Verbindung)
        // zufaellig von einem Elternteil.
        first = urand(rng) < 0.5 ? ia : ib;
        second = first == ia ? ib : ia;
    }
    double rate_mut = w->eff.evo_gene_rates ? w->eff.evo_rate_mutation : -1.0;
    mutate_genome_r(&g, sigma, rng, w->eff.evo_genetic_mutation, rate_mut);
    limit_prey_inputs(&w->eff, j->species, &g);
    {
        // Hebb-Staerke mit der Rate des Gens (Index 9) der Eltern: g.rate wurde oben schon mutiert, daher die des Elternteils
        double hs = rate_mut >= 0.0 ? sigma * a->g.rate[9] : sigma;
        mutate_hebb_rate(&g, hs, gm_hebb_mut(w, &g), rng);
    }
    // Lebensfaehigkeit: bekommt das Kind weniger als evo_min_birth_energy seiner Kapazitaet, findet keine Geburt
    // statt (die Eltern zahlen nichts). Sonst gewinnen winzige Kinder im Sekundentakt.
    double inv_a = invest_of(w, a), inv_b = b != NULL ? invest_of(w, b) : 0.0;
    double offer = inv_a * a->energy + (b != NULL ? inv_b * b->energy : 0.0);
    double need = w->eff.evo_min_birth_energy * w->eff.evo_capacity * g.size / (1.0 - w->eff.evo_birth_overhead + 1e-12);
    if(w->eff.evo_invest_output && offer < need && offer > 0.0){
        // Netz-Investition: der Ausgang bestimmt, wie viel UEBER dem Minimum gegeben wird. Zu wenig wird auf das
        // Minimum fuer ein lebensfaehiges Kind angehoben (hoechstens EVO_INVEST_MAX je Elternteil); "jetzt nicht"
        // sagt der Paarungs-Ausgang. Sonst gaebe es gesunde Agenten, die sich nie fortpflanzen koennen.
        double f = need / offer;
        inv_a = fmin(inv_a * f, EVO_INVEST_MAX);
        if(b != NULL) inv_b = fmin(inv_b * f, EVO_INVEST_MAX);
        offer = inv_a * a->energy + (b != NULL ? inv_b * b->energy : 0.0);
    }
    if(offer < need * (1.0 - 1e-9)) return;
    j->give_a = inv_a * a->energy;
    j->give_b = b != NULL ? inv_b * b->energy : 0.0;
    j->energy = (j->give_a + j->give_b) * (1.0 - w->eff.evo_birth_overhead);
    double ang = urand(rng) * 6.283185307179586;
    double off = 2.0 * evo_radius(w, a);
    j->gen = (b != NULL && b->generation > a->generation ? b->generation : a->generation) + 1;
    j->g = g; j->sigma = sigma;
    j->x = a->pos[0] + cos(ang) * off; j->y = a->pos[1] + sin(ang) * off;
    j->first = first; j->second = second;
    j->viable = true;
}

// Seriell: Platz pruefen und Auftrag anmelden.
static void give_birth(evo_world* w, int ia, int ib, birth_list* jobs){
    int species = w->agents[ia].species;
    if(!room_for(w, species)) return;
    if(jobs->n == jobs->cap){
        int cap = jobs->cap > 0 ? 2 * jobs->cap : 256;
        birth_job* v = realloc(jobs->v, sizeof(birth_job) * (size_t)cap);
        if(v == NULL) return;
        jobs->v = v; jobs->cap = cap;
    }
    birth_job* j = &jobs->v[jobs->n++];
    j->ia = ia; j->ib = ib; j->species = species;
    j->rng = xs_next(&w->rng) | 1ull;
    j->viable = false;
    j->brain = (neural_net){0};
    w->pending[species]++;
}

static void reproduce(evo_world* w){
    int n = w->count;
    // Zustand je Agent: 0 = nicht fruchtbar, 1 = fruchtbar, 2 = hatte in diesem Step schon eine Geburt. Fruchtbarkeit
    // vorab parallel: sie aendert sich in diesem Step nur bei Eltern, und die stehen dann auf 2.
    unsigned char* state = malloc((size_t)(n > 0 ? n : 1));
    #pragma omp parallel for schedule(static)
    for(int i = 0; i < n; i++) state[i] = fertile(w, &w->agents[i]) ? 1 : 0;
    birth_list jobs = {NULL, 0, 0};
    w->pending[0] = w->pending[1] = 0;
    int start = n > 0 ? (int)(urand(&w->rng) * n) : 0;
    for(int k = 0; k < n; k++){
        int i = start + k < n ? start + k : start + k - n;
        if(state[i] != 1) continue;
        evo_agent* a = &w->agents[i];
        if(!a->g.sexual){
            state[i] = 2;
            give_birth(w, i, -1, &jobs);
            continue;
        }
        // Partner: sexuell, gleiche Art, fruchtbar, in Fressreichweite
        int best = -1;
        double best_d = 1e30;
        int cell = scell_of(w, a->pos[0], a->pos[1]);
        int cx = cell % w->sgrid, cy = cell / w->sgrid;
        int ylo, yhi, xlo, xhi;
        int span = reach_cells(w, w->eff.eat_tolerance * (evo_radius(w, a) + w->max_radius) / (2.0 * w->eff.body_radius));
        cell_span(w, cy, span, &ylo, &yhi);
        cell_span(w, cx, span, &xlo, &xhi);
        for(int gy = ylo; gy <= yhi; gy++){
            for(int gx = xlo; gx <= xhi; gx++){
                int c2 = a->species * w->sgrid * w->sgrid + scell_wrap(w, gy) * w->sgrid + scell_wrap(w, gx);
                for(int q = w->cell_start[c2]; q < w->cell_start[c2 + 1]; q++){
                    int o = w->cell_items[q];
                    if(o == i || o >= n || state[o] != 1) continue;
                    evo_agent* b = &w->agents[o];
                    if(b->species != a->species || !b->g.sexual) continue;
                    if(!mates_accept(&a->g, &b->g)) continue;   // Partnerwahl: beide muessen das Aussehen akzeptieren
                    double dx = wrap_delta(w, b->pos[0] - a->pos[0]), dy = wrap_delta(w, b->pos[1] - a->pos[1]);
                    double d = sqrt(dx * dx + dy * dy);
                    if(d <= mate_distance(w, a, b) && d < best_d){ best = o; best_d = d; }
                }
            }
        }
        if(best >= 0){
            state[i] = state[best] = 2;
            give_birth(w, i, best, &jobs);
        }
    }
    free(state);
    // Kindernetze parallel bauen (lesen nur die Elternnetze, die sich hier nicht aendern)
    #pragma omp parallel for schedule(dynamic, 8)
    for(int k = 0; k < jobs.n; k++){
        plan_birth(w, &jobs.v[k]);
        if(jobs.v[k].viable) build_child_brain(w, &jobs.v[k]);
    }
    // seriell einsetzen: Formmutation (nn_reshape nutzt rand()), Platz, Kennung
    for(int k = 0; k < jobs.n; k++){
        birth_job* j = &jobs.v[k];
        w->pending[j->species]--;
        if(!j->viable){ j->first = -1; continue; }
        evo_agent* a = &w->agents[j->ia];
        a->energy -= j->give_a;
        a->since_birth_given = 0;
        a->children++;
        if(j->ib >= 0){
            evo_agent* b = &w->agents[j->ib];
            b->energy -= j->give_b;
            b->since_birth_given = 0;
            b->children++;
        }
        w->last_birth[j->species] = w->step;
        mutate_arch_evo(w, &j->brain, &j->g, j->species);
        evo_agent* child = spawn_net(w, j->species, &j->g, &j->brain, true, j->x, j->y, j->energy, j->gen);
        j->first = child != NULL ? (int)(child - w->agents) : -1;   // ab hier: Platz des Kinds
        if(child != NULL){
            // Abstammung: Kind traegt die Linien beider Eltern (lin = erster, lin2 = Partner; ungeschlechtlich -1)
            child->lin = a->lin;
            child->lin2 = j->ib >= 0 ? w->agents[j->ib].lin : -1;
            child->lin_track = a->lin_track || (j->ib >= 0 && w->agents[j->ib].lin_track);
            a->mate_pending = false;
            if(j->ib >= 0) w->agents[j->ib].mate_pending = false;
            w->st[j->species].births++;
            if(j->gen > w->st[j->species].max_generation) w->st[j->species].max_generation = j->gen;
        }
    }
    // j->brain haelt jetzt das alte Netz des Platzes
    #pragma omp parallel for schedule(dynamic, 8)
    for(int k = 0; k < jobs.n; k++){
        if(jobs.v[k].first >= 0){
            birth_job* j = &jobs.v[k];
            evo_agent* child = &w->agents[j->first];
            spawn_finish(child);
            inherit_gru_state(child, &w->agents[j->ia], j->ib >= 0 ? &w->agents[j->ib] : NULL, j->sigma, &j->rng);
        }
        nn_free(&jobs.v[k].brain);
    }
    free(jobs.v);
}

// ===== Fressen =====

static void graze_take(evo_world* w, evo_agent* a, int k, double used){
    w->grass[k] -= used;
    a->energy += used * w->eff.evo_graze_efficiency;
    const evo_grass_cfg* gc = &w->gq[w->cell_q[k]];
    if(gc->grass_max > 1e-12) w->zshift[k] += gc->shift * used / gc->grass_max;
}

static void graze(evo_world* w){
    const sim_config* c = &w->eff;
    int G = w->grid;
    double cell = c->border_length / G;
    for(int i = 0; i < w->count; i++){
        evo_agent* a = &w->agents[i];
        if(!a->alive || a->species != EVO_PREY) continue;
        double radius = evo_radius(w, a);
        double dx = wrap_delta(w, a->pos[0] - a->graze_pos[0]);
        double dy = wrap_delta(w, a->pos[1] - a->graze_pos[1]);
        double reach = radius + a->graze_radius;
        if(a->graze_cell >= 0 && dx * dx + dy * dy < reach * reach) a->graze_steps++;
        else {
            a->graze_cell = cell_of(w, a->pos[0], a->pos[1]);
            a->graze_pos[0] = a->pos[0]; a->graze_pos[1] = a->pos[1];
            a->graze_radius = radius;
            a->graze_steps = 0;
        }
        if(a->graze_steps < (int)floor(c->evo_graze_dwell * w->easy + 0.5)) continue;   // im leichten Start aus
        double room = evo_capacity(w, a) - a->energy;
        if(room <= 0.0 || c->evo_graze_efficiency <= 0.0) continue;
        double eat = c->evo_graze_rate * a->g.size;
        if(c->evo_graze_move_penalty > 0.0){
            // wer rennt, frisst weniger. Im leichten Start gilt die Regel nicht (Zufallsnetze rennen immer) und
            // waechst im Uebergang mit den Kosten auf volle Staerke.
            double v = sqrt(a->vel[0] * a->vel[0] + a->vel[1] * a->vel[1]) / evo_top_speed(w, a);
            double f = 1.0 - c->evo_graze_move_penalty * w->easy * v;
            eat *= f > 0.0 ? f : 0.0;
        }
        if(eat * c->evo_graze_efficiency > room) eat = room / c->evo_graze_efficiency;
        if(eat <= 0.0) continue;
        int x0, x1, y0, y1;
        graze_bounds(a->pos[0], radius, cell, G, c->evo_wrap, &x0, &x1);
        graze_bounds(a->pos[1], radius, cell, G, c->evo_wrap, &y0, &y1);
        if(x0 == x1 && y0 == y1){
            int k = cell_of(w, a->pos[0], a->pos[1]);
            double used = fmin(eat, w->grass[k]);
            if(used > 0.0) graze_take(w, a, k, used);
            continue;
        }
        double available = 0.0;
        for(int y = y0; y <= y1; y++) for(int x = x0; x <= x1; x++){
            int cx = pmod(x, G), cy = pmod(y, G);
            int k = cy * G + cx;
            if(w->grass[k] > 0.0 && graze_covers(w, a, cx, cy, cell, radius))
                available += w->grass[k];
        }
        if(available <= 0.0) continue;
        double fraction = eat < available ? eat / available : 1.0;
        for(int y = y0; y <= y1; y++) for(int x = x0; x <= x1; x++){
            int cx = pmod(x, G), cy = pmod(y, G);
            int k = cy * G + cx;
            if(w->grass[k] <= 0.0 || !graze_covers(w, a, cx, cy, cell, radius)) continue;
            double used = fraction * w->grass[k];
            graze_take(w, a, k, used);
        }
    }
}

// Naechste fressbare, lebende Prey in Reichweite von Hunter h (-1 = keine). Liest nur.
static int find_prey(const evo_world* w, const evo_agent* h){
    const sim_config* c = &w->eff;
    int best = -1;
    double best_d = 1e30;
    int cell = scell_of(w, h->pos[0], h->pos[1]);
    int cx = cell % w->sgrid, cy = cell / w->sgrid;
    int ylo, yhi, xlo, xhi;
    int span = reach_cells(w, c->eat_tolerance * (evo_radius(w, h) + w->max_radius) / (2.0 * c->body_radius));
    cell_span(w, cy, span, &ylo, &yhi);
    cell_span(w, cx, span, &xlo, &xhi);
    for(int gy = ylo; gy <= yhi; gy++){
        for(int gx = xlo; gx <= xhi; gx++){
            int c2 = EVO_PREY * w->sgrid * w->sgrid + scell_wrap(w, gy) * w->sgrid + scell_wrap(w, gx);
            for(int q = w->cell_start[c2]; q < w->cell_start[c2 + 1]; q++){
                int o = w->cell_items[q];
                const evo_agent* p = &w->agents[o];
                if(!p->alive || p->species != EVO_PREY) continue;
                if(c->evo_predation_size_ratio > 0.0 && evo_mass(p) > c->evo_predation_size_ratio * evo_mass(h)) continue;
                double dx = wrap_delta(w, p->pos[0] - h->pos[0]), dy = wrap_delta(w, p->pos[1] - h->pos[1]);
                double d = sqrt(dx * dx + dy * dy);
                if(d <= mate_distance(w, h, p) && d < best_d){ best = o; best_d = d; }
            }
        }
    }
    return best;
}

// Hunter fressen in zufaelliger Reihenfolge. Die Suche laeuft vorab parallel (ohne die Tode dieses Steps); seriell
// in der Reihenfolge frisst jeder seine Beute, und nur wenn ein anderer sie schon gefressen hat, sucht er neu.
// Gleiches Ergebnis wie die rein serielle Suche: lebt die vorab gefundene Beute noch, ist sie auch jetzt die naechste.
static void hunt(evo_world* w){
    const sim_config* c = &w->eff;
    int n = w->count;
    int start = n > 0 ? (int)(urand(&w->rng) * n) : 0;
    if(w->alive_n[EVO_HUNTER] == 0 || w->alive_n[EVO_PREY] == 0) return;
    int* best = malloc(sizeof(int) * (size_t)n);
    #pragma omp parallel for schedule(dynamic, 64)
    for(int i = 0; i < n; i++){
        const evo_agent* h = &w->agents[i];
        best[i] = h->alive && h->species == EVO_HUNTER ? find_prey(w, h) : -1;
    }
    for(int k = 0; k < n; k++){
        int i = start + k < n ? start + k : start + k - n;
        if(best[i] < 0) continue;
        evo_agent* h = &w->agents[i];
        int b = w->agents[best[i]].alive ? best[i] : find_prey(w, h);
        if(b < 0) continue;
        evo_agent* p = &w->agents[b];
        double gain = c->evo_catch_efficiency * (p->energy + c->evo_body_value * evo_mass(p));
        double cap = evo_capacity(w, h);
        if(h->pump_size <= 0.0 || h->energy < cap)
            h->energy = h->energy + gain > cap ? cap : h->energy + gain;
        kill(w, p, 0);
    }
    free(best);
}

// ===== Zuwanderung =====

#define EVO_MIGRATION_BALANCE_STEP 0.01

static void shift_migration_balance(evo_world* w, int underdog){
    double share[8], total = 0.0;
    for(int k = 0; k < 8; k++){
        double u = urand(&w->rng);
        if(u < 1e-12) u = 1e-12;
        share[k] = -log(u);
        total += share[k];
    }
    double direction_prey = underdog == EVO_PREY ? 1.0 : -1.0;
    sim_config* c = &w->cfg;
    for(int k = 0; k < 8; k++) share[k] = EVO_MIGRATION_BALANCE_STEP * share[k] / total;
    c->evo_graze_efficiency = fmax(0.0, c->evo_graze_efficiency + direction_prey * share[0] * w->migration_scale[0]);
    c->evo_catch_efficiency = fmax(0.0, c->evo_catch_efficiency - direction_prey * share[1] * w->migration_scale[1]);
    c->max_speed_prey = fmax(1.0, c->max_speed_prey + direction_prey * share[2] * w->migration_scale[2]);
    c->max_speed_hunter = fmax(1.0, c->max_speed_hunter - direction_prey * share[3] * w->migration_scale[3]);
    c->prey_agility = clampd(c->prey_agility + direction_prey * share[4], 0.01, 1.0);
    c->hunter_agility = clampd(c->hunter_agility - direction_prey * share[5], 0.01, 1.0);
    c->evo_predation_size_ratio = fmax(0.0, c->evo_predation_size_ratio - direction_prey * share[6]);
    w->immigrant_energy[underdog] = fmin(1.0, w->immigrant_energy[underdog] + share[7]);
}

static void immigrate(evo_world* w){
    for(int s = 0; s < 2; s++){
        int min = s == EVO_HUNTER ? w->eff.evo_min_hunters : w->eff.evo_min_prey;
        int alive = alive_count(w, s);
        while(alive < min){
            if(w->quarter_index >= 0 && w->alive_n[0] + w->alive_n[1] >= w->max_agents) break;
            double L = w->eff.border_length;
            // Kopie eines Lebenden (mutiert), sonst zufaellig. Hatte die Art eine ganze Epoche lang keine Geburt,
            // sind die Lebenden offenbar unfruchtbar (z. B. Netze, die zu wenig investieren): dann kommen frische
            // Zufalls-Agenten, sonst kopiert die Zuwanderung die Unfruchtbarkeit immer weiter.
            int pick = -1, seen = 0;
            bool sterile = w->step - w->last_birth[s] > (long long)w->eff.evo_epoch_steps;
            for(int i = 0; i < w->count && !sterile; i++){
                if(w->agents[i].alive && w->agents[i].species == s && urand(&w->rng) * (double)(++seen) < 1.0) pick = i;
            }
            evo_genome g;
            neural_net brain = {0};
            nn_layout shape = {0};
            int gen = 0;
            if(pick >= 0){
                g = w->agents[pick].g;
                shape = w->agents[pick].born.L;
            } else {
                g = default_genome(w, s, &w->rng);
                shape.input = g.inputs;
                shape.hidden = w->eff.nn_hidden;
                shape.layers = w->eff.nn_layers;
                shape.memory = w->eff.nn_memory;
                shape.output = species_output_count(&w->eff, s);
            }
            double source_sigma = g.mutation;
            double dim_sigma[3];
            double rate_mut = w->eff.evo_gene_rates ? w->eff.evo_rate_mutation : -1.0;
            mutate_immigrant_r(&g, source_sigma, gm_hebb_mut(w, &g), &w->rng, w->eff.evo_genetic_mutation, rate_mut);
            for(int k = 0; k < 3; k++) dim_sigma[k] = rate_mut >= 0.0 ? source_sigma * g.rate[EVO_RATE_HIDDEN + k] : source_sigma;
            immigrant_shape_r(&shape, &g.inputs, source_sigma, dim_sigma, &w->rng);
            limit_prey_shape(&w->eff, s, g.size, &shape);
            g.inputs = shape.input;
            if(pick >= 0){
                copy_brain(&brain, &w->agents[pick].born);
                mutate_brain_evo(w, &brain, &g, g.mutation, &shape);
                gen = w->agents[pick].generation;
            }
            int other = s == EVO_HUNTER ? EVO_PREY : EVO_HUNTER;
            int underdog = alive_count(w, s) <= alive_count(w, other) ? s : other;
            double migrant_energy = w->cfg.evo_migration_balance ? w->immigrant_energy[s] : w->eff.evo_immigrant_energy;
            evo_agent* a = spawn(w, s, &g, pick >= 0 ? &brain : NULL, urand(&w->rng) * L, urand(&w->rng) * L,
                                 migrant_energy * w->eff.evo_capacity * g.size, gen);
            nn_free(&brain);
            if(a == NULL) break;
            a->lin2 = -1;
            a->lin = pick >= 0 ? w->agents[pick].lin : -1;   // Kopie eines Lebenden erbt dessen Linie, frische Zufallsagenten keine
            a->lin_track = pick >= 0 && w->agents[pick].lin_track;
            if(pick < 0 && (shape.hidden != a->born.L.hidden || shape.layers != a->born.L.layers
                             || shape.memory != a->born.L.memory)){
                reshape_immigrant(w, &a->born, &g, &shape);
                ensure_output_connections(w, &a->born);
                spawn_finish(a);
            }
            w->st[s].immigrants++;
            if(w->cfg.evo_migration_balance) shift_migration_balance(w, underdog);
            if(w->eff.evo_world_drift || w->eff.evo_world_drift_all) drift_world(w, w->eff.evo_drift_strength);
            alive++;
        }
    }
}

// ===== Hebb-Lernen =====
// Jede vorhandene Verbindung aendert sich je Step um rate * (A*pre*post + B*pre + C*post + D), begrenzt auf
// +-evo_hebb_clip. pre = Aktivitaet des sendenden, post = des empfangenden Neurons. Fehlende Verbindungen (0)
// bleiben fehlend. Das Gelernte gilt nur fuer dieses Leben (Kinder erben born).

// Eine Gewichtszeile mit festem post (alle Verbindungen in ein Neuron): dw = rate*(A*pre*post + B*pre + C*post + D)
// = a1*pre + a0. Ohne Verzweigung geschrieben, damit der Compiler 4 (AVX2) Gewichte auf einmal rechnet;
// fehlende Verbindungen (0) bleiben 0, eine Verbindung wird nie genau 0 (sonst waere sie geloescht).
static inline void hebb_row(float* restrict wgt, const float* restrict pre, int n, double post, const double* r,
                            double rate, double clip_d){
    float a1 = (float)(rate * (r[0] * post + r[1]));
    float a0 = (float)(rate * (r[2] * post + r[3]));
    float clip = (float)clip_d;
    #pragma omp simd
    for(int i = 0; i < n; i++){
        float w0 = wgt[i];
        float v = w0 + (a1 * pre[i] + a0);
        v = v > clip ? clip : v;
        v = v < -clip ? -clip : v;
        v = v != 0.0f ? v : 1e-9f;
        wgt[i] = w0 != 0.0f ? v : 0.0f;
    }
}

static void hebb_update(neural_net_f* net, const evo_genome* g, double clip, const float* in, const float* h_prev, const float* act){
    const nn_layout* L = &net->L;
    int I = L->input, H = L->hidden, LY = L->layers, M = L->memory, O = L->output;
    const float* enc = act;
    const float* gate[3] = {enc + LY * H, enc + LY * H + M, enc + LY * H + 2 * M};   // z, r, n
    const float* hn = enc + LY * H + 4 * M;
    const float* out = hn + M;
    const float* x = enc + (LY - 1) * H;
    double rate = g->hebb_rate;
    const double* r = g->hebb;
    for(int k = 0; k < H; k++) hebb_row(&NN_W_IN(L, net, k, 0), in, I, enc[k], r, rate, clip);
    for(int l = 1; l < LY; l++){
        const float* below = enc + (l - 1) * H;
        const float* here = enc + l * H;
        for(int k = 0; k < H; k++){
            double post = here[k] - below[k];   // Beitrag dieser residualen Schicht
            hebb_row(&NN_W_H(L, net, l - 1, k, 0), below, H, post, r, rate, clip);
        }
    }
    for(int gi = 0; gi < 3; gi++){
        for(int m = 0; m < M; m++){
            double post = gate[gi][m];
            hebb_row(&NN_GRU_W(L, net, gi, m, 0), x, H, post, r, rate, clip);
            hebb_row(&NN_GRU_U(L, net, gi, m, 0), h_prev, M, post, r, rate, clip);
        }
    }
    for(int o = 0; o < O; o++) hebb_row(&NN_W_OUT(L, net, o, 0), hn, M, out[o], r, rate, clip);
}

static float* act_buffer(size_t n){
    static _Thread_local float* buf = NULL;
    static _Thread_local size_t cap = 0;
    if(cap < n){
        free(buf);
        buf = malloc(sizeof(float) * n);
        cap = n;
    }
    return buf;
}

// ===== Ein Step =====

void evo_step(evo_world* w){
    if(w->is_composite){
        for(int q = 0; q < 4; q++){
            evo_world* c = w->quarter_worlds[q];
            srand((unsigned)xs_next(&c->serial_rng));
            evo_step(c);
        }
        composite_metrics(w);
        if(w->step % EVO_HIST_EVERY == 0){
            if(w->hist_count == EVO_HIST_MAX){
                for(int s = 0; s < 2; s++) memmove(w->hist_pop[s], w->hist_pop[s] + 1, sizeof(float) * (EVO_HIST_MAX - 1));
                w->hist_count--;
            }
            for(int s = 0; s < 2; s++) w->hist_pop[s][w->hist_count] = (float)w->alive_n[s];
            w->hist_count++;
        }
        return;
    }
    if(w->cfg.evo_migration_balance && !w->migration_balance_on) capture_migration_scale(w);
    w->migration_balance_on = w->cfg.evo_migration_balance;
    const sim_config* c = &w->eff;
    w->step++;
    build_grid(w);
    build_grass_sat(w);
    refresh_grass_cfg(w);
    #pragma omp parallel for schedule(static)
    for(int i = 0; i < w->count; i++){
        evo_agent* a = &w->agents[i];
        if(a->alive) limit_velocity(a->vel, evo_available_speed(w, a));
    }
    double cf = cost_factor(w);
    // Gedraenge: Kosten steigen mit der Auslastung der eigenen Art (weiche Grenze vor dem harten Deckel)
    double crowd[2] = {1.0, 1.0};
    if(c->evo_crowding > 0.0){
        double cap[2] = {c->evo_hunter_share * w->max_agents, 0.9 * w->max_agents};
        for(int s = 0; s < 2; s++){
            double u = cap[s] > 0.0 ? (double)w->st[s].alive / cap[s] : 0.0;
            crowd[s] = 1.0 + c->evo_crowding * w->easy * u * u;   // im leichten Start aus, waechst im Uebergang
        }
    }

    // Sinne + Netz
    #pragma omp parallel for schedule(dynamic, 16)
    for(int i = 0; i < w->count; i++){
        evo_agent* a = &w->agents[i];
        if(!a->alive) continue;
        float* in = w->inputs + (size_t)i * EVO_INPUT;
        int ranges[6];
        int nr = sense(w, i, in, a->brain.L.input, ranges);
        const nn_layout* L = &a->brain.L;
        float* act = act_buffer((size_t)nn_step_stride(L));
        nn_f_step_activations_ranges(&a->brain, in, a->h, act, ranges, nr);
        const float* hn = act + L->layers * L->hidden + 4 * L->memory;
        float* out = act + L->layers * L->hidden + 5 * L->memory;
        // Ausgang 2 rechnet nn_step linear (Critic-Wert im RL-Modus); hier ist er Paarungsbereitschaft oder
        // Investition und wird wie die Bewegung auf -1..1 begrenzt, bevor Hebb-Lernen ihn sieht
        if(L->output > 2) out[2] = tanhf(out[2]);
        int mi = evo_mate_index(c), ii = evo_invest_index(c);
        int pi = evo_pump_index(c, a->species);
        memcpy(a->h_next, hn, sizeof(float) * (size_t)L->memory);
        a->wish[0] = out[0] + c->evo_action_noise * grand(&a->rng);
        a->wish[1] = out[1] + c->evo_action_noise * grand(&a->rng);
        a->mate_previous = a->mate;
        a->mate = mi >= 0 && mi < L->output
            ? 0.5 * (clampd(tanh(out[mi] * EVO_MATE_OUTPUT_GAIN) + c->evo_action_noise * grand(&a->rng), -1.0, 1.0) + 1.0)
            : 1.0;
        if(mi >= 0 && a->mate_previous <= 0.1 && a->mate >= 0.9) a->mate_pending = true;
        if(ii >= 0 && ii < L->output){
            double v = clampd(out[ii] + c->evo_action_noise * grand(&a->rng), -1.0, 1.0);
            a->invest_net = EVO_INVEST_MIN + (EVO_INVEST_MAX - EVO_INVEST_MIN) * 0.5 * (v + 1.0);
        }
        if(pi >= 0 && pi < L->output) a->pump_next = pump_mass(out[pi]);
        if(a->g.hebb_rate > 0.0) hebb_update(&a->brain, &a->g, gm_hebb_clip(w, &a->g), in, a->h, act);
        float* t = a->h; a->h = a->h_next; a->h_next = t;
    }

    // Nach allen Sinnen aktualisieren, damit parallele Nachbarn dieselbe vorherige Groesse sehen.
    if(c->evo_hunter_pumping) w->max_radius = c->body_radius * sqrt(EVO_SIZE_MAX);
    // Bewegung + Kosten
    #pragma omp parallel for schedule(static)
    for(int i = 0; i < w->count; i++){
        evo_agent* a = &w->agents[i];
        if(!a->alive) continue;
        if(a->pump_size > 0.0){
            a->pump_size = a->pump_next;
            a->log_size = log(a->pump_size);
        }
        double full_speed = evo_top_speed(w, a);
        double top = full_speed * energy_fraction(a->energy, evo_capacity(w, a));
        double wx = a->wish[0], wy = a->wish[1];
        double r = evo_radius(w, a);
        if(!c->evo_wrap && (a->wall_rebound[0] || a->wall_rebound[1])){
            // Nach einem Aufprall zuerst Abstand gewinnen, auch wenn das Netz weiter zur Wand steuert.
            double clearance = fmin(0.5 * evo_sight(w, a), 0.25 * c->border_length);
            for(int axis = 0; axis < 2; axis++){
                int dir = a->wall_rebound[axis];
                if(dir != 0 && (dir > 0 ? a->pos[axis] >= r + clearance : a->pos[axis] <= c->border_length - r - clearance)){
                    a->wall_rebound[axis] = 0;
                } else if(dir != 0){
                    double* wish = axis == 0 ? &wx : &wy;
                    *wish = dir * fmax(fabs(*wish), 0.05);
                }
            }
        } else if(c->evo_wrap){
            a->wall_rebound[0] = a->wall_rebound[1] = 0;
        }
        double wl = sqrt(wx * wx + wy * wy);
        if(wl > 1.0){ wx /= wl; wy /= wl; }
        double dvx = wx * top - a->vel[0], dvy = wy * top - a->vel[1];
        double dv = sqrt(dvx * dvx + dvy * dvy);
        double max_dv = evo_agility(w, a) * full_speed;
        if(dv > max_dv){ dvx *= max_dv / dv; dvy *= max_dv / dv; dv = max_dv; }
        a->vel[0] += dvx;
        a->vel[1] += dvy;
        for(int axis = 0; axis < 2; axis++){
            double p = a->pos[axis] + a->vel[axis] * c->dt;
            if(c->evo_wrap){
                a->pos[axis] = p - c->border_length * floor(p / c->border_length);   // ueber den Rand auf die andere Seite
                continue;
            }
            if(p < r || p > c->border_length - r){
                double span = c->border_length - 2.0 * r;
                if(span > 0.0){
                    double folded = fmod(p - r, 2.0 * span);
                    if(folded < 0.0) folded += 2.0 * span;
                    if(folded > span){
                        p = r + 2.0 * span - folded;
                        a->vel[axis] = -a->vel[axis];
                    } else {
                        p = r + folded;
                    }
                    a->wall_rebound[axis] = a->vel[axis] > 0.0 ? 1 : -1;
                } else {
                    p = 0.5 * c->border_length;
                    a->vel[axis] = 0.0;
                }
            }
            a->pos[axis] = p;
        }
        double m = evo_mass(a);
        double vref = base_speed(w, a->species);
        double v2 = (a->vel[0] * a->vel[0] + a->vel[1] * a->vel[1]) / (vref * vref);
        double cost = c->evo_cost_base * pow(m, 0.75)
                    + c->evo_cost_move * m * v2
                    + c->evo_cost_turn * m * dv / vref
                    + c->evo_cost_sight * a->g.sight * a->g.sight
                    + c->evo_cost_neuron * (double)brain_neurons(a)
                    + c->evo_cost_synapse * (double)a->synapses;
        a->energy -= cf * crowd[a->species] * cost;
        a->age++;
        if(c->evo_hunger_aging > 0.0){
            // Hunger laesst schneller altern
            double hunger = 1.0 - a->energy / evo_capacity(w, a);
            a->age_debt += c->evo_hunger_aging * w->easy * (hunger > 0.0 ? hunger : 0.0);   // im leichten Start aus
            while(a->age_debt >= 1.0){ a->age++; a->age_debt -= 1.0; }
        }
        a->since_birth_given++;
    }

    int deaths[2] = {0, 0};
    long long before[2] = {w->st[0].deaths_eaten + w->st[0].deaths_starved + w->st[0].deaths_age,
                           w->st[1].deaths_eaten + w->st[1].deaths_starved + w->st[1].deaths_age};
    // Eine neu eingeschaltete oder abgesenkte LIVE-Grenze gilt bereits vor dem Fressen.
    if(c->evo_grass_cap && c->evo_graze_efficiency > 0.0 &&
       w->grass_total > c->evo_grass_cap_share * (double)w->max_agents * c->evo_capacity / c->evo_graze_efficiency)
        cap_grass(w);
    graze(w);
    hunt(w);

    // Tod durch Hunger oder Alter
    for(int i = 0; i < w->count; i++){
        evo_agent* a = &w->agents[i];
        if(!a->alive) continue;
        if(a->energy <= 0.0) kill(w, a, 1);
        else if(a->age > c->evo_max_age) kill(w, a, 2);
    }
    for(int s = 0; s < 2; s++){
        deaths[s] = (int)(w->st[s].deaths_eaten + w->st[s].deaths_starved + w->st[s].deaths_age - before[s]);
    }

    reproduce(w);
    immigrate(w);
    trim_count(w);
    #pragma omp parallel for schedule(static)
    for(int i = 0; i < w->count; i++){
        evo_agent* a = &w->agents[i];
        if(a->alive) limit_velocity(a->vel, evo_available_speed(w, a));
    }

    // Bei aktivierter Gesamtgrenze auch die Ertragskraft der Zellen begrenzen:
    // sonst fuellt die Aussaat aus der ungekuerzten Fruchtbarkeit den Vorrat sofort wieder auf.
    double gf = grass_factor(w);
    int cells = w->grid * w->grid;
    double grass_scale = 1.0;
    if(c->evo_grass_cap && c->evo_graze_efficiency > 0.0){
        double natural_total = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:natural_total)
        for(int k = 0; k < cells; k++)
            natural_total += w->fertility[k] * w->gq[w->cell_q[k]].grass_max;
        double limit = c->evo_grass_cap_share * (double)w->max_agents * c->evo_capacity / c->evo_graze_efficiency;
        if(natural_total > limit) grass_scale = limit / natural_total;
    }
    // Gras waechst (logistisch + Aussaat), alle 25 Steps wandert das Rauschen
    #pragma omp parallel for schedule(static)
    for(int k = 0; k < cells; k++){
        const evo_grass_cfg* gc = &w->gq[w->cell_q[k]];
        double cap = w->fertility[k] * gc->grass_max * grass_scale;
        if(cap <= 0.0){ w->grass[k] = 0.0; continue; }
        double g = grass_scale < 1.0 ? fmin(w->grass[k], cap) : w->grass[k];
        g += gf * (gc->growth * g * (1.0 - g / cap) + gc->seed * cap);
        w->grass[k] = g > cap ? cap : g;
    }
    if(w->step % 25 == 0){
        diffuse_shift(w);
        recompute_fertility(w);
    }
    cap_grass(w);

    // Ueberlebensdauer (Lebens-Steps / Todesfaelle)
    double alpha = 1.0 / (double)(c->evo_survival_window > 1 ? c->evo_survival_window : 1);
    for(int s = 0; s < 2; s++){
        int alive = alive_count(w, s);
        w->st[s].alive = alive;
        if(w->phase == EVO_PHASE_BASELINE){
            w->st[s].base_exposure += alive;
            w->st[s].base_deaths += deaths[s];
        }
        w->st[s].ema_exposure = w->st[s].ema_exposure * (1.0 - alpha) + alive;
        w->st[s].ema_deaths = w->st[s].ema_deaths * (1.0 - alpha) + deaths[s];
    }
    update_phase(w);
    update_stagnation(w);

    if(w->step % EVO_HIST_EVERY == 0){
        if(w->hist_count == EVO_HIST_MAX){
            for(int s = 0; s < 2; s++) memmove(w->hist_pop[s], w->hist_pop[s] + 1, sizeof(float) * (EVO_HIST_MAX - 1));
            w->hist_count--;
        }
        for(int s = 0; s < 2; s++) w->hist_pop[s][w->hist_count] = (float)w->st[s].alive;
        w->hist_count++;
    }
}

// ===== Epochen, Statistik, Log =====

void evo_epoch_begin(evo_world* w, int epoch){
    if(w->is_composite){
        for(int k = 0; k < w->cfg.auto_count; k++){
            const cfg_automation* au = &w->cfg.autos[k];
            const cfg_param* p = cfg_param_find(au->key);
            if(!cfg_automatable(p) || au->bypass) continue;
            if(w->cfg.evo_migration_balance && migration_balance_controls_parameter(au->key)) continue;
            double v = clampd(cfg_automation_value(au, w->auto_start[k], epoch), p->min, p->max);
            cfg_set(&w->cfg, p, p->type == CFG_T_INT ? floor(v + 0.5) : v);
        }
        w->eff = w->cfg;
        for(int q = 0; q < 4; q++){
            evo_world* c = w->quarter_worlds[q];
            c->cfg.evo_min_hunters = quarter_share(w->cfg.evo_min_hunters, q);
            c->cfg.evo_min_prey = quarter_share(w->cfg.evo_min_prey, q);
            evo_epoch_begin(c, epoch);
        }
        composite_metrics(w);
        return;
    }
    for(int k = 0; k < w->cfg.auto_count; k++){
        const cfg_automation* au = &w->cfg.autos[k];
        const cfg_param* p = cfg_param_find(au->key);
        if(!cfg_automatable(p) || au->bypass) continue;
        if(w->cfg.evo_migration_balance && migration_balance_controls_parameter(au->key)) continue;
        double v = clampd(cfg_automation_value(au, w->auto_start[k], epoch), p->min, p->max);
        cfg_set(&w->cfg, p, p->type == CFG_T_INT ? floor(v + 0.5) : v);
    }
    refresh_drift(w);
    if(!w->cfg.evo_migration_balance){
        w->immigrant_energy[EVO_HUNTER] = w->eff.evo_immigrant_energy;
        w->immigrant_energy[EVO_PREY] = w->eff.evo_immigrant_energy;
    }
    if(w->eff.evo_reset_epochs && epoch > 1){
        w->noise_seed += 1.0;
        reset_grass(w);
        double L = w->eff.border_length;
        for(int i = 0; i < w->count; i++){
            evo_agent* a = &w->agents[i];
            if(!a->alive) continue;
            a->pos[0] = urand(&w->rng) * L;
            a->pos[1] = urand(&w->rng) * L;
            a->vel[0] = a->vel[1] = 0.0;
            a->wall_rebound[0] = a->wall_rebound[1] = 0;
            a->energy = w->eff.evo_start_energy * evo_capacity(w, a);
            ensure_h(a);
        }
    }
    recompute_fertility(w);   // Rausch-Parameter koennen sich geaendert haben
}

void evo_update_stats(evo_world* w){
    if(w->is_composite){
        for(int q = 0; q < 4; q++) evo_update_stats(w->quarter_worlds[q]);
        composite_metrics(w);
        for(int s = 0; s < 2; s++){
            evo_species_stats* st = &w->st[s];
            memset(st->mean, 0, sizeof(st->mean));
            st->mean_hidden = st->mean_memory = st->mean_layers = st->mean_energy = st->mean_age = 0.0;
            st->mean_density = st->mean_speed = st->mate_share = st->mean_invest_net = 0.0;
            for(int q = 0; q < 4; q++){
                const evo_species_stats* cs = &w->quarter_worlds[q]->st[s];
                double f = st->alive > 0 ? (double)cs->alive / st->alive : 0.0;
                for(int k = 0; k < EVO_GENES; k++) st->mean[k] += cs->mean[k] * f;
                st->mean_hidden += cs->mean_hidden * f; st->mean_memory += cs->mean_memory * f;
                st->mean_layers += cs->mean_layers * f; st->mean_energy += cs->mean_energy * f;
                st->mean_age += cs->mean_age * f; st->mean_density += cs->mean_density * f;
                st->mean_speed += cs->mean_speed * f; st->mate_share += cs->mate_share * f;
                st->mean_invest_net += cs->mean_invest_net * f;
            }
        }
        evo_prepare_view(w);
        return;
    }
    for(int s = 0; s < 2; s++){
        evo_species_stats* st = &w->st[s];
        double sum[EVO_GENES] = {0};
        double hid = 0, mem = 0, lay = 0, en = 0, age = 0, dens = 0, spd = 0, mate = 0, inv = 0;
        for(int q = 0; q < 4; q++) st->alive_q[q] = 0;
        int n = 0;
        for(int i = 0; i < w->count; i++){
            const evo_agent* a = &w->agents[i];
            if(!a->alive || a->species != s) continue;
            double v[EVO_GENES];
            genome_values(&a->g, v);
            for(int k = 0; k < EVO_GENES; k++) sum[k] += v[k];
            int nw = count_weights(&a->born.L);
            dens += nw > 0 ? (double)a->synapses / (double)nw : 0.0;
            hid += a->born.L.hidden; mem += a->born.L.memory; lay += a->born.L.layers;
            en += a->energy / evo_capacity(w, a);
            age += (double)a->age;
            spd += sqrt(a->vel[0] * a->vel[0] + a->vel[1] * a->vel[1]) / evo_top_speed(w, a);
            mate += a->mate > 0.0 ? 1.0 : 0.0;
            inv += a->invest_net;
            st->alive_q[w->cell_q[cell_of(w, a->pos[0], a->pos[1])]]++;
            n++;
        }
        st->alive = n;
        for(int k = 0; k < EVO_GENES; k++) st->mean[k] = n > 0 ? sum[k] / n : 0.0;
        st->mean_density = n > 0 ? dens / n : 0.0;
        st->mean_hidden = n > 0 ? hid / n : 0.0;
        st->mean_memory = n > 0 ? mem / n : 0.0;
        st->mean_layers = n > 0 ? lay / n : 0.0;
        st->mean_energy = n > 0 ? en / n : 0.0;
        st->mean_age = n > 0 ? age / n : 0.0;
        st->mean_speed = n > 0 ? spd / n : 0.0;
        st->mate_share = n > 0 ? mate / n : 0.0;
        st->mean_invest_net = n > 0 ? inv / n : 0.0;
    }
}


void evo_open_log(evo_world* w, const char* root_dir, unsigned seed){
    time_t now = time(NULL);
    char stamp[32];
    strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", localtime(&now));
    _mkdir(root_dir);
    snprintf(w->session_dir, sizeof(w->session_dir), "%s/evo_%s", root_dir, stamp);
    for(int n = 2; _mkdir(w->session_dir) != 0 && n <= 9; n++) snprintf(w->session_dir, sizeof(w->session_dir), "%s/evo_%s_%d", root_dir, stamp, n);
    char path[600];
    snprintf(path, sizeof(path), "%s/session_config.cfg", w->session_dir);
    cfg_save_file(&w->cfg, path);
    snprintf(path, sizeof(path), "%s/evo_log.csv", w->session_dir);
    w->log = fopen(path, "w");
    if(w->log == NULL){
        w->session_dir[0] = '\0';
        return;
    }
    fprintf(w->log, "epoch,step,seconds,seed,phase,easy,grass_total");
    for(int s = 0; s < 2; s++){
        const char* p = s == EVO_HUNTER ? "hunter" : "prey";
        fprintf(w->log, ",%s_alive,%s_births,%s_eaten,%s_starved,%s_old,%s_immigrants,%s_survival,%s_baseline", p, p, p, p, p, p, p, p);
        for(int k = 0; k < EVO_GENES; k++) fprintf(w->log, ",%s_%s", p, evo_gene_names[k]);
        fprintf(w->log, ",%s_hidden,%s_layers,%s_memory,%s_density,%s_energy,%s_age,%s_generation,%s_speed,%s_mate_ready,%s_invest_net", p, p, p, p, p, p, p, p, p, p);
        for(int q = 0; q < 4; q++) fprintf(w->log, ",%s_q%d", p, q + 1);
    }
    for(int k = 0; k < EVO_DRIFT_COUNT; k++) fprintf(w->log, ",drift_%s", evo_drift_name(k));
    fprintf(w->log, ",stagnation,stagnation_hunter,stagnation_prey,stagnation_drift,hunter_steps_per_event,prey_steps_per_event");
    fprintf(w->log, "\n");
    (void)seed;
    printf("  Evolution: Log in %s\n", w->session_dir);
}

void evo_epoch_end(evo_world* w, int epoch, double seconds){
    evo_update_stats(w);
    double grass = 0.0;
    for(int k = 0; k < w->grid * w->grid; k++) grass += w->grass[k];
    printf("Evo-Epoche %d | Step %lld | %s | Hunter %d (Geb. %lld, verhungert %lld) | Preys %d (Geb. %lld, gefressen %lld) | Ueberleben H %.0f / P %.0f (Basis %.0f / %.0f) | Groesse H %.2f P %.2f | sexuell H %.0f%% P %.0f%% | Gen. H %d P %d\n",
           epoch, w->step, w->is_composite ? "vier Welten" : evo_phase_name(w->phase),
           w->st[0].alive, w->st[0].births, w->st[0].deaths_starved, w->st[1].alive, w->st[1].births, w->st[1].deaths_eaten,
           evo_survival(w, 0), evo_survival(w, 1), evo_baseline_survival(w, 0), evo_baseline_survival(w, 1),
           w->st[0].mean[0], w->st[1].mean[0], 100.0 * w->st[0].mean[7], 100.0 * w->st[1].mean[7],
           w->st[0].max_generation, w->st[1].max_generation);
    if(w->log == NULL) return;
    fprintf(w->log, "%d,%lld,%.3f,0,%d,%.4f,%.6g", epoch, w->step, seconds, (int)w->phase, w->easy, grass);
    for(int s = 0; s < 2; s++){
        const evo_species_stats* st = &w->st[s];
        fprintf(w->log, ",%d,%lld,%lld,%lld,%lld,%lld,%.6g,%.6g", st->alive, st->births, st->deaths_eaten, st->deaths_starved,
                st->deaths_age, st->immigrants, evo_survival(w, s), evo_baseline_survival(w, s));
        for(int k = 0; k < EVO_GENES; k++) fprintf(w->log, ",%.6g", st->mean[k]);
        fprintf(w->log, ",%.4g,%.4g,%.4g,%.4g,%.4g,%.6g,%d,%.4g,%.4g,%.4g", st->mean_hidden, st->mean_layers, st->mean_memory, st->mean_density, st->mean_energy, st->mean_age, st->max_generation, st->mean_speed, st->mate_share, st->mean_invest_net);
        for(int q = 0; q < 4; q++) fprintf(w->log, ",%d", st->alive_q[q]);
    }
    for(int k = 0; k < EVO_DRIFT_COUNT; k++) fprintf(w->log, ",%.4g", w->drift_f[k]);
    fprintf(w->log, ",%.4g,%.4g,%.4g,%.4g,%.6g,%.6g", w->stagnation, w->stag_species[0], w->stag_species[1], w->stag_drift, w->stag_steps[0], w->stag_steps[1]);
    fprintf(w->log, "\n");
    fflush(w->log);
}
