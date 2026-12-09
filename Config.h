#ifndef CONFIG_H
#define CONFIG_H

#include <stdbool.h>
#include <stddef.h>

// ===== Compile-Zeit Grenzen (Array-Groessen, Fenster) =====
#define MAX_COUNT_AGENTS 1900
#define NN_INPUT       30
#define NN_OUTPUT       6
#define NN_INPUT_TAIL  10   // Anhang des Inputs: 4 Wand-Abstaende + 2 eigene Geschw. + 4 Memory
#define NN_MAX_INPUT   (4 * MAX_COUNT_AGENTS + NN_INPUT_TAIL)  // groesster Input (Everything-Mode, cap = MAX)
#define NN_MAX_HIDDEN  64
#define NN_MAX_LAYERS   5
#define SIPPEN_MAX      4
#define HOF_SIZE       32
#define MAX_EPOCH_HISTORY 10000

#define WINDOW_WIDTH   2100
#define WINDOW_HEIGHT  1100
#define ARENA_SIZE      800
#define WINDOW_PADDING   50

#define OMP_MIN_AGENTS 16
#define OMP_CHUNK       4
#define OMP_MIN_PAIRS 20000

#define CONFIG_FILE    "last_config.cfg"
#define GUI_STATE_FILE "gui_state.cfg"
#define PRESET_DIR     "presets"
#define PERSIST_DIR    "network_persistent"

// ===== Standardwerte der Laufzeit-Parameter (Registry-Defaults) =====
#define DEF_COUNT_AGENTS            10
#define DEF_HUNTER_COUNT            1
#define DEF_PREYS_ARE_TEAM          0
#define DEF_EVERYTHING_MODE         0
#define DEF_AGENT_INPUT_CAP         200
#define DEF_EPOCHS                  500
#define DEF_RENDER_START_EPOCH      100
#define DEF_SIGHT_RADIUS            80.0   // muss ein Vielfaches der Strecke pro Step (MAX_SPEED * DT) sein,
                                           // sonst ist ein Gegner schon da, bevor man auf ihn reagieren kann
#define DEF_BODY_RADIUS             3.0
#define DEF_BORDER_LENGTH           300.0
#define DEF_DT                      0.001
#define DEF_EAT_TOLERANCE           6.0    // Standard: 2 * BODY_RADIUS
#define DEF_HUNTER_AGILITY          0.2    // Hunter: schneller, aber traege
#define DEF_PREY_AGILITY            0.7    // Prey: langsamer, aber wendig
#define DEF_MAX_SPEED_HUNTER        600.0
#define DEF_MAX_SPEED_PREY          500.0
#define DEF_HUNTER_SIGHT_FACTOR     1.2
#define DEF_START_STEPS_PER_EPOCH   50
#define DEF_MAX_STEPS_PER_EPOCH     10000
#define DEF_ACTION_STD_CUTOFF_EPOCH 500
#define DEF_PREY_SPLIT_STEPS        150    // 0 = aus
#define DEF_PREY_OFFSPRING_BONUS    0.25
#define DEF_SIPPEN_MIN_AGENTS       8
#define DEF_STICHPROBEN_GROESSE     8
#define DEF_MERZ_FAKTOR             0.25
#define DEF_MUTATION_STRENGTH       0.005
#define DEF_HOF_EPOCH_PROBABILITY   0.25
#define DEF_STEP_REWARD             0.001
#define DEF_CATCH_REWARD            1.0
#define DEF_RARITY_BONUS            1.0
#define DEF_FIRST_CONTACT_BONUS     1.0
#define DEF_ASSIST_BONUS            0.25
#define DEF_ASSIST_CAP              4
#define DEF_WALL_PENALTY            0.01
#define DEF_SHAPING_REWARD          0.5
#define DEF_NN_HIDDEN               28
#define DEF_NN_LAYERS               3
#define DEF_RL_N_STEP               3
#define DEF_RL_GAMMA                0.99
#define DEF_ACTOR_LR                0.001
#define DEF_CRITIC_LR               0.001
#define DEF_ADAM_BATCH              64
#define DEF_ADAM_BETA1              0.9
#define DEF_ADAM_BETA2              0.999
#define DEF_ADAM_EPS                1e-8
#define DEF_ACTION_STD              0.20
#define DEF_ACTION_STD_MIN          0.20
#define DEF_VALUE_CLIP              5.0
#define DEF_GRAD_CLIP               5.0
#define DEF_OUTPUT_INIT_SCALE       0.1
#define DEF_DIRECTION_REG           0.5
#define DEF_MEMORY_REG              0.02
#define DEF_ADVANTAGE_EMA           0.001
#define DEF_ACTION_Z_CLIP           3.0
#define DEF_SAVE_EVERY_EPOCHS       20

// Alle zur Laufzeit einstellbaren Parameter einer Arena. Die Registry (cfg_params[]) beschreibt
// jeden Eintrag (Schluessel, Beschriftung, Typ, Offset, Grenzen, Apply-Zeitpunkt) und liefert so
// kostenlos die GUI-Felder, das key=value Dateiformat und Presets.
typedef struct sim_config{
    // Population
    int    count_agents;
    int    hunter_count;
    bool   preys_are_team;
    bool   everything_mode;    // 1 = alle Agenten stehen an festen Input-Slots (statt 5 naechste)
    int    agent_input_cap;    // Everything-Mode: max. Agentenzahl = Input-Slots (auch Teilungs-Deckel)
    int    epochs;
    int    render_start_epoch;
    // Physik
    double sight_radius;
    double body_radius;
    double border_length;
    double dt;
    double eat_tolerance;
    double hunter_agility;
    double prey_agility;
    double max_speed_hunter;
    double max_speed_prey;
    double hunter_sight_factor;
    // Zeitplan
    int    start_steps_per_epoch;
    int    max_steps_per_epoch;
    int    action_std_cutoff_epoch;
    // Vermehrung / Evolution
    int    prey_split_steps;
    double prey_offspring_bonus;
    int    sippen_min_agents;
    int    stichproben_groesse;
    double merz_faktor;
    double mutation_strength;
    double hof_epoch_probability;
    // Rewards
    double step_reward;
    double catch_reward;
    double rarity_bonus;
    double first_contact_bonus;
    double assist_bonus;
    int    assist_cap;
    double wall_penalty;
    double shaping_reward;
    // Netz / RL
    int    nn_hidden;
    int    nn_layers;
    int    rl_n_step;
    double rl_gamma;
    double actor_lr;
    double critic_lr;
    int    adam_batch;
    double adam_beta1;
    double adam_beta2;
    double adam_eps;
    double action_std;
    double action_std_min;
    double value_clip;
    double grad_clip;
    double output_init_scale;
    double direction_reg;
    double memory_reg;
    double advantage_ema;
    double action_z_clip;
    // Regel-Flags (fuer spaetere Arenen mit eigenen Regeln; derzeit ohne Wirkung)
    bool   rule_cave;
    bool   rule_sexual_reproduction;
    bool   rule_energy;
    bool   rule_hive_mind;
    bool   rule_height_map;
    // Sonstiges
    int    save_every_epochs;
} sim_config;

typedef enum { CFG_T_INT, CFG_T_DOUBLE, CFG_T_BOOL } cfg_type;
// CFG_LIVE: sofort sicher. CFG_EPOCH: wird zum naechsten Epochenbeginn uebernommen.
// CFG_RESTART: aendert die Netzform, invalidiert alle Gewichte -> voller Reset.
typedef enum { CFG_LIVE, CFG_EPOCH, CFG_RESTART } cfg_apply;

typedef struct cfg_param{
    const char*    key;
    const wchar_t* label;
    cfg_type       type;
    cfg_apply      apply;
    size_t         offset;
    double         def;
    double         min;
    double         max;
} cfg_param;

#define CFG_NO_MIN (-1e30)
#define CFG_NO_MAX ( 1e30)

// Effektive Input-Dimension der Netze: normal 5 Nachbarn x 4 + Tail, im Everything-Mode
// agent_input_cap feste Agenten-Slots x 4 + Tail.
static inline int cfg_nn_input(const sim_config* cfg){
    return cfg->everything_mode ? 4 * cfg->agent_input_cap + NN_INPUT_TAIL : NN_INPUT;
}

int              cfg_param_count(void);
const cfg_param* cfg_param_at(int index);
const cfg_param* cfg_param_find(const char* key);
double           cfg_get(const sim_config* cfg, const cfg_param* p);
void             cfg_set(sim_config* cfg, const cfg_param* p, double value);
void             cfg_format(const sim_config* cfg, const cfg_param* p, wchar_t* out, int out_size);
bool             cfg_parse(const cfg_param* p, const char* text, double* out);
void             cfg_defaults(sim_config* cfg);
void             cfg_validate(sim_config* cfg);
bool             cfg_load_file(sim_config* cfg, const char* path);
bool             cfg_save_file(const sim_config* cfg, const char* path);

// Presets (presets/<name>.cfg, gleiches Format)
int  cfg_list_presets(char names[][64], int max_count);
bool cfg_load_preset(sim_config* cfg, const char* name);
bool cfg_save_preset(const sim_config* cfg, const char* name);

// gui_state.cfg: merkt sich das zuletzt benutzte Preset
void gui_state_load(char* last_preset, int size);
void gui_state_save(const char* last_preset);

#endif
