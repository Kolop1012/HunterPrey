#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <direct.h>
#include "Config.h"

// Die Registry beschreibt jeden Laufzeit-Parameter einmal. GUI-Felder, .cfg-Dateien und Presets
// werden alle daraus abgeleitet; Reihenfolge hier = Reihenfolge im GUI-Raster.
#define CFG_I(field, label_, apply_, min_, max_, def_) \
    {#field, L##label_, CFG_T_INT,    apply_, offsetof(sim_config, field), def_, min_, max_}
#define CFG_D(field, label_, apply_, min_, max_, def_) \
    {#field, L##label_, CFG_T_DOUBLE, apply_, offsetof(sim_config, field), def_, min_, max_}
#define CFG_IE(field, label_, apply_, min_, max_, def_) \
    {#field, L##label_, CFG_T_INT,    apply_, offsetof(sim_config, field), def_, min_, max_, CFG_SCOPE_EVO}
#define CFG_DE(field, label_, apply_, min_, max_, def_) \
    {#field, L##label_, CFG_T_DOUBLE, apply_, offsetof(sim_config, field), def_, min_, max_, CFG_SCOPE_EVO}
#define CFG_BE(field, label_, apply_, def_) \
    {#field, L##label_, CFG_T_BOOL,   apply_, offsetof(sim_config, field), def_, 0.0, 1.0, CFG_SCOPE_EVO}
#define CFG_B(field, label_, apply_, def_) \
    {#field, L##label_, CFG_T_BOOL,   apply_, offsetof(sim_config, field), def_, 0.0, 1.0}

static const cfg_param cfg_params[] = {
    // Moduswahl zuerst (oben links im Startfenster)
    CFG_B(evo_mode,                "EVOLUTIONS-MODUS (ohne Backprop)", CFG_RESTART, 0.0),
    // Population
    CFG_I(count_agents,            "Anzahl Agenten",                  CFG_EPOCH,   2.0, MAX_COUNT_AGENTS, DEF_COUNT_AGENTS),
    CFG_I(hunter_count,            "Anzahl Jaeger",                   CFG_EPOCH,   1.0, MAX_COUNT_AGENTS - 1, DEF_HUNTER_COUNT),
    CFG_D(hunter_starve_factor,    "Hunter verhungern nach x Teilungszeit (0 = aus)", CFG_LIVE, 0.0, CFG_NO_MAX, DEF_HUNTER_STARVE_FACTOR),
    CFG_D(hunter_starve_penalty,   "Hunter: Strafe beim Verhungern",  CFG_LIVE,    0.0, CFG_NO_MAX, DEF_HUNTER_STARVE_PENALTY),
    CFG_I(hunter_starve_ramp,      "Hunger: Einschleichen ueber x Epochen", CFG_EPOCH, 0.0, CFG_NO_MAX, DEF_HUNTER_STARVE_RAMP),
    CFG_I(hunter_birth_catches,    "Hunter teilt sich nach x Faengen (0 = aus)", CFG_RESTART, 0.0, CFG_NO_MAX, DEF_HUNTER_BIRTH_CATCHES),
    CFG_I(hunter_max,              "Max. Hunter (inkl. Nachwuchs)",   CFG_RESTART, 1.0, MAX_HUNTER_SLOTS, DEF_HUNTER_MAX),
    CFG_B(everything_mode,         "Everything-Mode",                 CFG_RESTART, DEF_EVERYTHING_MODE),
    CFG_I(agent_input_cap,         "Max. Agenten (inkl. Teilung)",    CFG_RESTART, 2.0, MAX_COUNT_AGENTS, DEF_AGENT_INPUT_CAP),
    CFG_I(epochs,                  "Anzahl Epochen",                  CFG_LIVE,    1.0, CFG_NO_MAX, DEF_EPOCHS),
    CFG_I(render_start_epoch,      "Rendern ab Epoche",               CFG_LIVE,    1.0, CFG_NO_MAX, DEF_RENDER_START_EPOCH),
    // Physik
    CFG_D(sight_radius,            "Sichtweite",                      CFG_LIVE,    1.0, CFG_NO_MAX, DEF_SIGHT_RADIUS),
    CFG_D(body_radius,             "Koerper-Radius",                  CFG_LIVE,    0.1, CFG_NO_MAX, DEF_BODY_RADIUS),
    CFG_D(border_length,           "Arena-Kantenlaenge",              CFG_EPOCH,  10.0, CFG_NO_MAX, DEF_BORDER_LENGTH),
    CFG_D(dt,                      "Zeitschritt DT",                  CFG_EPOCH,   1e-6, CFG_NO_MAX, DEF_DT),
    CFG_D(eat_tolerance,           "Fang-Distanz",                    CFG_LIVE,    0.1, CFG_NO_MAX, DEF_EAT_TOLERANCE),
    CFG_D(hunter_agility,          "Agility Hunter",                  CFG_LIVE,    0.01, 1.0, DEF_HUNTER_AGILITY),
    CFG_D(prey_agility,            "Agility Prey",                    CFG_LIVE,    0.01, 1.0, DEF_PREY_AGILITY),
    CFG_D(max_speed_hunter,        "Max Speed Hunter",                CFG_LIVE,    1.0, CFG_NO_MAX, DEF_MAX_SPEED_HUNTER),
    CFG_D(max_speed_prey,          "Max Speed Prey",                  CFG_LIVE,    1.0, CFG_NO_MAX, DEF_MAX_SPEED_PREY),
    CFG_D(hunter_sight_factor,     "Sichtfaktor Hunter (x Prey)",     CFG_LIVE,    0.1, CFG_NO_MAX, DEF_HUNTER_SIGHT_FACTOR),
    // Zeitplan
    CFG_I(start_steps_per_epoch,   "Steps Epoche 1",                  CFG_EPOCH,   1.0, CFG_NO_MAX, DEF_START_STEPS_PER_EPOCH),
    CFG_I(max_steps_per_epoch,     "Max Steps pro Epoche",            CFG_EPOCH,   1.0, CFG_NO_MAX, DEF_MAX_STEPS_PER_EPOCH),
    CFG_I(step_ramp_epochs,        "Step-Limit waechst bis Epoche",   CFG_EPOCH,   1.0, CFG_NO_MAX, DEF_STEP_RAMP_EPOCHS),
    // Vermehrung / Evolution
    CFG_I(prey_split_steps,        "Prey-Teilung nach Steps (0=aus)", CFG_LIVE,    0.0, CFG_NO_MAX, DEF_PREY_SPLIT_STEPS),
    CFG_D(prey_offspring_bonus,    "Nachkommen-Bonus (Fitness)",      CFG_LIVE,    0.0, CFG_NO_MAX, DEF_PREY_OFFSPRING_BONUS),
    CFG_I(sippen_min_agents,       "Min. Preys pro Sippe",            CFG_EPOCH,   1.0, CFG_NO_MAX, DEF_SIPPEN_MIN_AGENTS),
    CFG_I(hunter_sippen_min,       "Min. Hunter pro Sippe",           CFG_EPOCH,   1.0, CFG_NO_MAX, DEF_HUNTER_SIPPEN_MIN),
    CFG_I(stichproben_groesse,     "Epochen pro Generation",          CFG_EPOCH,   1.0, CFG_NO_MAX, DEF_STICHPROBEN_GROESSE),
    CFG_D(merz_faktor,             "Merz-Faktor",                     CFG_EPOCH,   0.0, 1.0, DEF_MERZ_FAKTOR),
    CFG_D(mutation_strength,       "Mutations-Staerke (PBT-Start)",   CFG_EPOCH,   0.0, 10.0, DEF_MUTATION_STRENGTH),
    CFG_D(hof_epoch_probability,   "HOF-Epochen Anteil",              CFG_EPOCH,   0.0, 1.0, DEF_HOF_EPOCH_PROBABILITY),
    // Rewards
    CFG_D(step_reward,             "Step-Reward",                     CFG_LIVE,    0.0, CFG_NO_MAX, DEF_STEP_REWARD),
    CFG_D(catch_reward,            "Fang-Reward",                     CFG_LIVE,    0.0, CFG_NO_MAX, DEF_CATCH_REWARD),
    CFG_D(catch_team_share,        "Fang: Anteil fuer sehende Hunter", CFG_LIVE,    0.0, 1.0, DEF_CATCH_TEAM_SHARE),
    CFG_D(rarity_bonus,            "Seltenheits-Bonus",               CFG_LIVE,    0.0, CFG_NO_MAX, DEF_RARITY_BONUS),
    CFG_D(first_contact_bonus,     "Erstkontakt-Bonus",               CFG_LIVE,    0.0, CFG_NO_MAX, DEF_FIRST_CONTACT_BONUS),
    CFG_D(assist_bonus,            "Assist-Bonus",                    CFG_LIVE,    0.0, CFG_NO_MAX, DEF_ASSIST_BONUS),
    CFG_I(assist_cap,              "Assist-Deckel",                   CFG_LIVE,    0.0, CFG_NO_MAX, DEF_ASSIST_CAP),
    CFG_D(wall_penalty,            "Wand-Strafe",                     CFG_LIVE,    0.0, CFG_NO_MAX, DEF_WALL_PENALTY),
    CFG_D(shaping_reward,          "Shaping-Reward (0=aus)",          CFG_LIVE,    0.0, CFG_NO_MAX, DEF_SHAPING_REWARD),
    // Netz: Encoder -> GRU -> Output, Wachstum per Net2Net
    CFG_I(nn_hidden,               "Encoder-Breite (Start)",          CFG_RESTART, 1.0, NN_MAX_INPUT, DEF_NN_HIDDEN),
    CFG_I(nn_layers,               "Encoder-Schichten",               CFG_RESTART, 1.0, NN_MAX_LAYERS, DEF_NN_LAYERS),
    CFG_I(nn_memory,               "GRU-Breite (Start)",              CFG_RESTART, 1.0, NN_MAX_MEMORY, DEF_NN_MEMORY),
    CFG_I(grow_every_epochs,       "Wachstum alle N Epochen (0=aus)", CFG_LIVE,    0.0, CFG_NO_MAX, DEF_GROW_EVERY_EPOCHS),
    CFG_I(grow_hidden_step,        "Wachstum Encoder +",              CFG_LIVE,    0.0, NN_MAX_HIDDEN, DEF_GROW_HIDDEN_STEP),
    CFG_I(grow_memory_step,        "Wachstum GRU +",                  CFG_LIVE,    0.0, NN_MAX_MEMORY, DEF_GROW_MEMORY_STEP),
    CFG_I(grow_max_hidden,         "Encoder-Breite max.",             CFG_LIVE,    1.0, NN_MAX_HIDDEN, DEF_GROW_MAX_HIDDEN),
    CFG_I(grow_max_memory,         "GRU-Breite max.",                 CFG_RESTART,    1.0, NN_MAX_MEMORY, DEF_GROW_MAX_MEMORY),
    CFG_I(grow_max_layers,         "Encoder-Schichten max.",          CFG_LIVE,    1.0, NN_MAX_LAYERS, DEF_GROW_MAX_LAYERS),
    CFG_B(grow_on_plateau,         "Wachsen bei Plateau",             CFG_LIVE,    DEF_GROW_ON_PLATEAU),
    CFG_B(pbt_architecture,        "PBT Netz-Architektur (ohne Checkpoints)", CFG_RESTART, DEF_PBT_ARCHITECTURE),
    CFG_D(arch_mutation_prob,      "Form-Mutation je Kopie",          CFG_LIVE,    0.0, 1.0, DEF_ARCH_MUTATION_PROB),
    CFG_I(anchor_eval_every,       "Anker-Test alle N Epochen (0=aus)", CFG_LIVE,  0.0, CFG_NO_MAX, DEF_ANCHOR_EVAL_EVERY),
    CFG_I(anchor_eval_steps,       "Steps pro Anker-Test",            CFG_LIVE,    10.0, CFG_NO_MAX, DEF_ANCHOR_EVAL_STEPS),
    CFG_I(plateau_window,          "Plateau-Fenster (Anker-Tests)",   CFG_LIVE,    2.0, PLATEAU_HISTORY_MAX, DEF_PLATEAU_WINDOW),
    CFG_D(plateau_min_gain,        "Plateau: min. Fortschritt",       CFG_LIVE,    0.0, 1.0, DEF_PLATEAU_MIN_GAIN),
    // RL; (PBT-Start) = Startwert, jede Sippe mutiert ihre eigene Kopie
    CFG_I(rl_n_step,               "GAE-Fenster (PBT-Start)",         CFG_EPOCH,   1.0, PBT_N_STEP_MAX, DEF_RL_N_STEP),
    CFG_D(gae_lambda,              "GAE-Lambda (PBT-Start)",          CFG_EPOCH,   0.0, 1.0, DEF_GAE_LAMBDA),
    CFG_I(critic_hidden,           "Critic: Encoder-Breite",          CFG_RESTART, 1.0, NN_MAX_HIDDEN, DEF_CRITIC_HIDDEN),
    CFG_I(critic_memory,           "Critic: GRU-Breite",              CFG_RESTART, 1.0, NN_MAX_MEMORY, DEF_CRITIC_MEMORY),
    CFG_D(critic_norm_rate,        "Critic: Normier-Rate (0 = aus)",  CFG_LIVE,    0.0, 1.0, DEF_CRITIC_NORM_RATE),
    CFG_D(critic_huber,            "Critic: Fehlergrenze (Std.)",     CFG_LIVE,    0.1, CFG_NO_MAX, DEF_CRITIC_HUBER),
    CFG_B(ppo,                     "PPO-Training (mit Critic)",       CFG_RESTART, 0.0),
    CFG_I(ppo_rollout,             "PPO: max. Entscheidungen je Agent",CFG_RESTART, 4.0, CFG_NO_MAX, DEF_PPO_ROLLOUT),
    CFG_I(ppo_batch,               "PPO: Batch (Entscheidungen)",     CFG_EPOCH,   16.0, CFG_NO_MAX, DEF_PPO_BATCH),
    CFG_I(ppo_minibatches,         "PPO: Minibatches",                CFG_EPOCH,   1.0, CFG_NO_MAX, DEF_PPO_MINIBATCHES),
    CFG_I(ppo_epochs,              "PPO: Durchgaenge je Rollout",     CFG_EPOCH,   1.0, CFG_NO_MAX, DEF_PPO_EPOCHS),
    CFG_D(ppo_clip,                "PPO: Clip",                       CFG_LIVE,    0.01, 1.0, DEF_PPO_CLIP),
    CFG_B(use_critic,              "Critic benutzen",                 CFG_LIVE,    0.0),
    CFG_I(action_repeat,           "Steps je Entscheidung",           CFG_RESTART, 1.0, CFG_NO_MAX, DEF_ACTION_REPEAT),
    CFG_B(role_shared_nets,        "Ein Netz je Rolle (keine Sippen)",CFG_RESTART, 0.0),
    CFG_B(hunter_team_reward,      "Hunter: gemeinsamer Fang-Reward", CFG_LIVE,    1.0),
    CFG_I(pop_size,                "PBT: Arenen (1 = aus)",           CFG_RESTART, 1.0, 64.0, DEF_POP_SIZE),
    CFG_I(pop_every,               "PBT: Auswahl alle N Epochen",     CFG_EPOCH,   1.0, CFG_NO_MAX, DEF_POP_EVERY),
    CFG_D(pop_fraction,            "PBT: Anteil schwaechster Arenen", CFG_EPOCH,   0.0, 0.5, DEF_POP_FRACTION),
    CFG_B(sticky_slots,            "Feste Nachbar-Slots",             CFG_LIVE,    0.0),
    CFG_I(bptt_steps,              "BPTT-Fenster (PBT-Start)",        CFG_EPOCH,   1.0, PBT_BPTT_MAX, DEF_BPTT_STEPS),
    CFG_D(rl_gamma,                "RL Gamma (PBT-Start)",            CFG_EPOCH,   0.5, 0.9999, DEF_RL_GAMMA),
    CFG_D(actor_lr,                "Lernrate (PBT-Start)",            CFG_EPOCH,   1e-6, 0.1, DEF_ACTOR_LR),
    CFG_I(adam_batch,              "Adam Batch (PBT-Start)",          CFG_EPOCH,   8.0, CFG_NO_MAX, DEF_ADAM_BATCH),
    CFG_D(adam_beta1,              "Adam Beta1 (PBT-Start)",          CFG_EPOCH,   0.0, 0.999, DEF_ADAM_BETA1),
    CFG_D(adam_beta2,              "Adam Beta2 (PBT-Start)",          CFG_EPOCH,   0.9, 0.99999, DEF_ADAM_BETA2),
    CFG_D(adam_eps,                "Adam Epsilon",                    CFG_LIVE,    0.0, CFG_NO_MAX, DEF_ADAM_EPS),
    CFG_D(action_std,              "Action-STD (PBT-Start)",          CFG_EPOCH,   0.01, 1.0, DEF_ACTION_STD),
    CFG_D(advantage_clip,          "Advantage-Clip",                  CFG_LIVE,    0.01, CFG_NO_MAX, DEF_ADVANTAGE_CLIP),
    CFG_D(grad_clip,               "Gradienten-Clip (PBT-Start)",     CFG_EPOCH,   0.1, CFG_NO_MAX, DEF_GRAD_CLIP),
    CFG_D(output_init_scale,       "Output-Init-Skalierung",          CFG_LIVE,    0.0, CFG_NO_MAX, DEF_OUTPUT_INIT_SCALE),
    CFG_D(direction_reg,           "Richtungs-Regularisierer",        CFG_LIVE,    0.0, CFG_NO_MAX, DEF_DIRECTION_REG),
    CFG_D(advantage_ema,           "Advantage EMA (PBT-Start)",       CFG_EPOCH,   1e-5, 1.0, DEF_ADVANTAGE_EMA),
    CFG_D(action_z_clip,           "Action-Z-Clip (PBT-Start)",       CFG_EPOCH,   0.5, CFG_NO_MAX, DEF_ACTION_Z_CLIP),
    CFG_D(pbt_perturb,             "PBT Mutationsfaktor",             CFG_LIVE,    1.0, CFG_NO_MAX, DEF_PBT_PERTURB),
    CFG_D(pbt_init_spread,         "PBT Start-Streuung",              CFG_RESTART, 1.0, CFG_NO_MAX, DEF_PBT_INIT_SPREAD),
    // Regeln (frei kombinierbar; die mit eigenen Inputs aendern die Netzform)
    CFG_B(rule_cave,               "Regel: Hoehle",                   CFG_RESTART, 0.0),
    CFG_I(cave_count,              "Hoehle: Anzahl",                  CFG_EPOCH,   1.0, MAX_CAVES, DEF_CAVE_COUNT),
    CFG_D(cave_radius,             "Hoehle: Radius (Anteil Arena)",   CFG_EPOCH,   0.01, 0.5, DEF_CAVE_RADIUS),
    CFG_B(rule_sexual_reproduction,"Regel: Sexuelle Fortpflanzung",   CFG_EPOCH,   0.0),
    CFG_D(crossover_mix,           "Fortpflanzung: Misch-Streuung",   CFG_LIVE,    0.0, 1.0, DEF_CROSSOVER_MIX),
    CFG_B(rule_energy,             "Regel: Energie",                  CFG_RESTART, 0.0),
    CFG_D(energy_dash_factor,      "Energie: Sprint-Faktor",          CFG_LIVE,    1.0, CFG_NO_MAX, DEF_ENERGY_DASH_FACTOR),
    CFG_D(energy_drain,            "Energie: Verbrauch je Step",      CFG_LIVE,    0.0, CFG_NO_MAX, DEF_ENERGY_DRAIN),
    CFG_D(energy_regen,            "Energie: Erholung je Step",       CFG_LIVE,    0.0, CFG_NO_MAX, DEF_ENERGY_REGEN),
    CFG_B(rule_hive_mind,          "Regel: Ein Netz fuer alle Hunter",CFG_RESTART, 0.0),
    CFG_B(rule_height_map,         "Regel: Hoehenkarte",              CFG_RESTART, 0.0),
    CFG_I(hill_count,              "Hoehenkarte: Huegel",             CFG_EPOCH,   1.0, MAX_HILLS, DEF_HILL_COUNT),
    CFG_D(hill_slowdown,           "Hoehenkarte: Bremsung auf Gipfel",CFG_LIVE,    0.0, 0.95, DEF_HILL_SLOWDOWN),
    // ===== Evolutions-Modus (nur sichtbar, wenn eingeschaltet) =====
    CFG_IE(evo_epoch_steps,        "Evo: Steps je Epoche (Log)",      CFG_EPOCH,   10.0, CFG_NO_MAX, 2000),
    CFG_BE(evo_reset_epochs,       "Evo: Welt jede Epoche neu",       CFG_EPOCH,   0.0),
    CFG_BE(evo_wrap,               "Evo: Welt ohne Waende (Torus)",   CFG_EPOCH,   1.0),
    CFG_BE(evo_isolated_quarters,  "Evo: Vier isolierte Viertelwelten", CFG_RESTART, 0.0),
    CFG_BE(evo_mate_output,        "Evo: Netz entscheidet Fortpflanzung", CFG_RESTART, 1.0),
    CFG_BE(evo_migration_balance,  "Evo: Migration verschiebt Balance",  CFG_LIVE,    0.0),
    CFG_BE(evo_genetic_mutation,   "Evo: Mutation & Lernen als Gene", CFG_RESTART, 0.0),
    CFG_BE(evo_gene_rates,         "Evo: Eigene Mutationsrate je Gen", CFG_LIVE,    0.0),
    CFG_BE(evo_lineage,            "Evo: Abstammung protokollieren",  CFG_LIVE,    1.0),
    CFG_IE(evo_lineage_every,      "Evo: Abstammung: jede n-te Epoche", CFG_LIVE,  1.0, 1000.0, 1),
    CFG_BE(evo_invest_output,      "Evo: Netz entscheidet Investition", CFG_RESTART, 0.0),
    CFG_IE(evo_start_prey,         "Evo: Start-Preys",                CFG_RESTART, 1.0, CFG_NO_MAX, 80),
    CFG_IE(evo_start_hunters,      "Evo: Start-Hunter",               CFG_RESTART, 1.0, CFG_NO_MAX, 10),
    CFG_IE(evo_min_prey,           "Evo: Mindest-Preys (Zuwanderung)",CFG_LIVE,    0.0, CFG_NO_MAX, 10),
    CFG_IE(evo_min_hunters,        "Evo: Mindest-Hunter (Zuwanderung)",CFG_LIVE,   0.0, CFG_NO_MAX, 3),
    CFG_IE(evo_max_agents,         "Evo: Max. Agenten gesamt",        CFG_RESTART, 2.0, CFG_NO_MAX, 1500),
    CFG_DE(evo_hunter_share,       "Evo: Hunter hoechstens (Anteil)", CFG_LIVE,    0.0, 1.0, 0.4),
    CFG_DE(evo_min_birth_energy,   "Evo: Kind braucht mind. (Anteil)",CFG_LIVE,    0.0, 1.0, 0.3),
    CFG_IE(evo_grid,               "Evo: Gras-Raster (Zellen/Seite)", CFG_RESTART, 4.0, CFG_NO_MAX, 48),
    CFG_DE(evo_grass_max,          "Evo: Gras-Energie je Zelle",      CFG_LIVE,    0.0, CFG_NO_MAX, 1.0),
    CFG_DE(evo_grass_growth,       "Evo: Graswachstum je Step",       CFG_LIVE,    0.0, 1.0, 0.002),
    CFG_DE(evo_grass_seed,         "Evo: Gras-Aussaat je Step",       CFG_LIVE,    0.0, 1.0, 0.00002),
    CFG_DE(evo_noise_scale,        "Evo: Grasflecken je Seite",       CFG_EPOCH,   0.1, CFG_NO_MAX, 4.0),
    CFG_IE(evo_noise_octaves,      "Evo: Rausch-Oktaven",             CFG_EPOCH,   1.0, 12.0, 4),
    CFG_DE(evo_speck_amount,       "Evo: Kleine Flecken (Staerke)",   CFG_EPOCH,   0.0, 1.0, 0.35),
    CFG_DE(evo_fertile_threshold,  "Evo: Fruchtbar ab Rauschwert",    CFG_EPOCH,   0.0, 0.99, 0.45),
    CFG_DE(evo_shift_rate,         "Evo: Gras wandert beim Abgrasen", CFG_LIVE,    0.0, CFG_NO_MAX, 0.6),
    CFG_DE(evo_shift_diffusion,    "Evo: Glaettung der Wanderung",    CFG_LIVE,    0.0, 1.0, 0.15),
    CFG_DE(evo_grass_contrast,     "Evo: Gras-Kontrast",              CFG_EPOCH,   0.05, CFG_NO_MAX, 1.0),
    CFG_BE(evo_quadrants,          "Evo: Vier Quadranten mit eigenem Gras", CFG_EPOCH, 0.0),
    {"evo_q1_grass_max", L"Q1: Gras-Energie je Zelle", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_grass_max[0]), 1.0, 0.0, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q1_grass_growth", L"Q1: Graswachstum je Step", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_grass_growth[0]), 0.002, 0.0, 1.0, CFG_SCOPE_EVO},
    {"evo_q1_grass_seed", L"Q1: Gras-Aussaat je Step", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_grass_seed[0]), 0.00002, 0.0, 1.0, CFG_SCOPE_EVO},
    {"evo_q1_noise_scale", L"Q1: Grasflecken je Seite", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_noise_scale[0]), 4.0, 0.1, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q1_speck_amount", L"Q1: Kleine Flecken (Staerke)", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_speck_amount[0]), 0.35, 0.0, 1.0, CFG_SCOPE_EVO},
    {"evo_q1_fertile_threshold", L"Q1: Fruchtbar ab Rauschwert", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_fertile_threshold[0]), 0.45, 0.0, 0.99, CFG_SCOPE_EVO},
    {"evo_q1_grass_contrast", L"Q1: Gras-Kontrast", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_grass_contrast[0]), 1.0, 0.05, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q1_shift_rate", L"Q1: Gras wandert beim Abgrasen", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_shift_rate[0]), 0.6, 0.0, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q2_grass_max", L"Q2: Gras-Energie je Zelle", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_grass_max[1]), 1.0, 0.0, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q2_grass_growth", L"Q2: Graswachstum je Step", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_grass_growth[1]), 0.002, 0.0, 1.0, CFG_SCOPE_EVO},
    {"evo_q2_grass_seed", L"Q2: Gras-Aussaat je Step", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_grass_seed[1]), 0.00002, 0.0, 1.0, CFG_SCOPE_EVO},
    {"evo_q2_noise_scale", L"Q2: Grasflecken je Seite", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_noise_scale[1]), 4.0, 0.1, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q2_speck_amount", L"Q2: Kleine Flecken (Staerke)", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_speck_amount[1]), 0.35, 0.0, 1.0, CFG_SCOPE_EVO},
    {"evo_q2_fertile_threshold", L"Q2: Fruchtbar ab Rauschwert", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_fertile_threshold[1]), 0.45, 0.0, 0.99, CFG_SCOPE_EVO},
    {"evo_q2_grass_contrast", L"Q2: Gras-Kontrast", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_grass_contrast[1]), 1.0, 0.05, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q2_shift_rate", L"Q2: Gras wandert beim Abgrasen", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_shift_rate[1]), 0.6, 0.0, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q3_grass_max", L"Q3: Gras-Energie je Zelle", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_grass_max[2]), 1.0, 0.0, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q3_grass_growth", L"Q3: Graswachstum je Step", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_grass_growth[2]), 0.002, 0.0, 1.0, CFG_SCOPE_EVO},
    {"evo_q3_grass_seed", L"Q3: Gras-Aussaat je Step", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_grass_seed[2]), 0.00002, 0.0, 1.0, CFG_SCOPE_EVO},
    {"evo_q3_noise_scale", L"Q3: Grasflecken je Seite", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_noise_scale[2]), 4.0, 0.1, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q3_speck_amount", L"Q3: Kleine Flecken (Staerke)", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_speck_amount[2]), 0.35, 0.0, 1.0, CFG_SCOPE_EVO},
    {"evo_q3_fertile_threshold", L"Q3: Fruchtbar ab Rauschwert", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_fertile_threshold[2]), 0.45, 0.0, 0.99, CFG_SCOPE_EVO},
    {"evo_q3_grass_contrast", L"Q3: Gras-Kontrast", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_grass_contrast[2]), 1.0, 0.05, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q3_shift_rate", L"Q3: Gras wandert beim Abgrasen", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_shift_rate[2]), 0.6, 0.0, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q4_grass_max", L"Q4: Gras-Energie je Zelle", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_grass_max[3]), 1.0, 0.0, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q4_grass_growth", L"Q4: Graswachstum je Step", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_grass_growth[3]), 0.002, 0.0, 1.0, CFG_SCOPE_EVO},
    {"evo_q4_grass_seed", L"Q4: Gras-Aussaat je Step", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_grass_seed[3]), 0.00002, 0.0, 1.0, CFG_SCOPE_EVO},
    {"evo_q4_noise_scale", L"Q4: Grasflecken je Seite", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_noise_scale[3]), 4.0, 0.1, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q4_speck_amount", L"Q4: Kleine Flecken (Staerke)", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_speck_amount[3]), 0.35, 0.0, 1.0, CFG_SCOPE_EVO},
    {"evo_q4_fertile_threshold", L"Q4: Fruchtbar ab Rauschwert", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_fertile_threshold[3]), 0.45, 0.0, 0.99, CFG_SCOPE_EVO},
    {"evo_q4_grass_contrast", L"Q4: Gras-Kontrast", CFG_T_DOUBLE, CFG_EPOCH, offsetof(sim_config, evo_q_grass_contrast[3]), 1.0, 0.05, CFG_NO_MAX, CFG_SCOPE_EVO},
    {"evo_q4_shift_rate", L"Q4: Gras wandert beim Abgrasen", CFG_T_DOUBLE, CFG_LIVE, offsetof(sim_config, evo_q_shift_rate[3]), 0.6, 0.0, CFG_NO_MAX, CFG_SCOPE_EVO},
    CFG_BE(evo_grass_normalize,    "Evo: Staerkste Flecken = volle Energie", CFG_EPOCH, 0.0),
    CFG_BE(evo_grass_cap,          "Evo: Gras gesamt begrenzen",      CFG_LIVE,    0.0),
    CFG_DE(evo_grass_cap_share,    "Evo: Gras hoechstens (x Bedarf Max. Agenten)", CFG_LIVE, 0.0, CFG_NO_MAX, 0.5),
    CFG_DE(evo_graze_move_penalty, "Evo: Grasen nur langsam",         CFG_LIVE,    0.0, CFG_NO_MAX, 0.0),
    CFG_IE(evo_graze_dwell,        "Evo: Steps auf einem Feld bis Futter",CFG_LIVE, 0.0, CFG_NO_MAX, 0),
    CFG_DE(evo_speed_range,        "Evo: Hoechsttempo bei Muskel 1 (x)",CFG_LIVE,  0.5, CFG_NO_MAX, 1.5),
    CFG_DE(evo_crowding,           "Evo: Gedraenge-Kosten",           CFG_LIVE,    0.0, CFG_NO_MAX, 0.0),
    CFG_DE(evo_hunger_aging,       "Evo: Hunger laesst altern",       CFG_LIVE,    0.0, CFG_NO_MAX, 0.0),
    CFG_IE(evo_arch_step,          "Evo: Neuronen je Formmutation",   CFG_LIVE,    1.0, CFG_NO_MAX, 1),
    CFG_DE(evo_arch_noise,         "Evo: Rauschen auf neue Neuronen", CFG_LIVE,    0.0, CFG_NO_MAX, 0.3),
    CFG_BE(evo_hunter_pumping,     "Evo: Hunter steuern Koerpergroesse", CFG_RESTART, 0.0),
    CFG_BE(evo_prey_size_neurons,  "Evo: Prey-Groesse begrenzt Neuronen", CFG_RESTART, 0.0),
    CFG_IE(evo_prey_neurons_min,   "Evo: Max. Neuronen bei Groesse 0.2", CFG_RESTART, 11.0, INT_MAX, 32),
    CFG_IE(evo_prey_neurons_max,   "Evo: Max. Neuronen bei Groesse 5.0", CFG_RESTART, 11.0, INT_MAX, 256),
    CFG_DE(evo_cost_base,          "Evo: Kosten Grundumsatz",         CFG_LIVE,    0.0, CFG_NO_MAX, 0.0002),
    CFG_DE(evo_cost_move,          "Evo: Kosten Bewegung (Vollgas)",  CFG_LIVE,    0.0, CFG_NO_MAX, 0.001),
    CFG_DE(evo_cost_turn,          "Evo: Kosten Lenken/Beschleunigen",CFG_LIVE,    0.0, CFG_NO_MAX, 0.0005),
    CFG_DE(evo_cost_sight,         "Evo: Kosten Sicht (Basis-Radius)",CFG_LIVE,    0.0, CFG_NO_MAX, 0.0001),
    CFG_DE(evo_cost_neuron,        "Evo: Kosten je Neuron",           CFG_LIVE,    0.0, CFG_NO_MAX, 0.000001),
    CFG_DE(evo_capacity,           "Evo: Energiespeicher (Groesse 1)",CFG_LIVE,    0.001, CFG_NO_MAX, 1.0),
    CFG_DE(evo_start_energy,       "Evo: Startenergie (Anteil)",      CFG_LIVE,    0.0, 1.0, 0.7),
    CFG_DE(evo_immigrant_energy,   "Evo: Energie der Zuwanderer (Anteil)",CFG_LIVE, 0.0, 1.0, 0.7),
    CFG_BE(evo_world_drift,        "Evo: Zuwanderung veraendert die Welt", CFG_LIVE, 0.0),
    CFG_BE(evo_world_drift_all,    "Evo: Zuwanderung veraendert jeden Wert einzeln", CFG_LIVE, 0.0),
    CFG_DE(evo_drift_strength,     "Evo: Welt-Drift je Zuwanderer",   CFG_LIVE,    0.0, 1.0, 0.02),
    CFG_DE(evo_drift_limit,        "Evo: Welt-Drift hoechstens (x)",  CFG_LIVE,    1.0, 100.0, 3.0),
    CFG_IE(evo_stagnation_window,  "Evo: Stagnation: Fenster (Steps)", CFG_LIVE,   100.0, CFG_NO_MAX, 1000),
    CFG_DE(evo_stagnation_scale,   "Evo: Stagnation: voll bei (x Hoechstalter)", CFG_LIVE, 0.001, CFG_NO_MAX, 0.5),
    CFG_DE(evo_stagnation_threshold,"Evo: Stagnation: Welt-Drift ab (0..1)", CFG_LIVE, 0.0, 1.0, 0.9),
    CFG_DE(evo_stagnation_drift,   "Evo: Stagnation: Welt-Drift je Fenster", CFG_LIVE, 0.0, 2.0, 0.15),
    CFG_DE(evo_graze_rate,         "Evo: Grasen je Step",             CFG_LIVE,    0.0, CFG_NO_MAX, 0.01),
    CFG_DE(evo_graze_efficiency,   "Evo: Gras -> Energie",            CFG_LIVE,    0.0, CFG_NO_MAX, 0.8),
    CFG_DE(evo_catch_efficiency,   "Evo: Beute -> Energie",           CFG_LIVE,    0.0, CFG_NO_MAX, 0.6),
    CFG_DE(evo_body_value,         "Evo: Koerperwert (Groesse 1)",    CFG_LIVE,    0.0, CFG_NO_MAX, 1.0),
    CFG_DE(evo_birth_overhead,     "Evo: Verlust bei Geburt",         CFG_LIVE,    0.0, 1.0, 0.2),
    CFG_IE(evo_max_age,            "Evo: Hoechstalter (Steps)",       CFG_LIVE,    1.0, CFG_NO_MAX, 50000),
    CFG_DE(evo_predation_size_ratio,"Evo: Beute bis x eigene Masse (0=alle)", CFG_LIVE, 0.0, CFG_NO_MAX, 1.5),
    CFG_DE(evo_mutation_start,     "Evo: Mutations-Gen (Start)",      CFG_RESTART, 0.0, CFG_NO_MAX, 0.05),
    CFG_DE(evo_weight_sigma,       "Evo: Schrittweite Gewichts-Mutation",CFG_LIVE, 0.0, CFG_NO_MAX, 0.3),
    CFG_DE(evo_weight_mutations,   "Evo: Gewichts-Mutationen (x Mut.-Gen)",CFG_LIVE, 0.0, CFG_NO_MAX, 200.0),
    CFG_DE(evo_struct_mutations,   "Evo: Verbindungs-Mut. (x Mut.-Gen)",CFG_LIVE,  0.0, CFG_NO_MAX, 100.0),
    CFG_DE(evo_connect_start,      "Evo: Verbindungsdichte (Start)",  CFG_RESTART, 0.0, 1.0, 0.3),
    CFG_DE(evo_wiring_start,       "Evo: Verdrahtungs-Gen (Start)",   CFG_RESTART, 0.0, 1.0, 0.5),
    CFG_DE(evo_cost_synapse,       "Evo: Kosten je Verbindung",       CFG_LIVE,    0.0, CFG_NO_MAX, 0.0000002),
    CFG_DE(evo_hebb_start,         "Evo: Hebb-Staerke (Start)",       CFG_RESTART, 0.0, CFG_NO_MAX, 0.0),
    CFG_DE(evo_hebb_mut,           "Evo: Hebb-Staerke Mutationsschritt",CFG_LIVE,  0.0, CFG_NO_MAX, 0.002),
    CFG_DE(evo_hebb_clip,          "Evo: Hebb Gewichtsgrenze",        CFG_LIVE,    0.01, CFG_NO_MAX, 3.0),
    CFG_DE(evo_arch_mutation,      "Evo: Formmutation je Geburt",     CFG_LIVE,    0.0, 1.0, 0.03),
    CFG_DE(evo_rate_mutation,      "Evo: Mutation der Gen-Raten",     CFG_LIVE,    0.0, 2.0, 0.2),
    CFG_DE(evo_sexual_start,       "Evo: Anteil sexuell (Start)",     CFG_RESTART, 0.0, 1.0, 0.5),
    CFG_DE(evo_threshold_start,    "Evo: Fortpfl.-Schwelle (Start)",  CFG_RESTART, 0.0, 1.0, 0.6),
    CFG_DE(evo_invest_start,       "Evo: Investition (Start)",        CFG_RESTART, 0.0, 1.0, 0.4),
    CFG_DE(evo_look_spread,        "Evo: Aussehen-Streuung (Start)",  CFG_RESTART, 0.0, 1.0, 0.3),
    CFG_DE(evo_tolerance_start,    "Evo: Partner-Toleranz (Start)",   CFG_RESTART, 0.0, 2.0, 2.0),
    CFG_IE(evo_fertility_prey,     "Evo: Fruchtbar nach (Prey, Start)",CFG_RESTART,1.0, CFG_NO_MAX, 400),
    CFG_IE(evo_fertility_hunter,   "Evo: Fruchtbar nach (Hunter, Start)",CFG_RESTART,1.0,CFG_NO_MAX, 1500),
    CFG_DE(evo_init_scale,         "Evo: Ausgangsgewichte Zufallsnetz",CFG_RESTART,0.0, CFG_NO_MAX, 1.0),
    CFG_DE(evo_action_noise,       "Evo: Bewegungsrauschen",          CFG_LIVE,    0.0, CFG_NO_MAX, 0.05),
    CFG_IE(evo_baseline_steps,     "Evo: Zufalls-Basislinie (Steps)", CFG_RESTART, 1.0, CFG_NO_MAX, 2000),
    CFG_DE(evo_easy_target,        "Evo: Leicht bis Ueberleben x Basis",CFG_LIVE,  0.0, CFG_NO_MAX, 1.2),
    CFG_DE(evo_easy_cost_factor,   "Evo: Leicht: Kosten x",           CFG_LIVE,    0.0, CFG_NO_MAX, 0.4),
    CFG_DE(evo_easy_grass_factor,  "Evo: Leicht: Graswachstum x",     CFG_LIVE,    0.0, CFG_NO_MAX, 2.0),
    CFG_IE(evo_easy_max_steps,     "Evo: Leicht hoechstens (Steps)",  CFG_LIVE,    0.0, CFG_NO_MAX, 200000),
    CFG_IE(evo_easy_ramp_steps,    "Evo: Uebergang leicht->normal",   CFG_LIVE,    0.0, CFG_NO_MAX, 20000),
    CFG_IE(evo_survival_window,    "Evo: Fenster Ueberlebensdauer",   CFG_LIVE,    10.0, CFG_NO_MAX, 4000),
    // Sonstiges
    CFG_I(save_every_epochs,       "Checkpoint alle N Epochen",       CFG_LIVE,    1.0, CFG_NO_MAX, DEF_SAVE_EVERY_EPOCHS),
};

#define CFG_COUNT ((int)(sizeof(cfg_params) / sizeof(cfg_params[0])))

// Parameter, die beide Modi benutzen (Welt, Koerper-Grundwerte, Startform der Netze, Laufzeit).
int cfg_param_scope(const cfg_param* p){
    static const char* shared[] = {
        "evo_mode", "border_length", "body_radius", "dt", "eat_tolerance", "sight_radius", "hunter_sight_factor",
        "max_speed_hunter", "max_speed_prey", "hunter_agility", "prey_agility", "nn_hidden", "nn_layers", "nn_memory",
        "epochs", "render_start_epoch", "save_every_epochs"
    };
    for(size_t k = 0; k < sizeof(shared) / sizeof(shared[0]); k++) if(strcmp(p->key, shared[k]) == 0) return CFG_SCOPE_BOTH;
    return p->scope;
}

int cfg_param_count(void){
    return CFG_COUNT;
}

const cfg_param* cfg_param_at(int index){
    return (index >= 0 && index < CFG_COUNT) ? &cfg_params[index] : NULL;
}

const cfg_param* cfg_param_find(const char* key){
    for(int i = 0; i < CFG_COUNT; i++){
        if(strcmp(cfg_params[i].key, key) == 0) return &cfg_params[i];
    }
    return NULL;
}

static void* cfg_slot(sim_config* cfg, const cfg_param* p){
    return (char*)cfg + p->offset;
}

static const void* cfg_slot_const(const sim_config* cfg, const cfg_param* p){
    return (const char*)cfg + p->offset;
}

double cfg_get(const sim_config* cfg, const cfg_param* p){
    const void* v = cfg_slot_const(cfg, p);
    if(p->type == CFG_T_INT)    return (double)*(const int*)v;
    if(p->type == CFG_T_DOUBLE) return *(const double*)v;
    return *(const bool*)v ? 1.0 : 0.0;
}

void cfg_set(sim_config* cfg, const cfg_param* p, double value){
    void* v = cfg_slot(cfg, p);
    if(p->type == CFG_T_INT)    *(int*)v = (int)value;
    else if(p->type == CFG_T_DOUBLE) *(double*)v = value;
    else *(bool*)v = (value != 0.0);
}

void cfg_format(const sim_config* cfg, const cfg_param* p, wchar_t* out, int out_size){
    double v = cfg_get(cfg, p);
    if(p->type == CFG_T_DOUBLE) swprintf(out, out_size, L"%g", v);
    else swprintf(out, out_size, L"%d", (int)v);
}

bool cfg_parse(const cfg_param* p, const char* text, double* out){
    char* end;
    double v = strtod(text, &end);
    if(end == text) return false;
    *out = v;
    return true;
}

void cfg_defaults(sim_config* cfg){
    memset(cfg, 0, sizeof(*cfg));
    for(int i = 0; i < CFG_COUNT; i++) cfg_set(cfg, &cfg_params[i], cfg_params[i].def);
}

static double cfg_random_unit(unsigned int* rng){
    unsigned int x = *rng;
    if(x == 0) x = 1;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *rng = x;
    return (double)x / ((double)UINT_MAX + 1.0);
}

void cfg_randomize(sim_config* cfg, unsigned int* rng){
    bool evo = cfg->evo_mode;
    for(int i = 0; i < CFG_COUNT; i++){
        const cfg_param* p = &cfg_params[i];
        if(!cfg_param_visible(p, evo) || strcmp(p->key, "evo_mode") == 0) continue;
        double u = cfg_random_unit(rng);
        if(p->type == CFG_T_BOOL){
            cfg_set(cfg, p, u < 0.5 ? 0.0 : 1.0);
            continue;
        }
        double current = cfg_get(cfg, p);
        double scale = fabs(current);
        if(scale == 0.0) scale = fabs(p->def);
        if(scale == 0.0) scale = p->max < CFG_NO_MAX ? (p->max - p->min) * 0.1 : 1.0;
        if(p->type == CFG_T_INT && scale < 1.0) scale = 1.0;
        double v;
        double lo = p->min, hi = p->max;
        if(p->type == CFG_T_INT){
            if(lo < INT_MIN) lo = INT_MIN;
            if(hi > INT_MAX) hi = INT_MAX;
            double radius = ceil(scale * 0.5);
            lo = fmax(lo, current - radius);
            hi = fmin(hi, current + radius);
            v = lo + floor(u * (hi - lo + 1.0));
        } else v = current + (u - 0.5) * scale;
        if(v < lo) v = lo;
        if(v > hi) v = hi;
        cfg_set(cfg, p, v);
    }
}

void cfg_validate(sim_config* cfg){
    for(int i = 0; i < CFG_COUNT; i++){
        const cfg_param* p = &cfg_params[i];
        double v = cfg_get(cfg, p);
        if(v < p->min) cfg_set(cfg, p, p->min);
        else if(v > p->max) cfg_set(cfg, p, p->max);
    }
    // Max. Agenten deckelt die ganze Population (Start + Prey-Teilung), in jedem Modus.
    if(cfg->count_agents > cfg->agent_input_cap) cfg->count_agents = cfg->agent_input_cap;
    // Hive-Mind braucht im Everything-Mode nichts: dort sieht jedes Netz ohnehin alle Agenten.
    if(cfg->everything_mode) cfg->rule_hive_mind = false;
    if(cfg->ppo) cfg->use_critic = true;   // PPO braucht den Critic
    // Everything-Mode: die Hidden-Weite wird mindestens auf die Input-Groesse angehoben, damit
    // alle Agenten-Slots das Netz durchlaufen koennen.
    if(cfg->everything_mode){
        int input = cfg_nn_input(cfg);
        if(cfg->nn_hidden < input) cfg->nn_hidden = input;
    }
    if(cfg->hunter_count >= cfg->count_agents) cfg->hunter_count = cfg->count_agents - 1;
    if(cfg->rl_n_step > cfg->max_steps_per_epoch) cfg->rl_n_step = cfg->max_steps_per_epoch;
    if(cfg->grow_max_hidden < cfg->nn_hidden && !cfg->everything_mode) cfg->grow_max_hidden = cfg->nn_hidden;
    if(cfg->grow_max_memory < cfg->nn_memory) cfg->grow_max_memory = cfg->nn_memory;
    if(cfg->grow_max_layers < cfg->nn_layers) cfg->grow_max_layers = cfg->nn_layers;
}

int cfg_validate_report(sim_config* cfg, wchar_t* out, int out_size){
    sim_config before = *cfg;
    cfg_validate(cfg);
    int changed = 0, len = 0;
    if(out_size > 0) out[0] = L'\0';
    for(int i = 0; i < CFG_COUNT; i++){
        const cfg_param* p = &cfg_params[i];
        double old_v = cfg_get(&before, p), new_v = cfg_get(cfg, p);
        if(old_v == new_v) continue;
        changed++;
        if(out_size > 0 && len < out_size - 1){
            int n = swprintf(out + len, (size_t)(out_size - len), L"%ls%ls: %g \u2192 %g", changed > 1 ? L"; " : L"", p->label, old_v, new_v);
            if(n > 0) len += n; else len = out_size - 1;
        }
    }
    return changed;
}

double cfg_automation_value(const cfg_automation* au, double start, int epoch){
    if(au->end_epoch <= 1) return au->max_value;
    double t = (double)(epoch - 1) / (double)(au->end_epoch - 1);
    if(t <= 0.0) return start;
    if(t >= 1.0) return au->max_value;
    double bend = au->bend < 0.02 ? 0.02 : (au->bend > 0.98 ? 0.98 : au->bend);
    double k = log(bend) / log(0.5);
    return start + (au->max_value - start) * pow(t, k);
}

bool cfg_automatable(const cfg_param* p){
    return p != NULL && p->type != CFG_T_BOOL && p->apply != CFG_RESTART;
}

int cfg_automation_candidates(const cfg_param** out, int max_count){
    static const char* top[] = {
        "hunter_starve_factor", "prey_split_steps", "max_speed_hunter", "max_speed_prey", "hunter_agility", "prey_agility",
        "sight_radius", "hunter_sight_factor", "action_std", "actor_lr", "shaping_reward", "catch_reward", "step_reward",
        "mutation_strength", "rl_gamma", "max_steps_per_epoch", "hof_epoch_probability", "wall_penalty"
    };
    int n = 0;
    for(int k = 0; k < (int)(sizeof(top) / sizeof(top[0])) && n < max_count; k++){
        const cfg_param* p = cfg_param_find(top[k]);
        if(cfg_automatable(p)) out[n++] = p;
    }
    for(int i = 0; i < CFG_COUNT && n < max_count; i++){
        const cfg_param* p = &cfg_params[i];
        if(!cfg_automatable(p)) continue;
        bool seen = false;
        for(int j = 0; j < n; j++) seen = seen || out[j] == p;
        if(!seen) out[n++] = p;
    }
    return n;
}

bool cfg_load_file(sim_config* cfg, const char* path){
    FILE* f = fopen(path, "r");
    if(f == NULL) return false;
    char line[256];
    cfg->auto_count = 0;
    while(fgets(line, sizeof(line), f)){
        // Automatisierung: auto=<key>,<max>,<end_epoch>,<bend>
        if(strncmp(line, "auto=", 5) == 0){
            char key[40];
            double max_value, bend;
            int end_epoch;
            if(cfg->auto_count < CFG_AUTO_MAX && sscanf(line + 5, "%39[^,],%lf,%d,%lf", key, &max_value, &end_epoch, &bend) == 4
               && cfg_automatable(cfg_param_find(key))){
                cfg_automation* au = &cfg->autos[cfg->auto_count++];
                snprintf(au->key, sizeof(au->key), "%s", key);
                au->max_value = max_value;
                au->end_epoch = end_epoch < 2 ? 2 : end_epoch;
                au->bend = bend;
            }
            continue;
        }
        char* eq = strchr(line, '=');
        if(line[0] == '#' || eq == NULL) continue;
        *eq = '\0';
        // Alte Schluessel aus Presets/Configs vor dem GRU/PBT-Umbau weiter verstehen.
        if(strcmp(line, "action_std_cutoff_epoch") == 0) strcpy(line, "step_ramp_epochs");
        const cfg_param* p = cfg_param_find(line);
        if(p == NULL) continue;
        double v;
        if(cfg_parse(p, eq + 1, &v)) cfg_set(cfg, p, v);
    }
    fclose(f);
    cfg_validate(cfg);
    return true;
}

bool cfg_save_file(const sim_config* cfg, const char* path){
    FILE* f = fopen(path, "w");
    if(f == NULL) return false;
    for(int i = 0; i < CFG_COUNT; i++){
        const cfg_param* p = &cfg_params[i];
        fprintf(f, "%s=", p->key);
        double v = cfg_get(cfg, p);
        if(p->type == CFG_T_DOUBLE) fprintf(f, "%g", v);
        else fprintf(f, "%d", (int)v);
        fprintf(f, "\n");
    }
    for(int k = 0; k < cfg->auto_count; k++){
        const cfg_automation* au = &cfg->autos[k];
        fprintf(f, "auto=%s,%g,%d,%g\n", au->key, au->max_value, au->end_epoch, au->bend);
    }
    fclose(f);
    return true;
}

int cfg_list_presets(char names[][64], int max_count){
    _mkdir(PRESET_DIR);
    char pattern[256];
    snprintf(pattern, sizeof(pattern), "%s/*.cfg", PRESET_DIR);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if(h == INVALID_HANDLE_VALUE) return 0;
    int count = 0;
    do {
        if(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        const char* dot = strrchr(fd.cFileName, '.');
        size_t len = dot != NULL ? (size_t)(dot - fd.cFileName) : strlen(fd.cFileName);
        if(len == 0 || len >= 64 || count >= max_count) continue;
        memcpy(names[count], fd.cFileName, len);
        names[count][len] = '\0';
        count++;
    } while(FindNextFileA(h, &fd));
    FindClose(h);
    qsort(names, (size_t)count, 64, (int (*)(const void*, const void*))strcmp);
    return count;
}

static void preset_path(const char* name, char* out, int size){
    snprintf(out, (size_t)size, "%s/%s.cfg", PRESET_DIR, name);
}

// Ein Preset ist eine vollstaendige Beschreibung: fehlende Schluessel (z. B. Parameter, die es beim Speichern noch
// nicht gab) bekommen ihren Standardwert statt den Wert des vorher geladenen Presets.
bool cfg_load_preset(sim_config* cfg, const char* name){
    char path[256];
    preset_path(name, path, sizeof(path));
    sim_config loaded;
    cfg_defaults(&loaded);
    if(!cfg_load_file(&loaded, path)) return false;
    *cfg = loaded;
    return true;
}

bool cfg_save_preset(const sim_config* cfg, const char* name){
    _mkdir(PRESET_DIR);
    char path[256];
    preset_path(name, path, sizeof(path));
    return cfg_save_file(cfg, path);
}

void gui_state_load(char* last_preset, int size){
    last_preset[0] = '\0';
    FILE* f = fopen(GUI_STATE_FILE, "r");
    if(f == NULL) return;
    char line[256];
    while(fgets(line, sizeof(line), f)){
        if(strncmp(line, "last_preset=", 12) == 0){
            char* value = line + 12;
            value[strcspn(value, "\r\n")] = '\0';
            snprintf(last_preset, (size_t)size, "%s", value);
        }
    }
    fclose(f);
}

void gui_state_save(const char* last_preset){
    FILE* f = fopen(GUI_STATE_FILE, "w");
    if(f == NULL) return;
    fprintf(f, "last_preset=%s\n", last_preset);
    fclose(f);
}

// ===== Hilfetexte (Tooltips im Startfenster) =====

typedef struct { const char* key; const wchar_t* text; } cfg_help_entry;

static const cfg_help_entry cfg_help[] = {
    {"evo_mode", L"Schaltet auf den Evolutions-Modus um: eigene Welt ohne Backprop. Agenten haben Gene und ein eigenes Netz, gelernt wird nur ueber Geburt, Mutation und Tod. Das Fenster zeigt dann nur die passenden Parameter."},
    {"count_agents", L"Anzahl Agenten zu Beginn jeder Epoche (Hunter + Preys)."},
    {"hunter_count", L"Wie viele der Startagenten Hunter sind; der Rest sind Preys."},
    {"hunter_starve_factor", L"Ein Hunter verhungert, wenn er laenger als dieser Faktor x Prey-Teilungszeit nichts faengt. 0 = Hunter verhungern nie."},
    {"hunter_starve_penalty", L"Negativer Reward, den ein Hunter beim Verhungern bekommt."},
    {"hunter_starve_ramp", L"Die Hungergrenze wird ueber so viele Epochen von grosszuegig auf den eingestellten Wert verschaerft, damit anfangs nicht alle verhungern."},
    {"hunter_birth_catches", L"Nach so vielen Faengen teilt sich ein Hunter; das Kind bekommt ein mutiertes Netz. 0 = Hunter vermehren sich nicht."},
    {"hunter_max", L"Hoechstzahl Hunter einschliesslich Nachwuchs (feste Plaetze im Speicher)."},
    {"everything_mode", L"Statt der 32 naechsten Nachbarn sieht jedes Netz alle Agenten an festen Eingangs-Plaetzen. Macht die Netze viel groesser."},
    {"agent_input_cap", L"Hoechstzahl Agenten inklusive Prey-Teilung. Im Everything-Mode zugleich die Zahl der Eingangs-Plaetze."},
    {"epochs", L"Wie viele Epochen das Training bzw. die Evolution laeuft."},
    {"render_start_epoch", L"Ab dieser Epoche wird die Arena gezeichnet; davor laeuft alles schnell ohne Bild. V schaltet jederzeit um."},
    {"sight_radius", L"Sichtweite der Preys in Weltlaengen-Einheiten. Hunter sehen diesen Wert x Sichtfaktor. Im Evolutions-Modus der Grundwert, den das Sicht-Gen multipliziert."},
    {"body_radius", L"Koerperradius der Agenten. Im Evolutions-Modus der Radius bei Groesse 1 (waechst mit Wurzel der Masse)."},
    {"border_length", L"Kantenlaenge der quadratischen Welt."},
    {"dt", L"Zeitschritt je Step: Weg je Step = Geschwindigkeit x DT."},
    {"eat_tolerance", L"Abstand, ab dem ein Hunter ein Prey faengt. Im Evolutions-Modus auch die Paarungs-Reichweite (mit der Koerpergroesse skaliert)."},
    {"hunter_agility", L"Wie stark ein Hunter seine Geschwindigkeit je Step aendern kann (0..1, Anteil der Hoechstgeschwindigkeit). Evolution: Grundwert, den Muskel- und Groessen-Gen veraendern."},
    {"prey_agility", L"Wie stark ein Prey seine Geschwindigkeit je Step aendern kann (0..1). Evolution: Grundwert fuer Muskel- und Groessen-Gen."},
    {"max_speed_hunter", L"Hoechstgeschwindigkeit der Hunter bei vollem Speicher. Evolution: Grundwert; Muskel und Groesse veraendern ihn. Mit Energie-Regel bzw. in Evolution sinkt das nutzbare Hoechsttempo linear mit dem Speicherfuellstand. RL-Sprint und Gelaende wirken zusaetzlich."},
    {"max_speed_prey", L"Hoechstgeschwindigkeit der Preys bei vollem Speicher. Evolution: Grundwert; Muskel und Groesse veraendern ihn. Mit Energie-Regel bzw. in Evolution sinkt das nutzbare Hoechsttempo linear mit dem Speicherfuellstand."},
    {"hunter_sight_factor", L"Sichtweite der Hunter = Sichtweite x diesem Faktor."},
    {"start_steps_per_epoch", L"Laenge der ersten Epoche in Steps."},
    {"max_steps_per_epoch", L"Laenge der Epochen nach dem Hochlaufen in Steps (endet frueher, wenn alle Preys gefangen sind)."},
    {"step_ramp_epochs", L"Die Epochenlaenge waechst linear von 'Steps Epoche 1' bis zu dieser Epoche auf 'Max Steps'."},
    {"prey_split_steps", L"Ein ueberlebendes Prey teilt sich nach so vielen Steps (Klon mit dem Netz seiner Sippe). 0 = keine Teilung."},
    {"prey_offspring_bonus", L"Fitness-Bonus je Nachkomme fuer die Auswahl der Prey-Sippen (Score + Bonus x Nachkommen)."},
    {"sippen_min_agents", L"Mindestzahl Preys je Sippe; daraus ergibt sich, wie viele Prey-Sippen (Netze) es gibt."},
    {"hunter_sippen_min", L"Mindestzahl Hunter je Sippe; 1 = jeder Hunter hat ein eigenes Netz."},
    {"stichproben_groesse", L"So viele Epochen werden gesammelt, bevor die Sippen verglichen und die schwaechsten ersetzt werden."},
    {"merz_faktor", L"Anteil der Sippen, die bei jeder Auswahl durch Kopien der besten ersetzt werden."},
    {"mutation_strength", L"Startwert: wie stark kopierte Netze verrauscht werden. Jede Sippe mutiert ihren Wert selbst (PBT)."},
    {"hof_epoch_probability", L"Wahrscheinlichkeit, dass eine Epoche gegen gespeicherte fruehere Gegner (Hall of Fame) gespielt wird, damit nichts verlernt wird."},
    {"step_reward", L"Reward je Step: Preys bekommen ihn fuers Ueberleben, Hunter zahlen ihn als Zeitdruck."},
    {"catch_reward", L"Reward fuer einen Fang (Hunter +, gefangenes Prey -)."},
    {"catch_team_share", L"Anteil des Fang-Rewards fuer andere Hunter, die das Prey im Moment des Fangs sehen (nur ohne gemeinsamen Team-Reward)."},
    {"rarity_bonus", L"Zusatz-Reward fuer spaete Faenge, wenn schon viele Preys gefangen sind (die letzten sind schwerer). Preys zahlen umgekehrt mehr, wenn sie frueh gefangen werden."},
    {"first_contact_bonus", L"Zusatz-Reward, wenn ein Hunter ein Prey beim ersten Sichtkontakt faengt (Preys zahlen ihn entsprechend)."},
    {"assist_bonus", L"Zusatz-Reward fuer den Faenger je anderem Hunter, der das Prey vorher gesehen hat (Teamarbeit)."},
    {"assist_cap", L"Hoechstzahl mitzaehlender Helfer beim Assist-Bonus."},
    {"wall_penalty", L"Strafe, wenn ein Agent gegen die Wand laeuft (je blockiertem Weg)."},
    {"shaping_reward", L"Hilfs-Reward fuers Annaehern (Hunter) bzw. Entfernen (Preys), potentialbasiert. 0 = aus."},
    {"nn_hidden", L"Breite des Encoders (Neuronen je Schicht) beim Start. Evolution: Startform der Zufallsnetze, danach mutiert sie."},
    {"nn_layers", L"Anzahl Encoder-Schichten beim Start. Evolution: Startform, danach mutiert die Schichtzahl mit (Form-Gen)."},
    {"nn_memory", L"Breite des GRU-Gedaechtnisses beim Start. Evolution: Startform, danach mutiert sie."},
    {"grow_every_epochs", L"Alle N Epochen wachsen alle Netze (Net2Net, Verhalten bleibt erhalten). 0 = kein Wachstum."},
    {"grow_hidden_step", L"Um so viele Neuronen waechst der Encoder je Wachstum."},
    {"grow_memory_step", L"Um so viele Neuronen waechst das GRU je Wachstum."},
    {"grow_max_hidden", L"Encoder waechst hoechstens bis zu dieser Breite."},
    {"grow_max_memory", L"GRU waechst hoechstens bis zu dieser Breite. Aendern startet das Training neu."},
    {"grow_max_layers", L"Hoechstzahl Encoder-Schichten beim Wachsen."},
    {"grow_on_plateau", L"Netze wachsen, wenn eine Gruppe im Anker-Test nicht mehr besser wird (statt nach festem Takt)."},
    {"pbt_architecture", L"Jede Sippe hat ihre eigene Netzform; die Auswahl entscheidet ueber Wachsen und Schrumpfen. Ohne Checkpoint-Laden."},
    {"arch_mutation_prob", L"Wahrscheinlichkeit, dass eine kopierte Sippe ihre Netzform aendert (mit PBT Netz-Architektur)."},
    {"anchor_eval_every", L"Alle N Epochen werden die Netze gegen eingefrorene Gegner getestet (Fortschritts-Mass). 0 = aus."},
    {"anchor_eval_steps", L"Laenge eines Anker-Tests in Steps."},
    {"plateau_window", L"Wie viele Anker-Tests verglichen werden, um ein Plateau zu erkennen."},
    {"plateau_min_gain", L"Mindest-Fortschritt im Anker-Test; darunter gilt die Gruppe als stagnierend."},
    {"rl_n_step", L"N-Step bzw. GAE-Fenster: wie viele Steps Reward in einen Lernschritt eingehen (ohne Critic der Blick in die Zukunft). Startwert, jede Sippe mutiert ihn."},
    {"gae_lambda", L"Mischung der Zeithorizonte im GAE (mit Critic). Naeher an 1 = weiter vorausschauen, aber verrauschter."},
    {"critic_hidden", L"Encoder-Breite des Critic-Netzes (schaetzt den Wert einer Situation)."},
    {"critic_memory", L"GRU-Breite des Critic-Netzes."},
    {"critic_norm_rate", L"Wie schnell sich die Normierung der Critic-Ziele anpasst (PopArt). 0 = keine Normierung."},
    {"critic_huber", L"Fehler des Critic ueber so vielen Standardabweichungen zaehlen nur linear (Huber), damit Ausreisser nicht dominieren."},
    {"ppo", L"PPO-Training statt einfachem Policy-Gradient: sammelt Entscheidungen und lernt mehrfach in kleinen, begrenzten Schritten. Schaltet den Critic ein."},
    {"ppo_rollout", L"PPO lernt spaetestens, wenn ein Agent so viele Entscheidungen gesammelt hat."},
    {"ppo_batch", L"PPO lernt, sobald eine Rolle so viele Entscheidungen gesammelt hat."},
    {"ppo_minibatches", L"In so viele Teile wird ein PPO-Batch je Durchgang zerlegt."},
    {"ppo_epochs", L"So oft lernt PPO aus demselben Batch."},
    {"ppo_clip", L"PPO begrenzt, wie stark sich eine Entscheidung je Update aendern darf (0.2 = +-20 %)."},
    {"use_critic", L"Ein eigenes Critic-Netz schaetzt den Wert der Situation; die Policy lernt dann aus Vorteil statt rohem Reward."},
    {"action_repeat", L"Ein Netz entscheidet nur alle N Steps; dazwischen wird die letzte Entscheidung wiederholt. Schneller, groebere Steuerung."},
    {"role_shared_nets", L"Alle Hunter teilen ein Netz und alle Preys eines (keine Sippen, keine Auswahl innerhalb der Arena)."},
    {"hunter_team_reward", L"Jeder Hunter bekommt den Fang-Reward, egal wer faengt: Treiben und Abschneiden lohnt sich wie selbst fangen."},
    {"pop_size", L"Anzahl parallel laufender Arenen fuer Auswahl zwischen ganzen Arenen (headless). 1 = aus."},
    {"pop_every", L"Alle N Epochen werden die Arenen verglichen."},
    {"pop_fraction", L"Anteil der schwaechsten Arenen, die durch Kopien der besten ersetzt werden."},
    {"sticky_slots", L"Ein gesehener Nachbar behaelt seinen Eingangs-Platz, solange er sichtbar ist, statt jeden Step neu sortiert zu werden."},
    {"bptt_steps", L"BPTT-Fenster: wie viele Steps das Gedaechtnis rueckwirkend lernt. Laenger = laengerfristiges Erinnern, mehr Rechenzeit. Startwert, mutiert."},
    {"rl_gamma", L"Abzinsung zukuenftiger Rewards (naeher an 1 = weitsichtiger). Startwert, jede Sippe mutiert ihn."},
    {"actor_lr", L"Lernrate der Policy (Adam). Startwert, jede Sippe mutiert sie."},
    {"adam_batch", L"So viele Samples werden gesammelt, bevor Adam einen Schritt macht. Startwert, mutiert."},
    {"adam_beta1", L"Adam: Gedaechtnis fuer die Gradienten-Richtung (Momentum). Startwert, mutiert."},
    {"adam_beta2", L"Adam: Gedaechtnis fuer die Gradienten-Groesse. Startwert, mutiert."},
    {"adam_eps", L"Adam: kleine Zahl gegen Division durch null."},
    {"action_std", L"Erkundung: Staerke des Zufallsrauschens auf die Bewegung. Startwert, jede Sippe mutiert ihn."},
    {"advantage_clip", L"Normierte Vorteile werden auf +-diesen Wert begrenzt (gegen Ausreisser)."},
    {"grad_clip", L"Gradienten werden auf diese Norm begrenzt (gegen explodierende Updates). Startwert, mutiert."},
    {"output_init_scale", L"Groesse der Zufallsgewichte der Ausgabeschicht bei neuen Netzen (klein = anfangs ruhige Bewegung)."},
    {"direction_reg", L"Zieht die Ausgabe zurueck in den Einheitskreis, wenn das Netz ueber die Hoechstgeschwindigkeit hinaus will."},
    {"advantage_ema", L"Wie schnell sich die Skala der Vorteile anpasst. Startwert, mutiert."},
    {"action_z_clip", L"Begrenzt, wie weit eine gewaehlte Aktion (in Standardabweichungen) vom Mittel entfernt zaehlt."},
    {"pbt_perturb", L"Faktor, mit dem PBT Hyperparameter einer kopierten Sippe nach oben oder unten verschiebt."},
    {"pbt_init_spread", L"Wie weit die Hyperparameter der Sippen beim Start um die eingestellten Werte gestreut werden."},
    {"rule_cave", L"Regel: Hoehlen, in denen Agenten unsichtbar sind."},
    {"cave_count", L"Anzahl Hoehlen (je Epoche zufaellig verteilt)."},
    {"cave_radius", L"Hoehlenradius als Anteil der Kantenlaenge."},
    {"crossover_mix", L"Sexuelle Fortpflanzung der Sippen: wie stark die Mischung der Elternnetze streut."},
    {"rule_energy", L"Regel: Das Hoechsttempo beider Arten skaliert linear mit ihrem Speicherfuellstand. Hunter sprinten ueber Normaltempo und verbrauchen dabei Energie, sonst erholt sie sich. Preys verbrauchen im RL-Modus derzeit keine Energie."},
    {"energy_dash_factor", L"Hunter-Sprint: Hoechsttempo bei vollem Speicher = Normalgeschwindigkeit x diesem Faktor; bei weniger Energie entsprechend geringer."},
    {"energy_drain", L"Energieverbrauch je Step beim Sprinten (je Anteil ueber Normaltempo)."},
    {"energy_regen", L"Energie-Erholung je Step."},
    {"rule_sexual_reproduction", L"Regel: sexuelle Fortpflanzung der Sippen. Eine ersetzte Sippe bekommt eine Mischung aus zwei guten Elternnetzen und deren Hyperparametern statt einer Kopie."},
    {"rule_hive_mind", L"Regel: alle Hunter werden von einem gemeinsamen Netz gesteuert, das alle ihre Eingaben auf einmal sieht."},
    {"rule_height_map", L"Regel: weiche Huegel bremsen; die Agenten sehen die Hoehe."},
    {"hill_count", L"Anzahl Huegel."},
    {"hill_slowdown", L"Bremsung auf einem Gipfel (0.5 = halbe Geschwindigkeit)."},
    {"save_every_epochs", L"Alle N Epochen wird ein Checkpoint der Netze gespeichert."},
    {"evo_epoch_steps", L"Steps je Epoche: nach jeder Epoche kommt eine Log-Zeile, ein Dashboard-Punkt und Automatisierungen greifen."},
    {"evo_mate_output", L"An: jedes Netz bekommt einen dritten Ausgang fuer Paarung. Sein tanh-Ausgabewert wird mit Faktor 64 verstaerkt, damit auch kleine Startnetze die Flanke vom niedrigen Bereich (0..0.1) in den hohen Bereich (0.9..1) erreichen koennen. Die Flanke merkt den Fortpflanzungswunsch bis zu einer Geburt vor; dauerhaft hohe Signale loesen keine weiteren Geburten aus. Zusaetzlich gelten Fruchtbarkeits-Zeit, Energie-Schwelle und bei sexuellen Agenten ein passender Partner. Aus: die Gene entscheiden ohne Netz-Ausgang. Aendert die Netzform, gilt daher erst nach einem Neustart."},
    {"evo_migration_balance", L"Schaltet die migrationsbasierte Populations-Balance ein oder aus. Bei jedem Zuwanderer wird ein festes Aenderungsbudget von 1 % zufaellig auf Gras-zu-Energie, Beute-zu-Energie, Tempo und Wendigkeit beider Arten, Beutegroessen-Grenze und Zuwanderer-Startenergie verteilt. Tempo und Energie-Umwandlung werden dabei bezogen auf ihre Werte beim Einschalten additiv verschoben, nicht exponentiell. Die aktuell kleinere Population wird beguenstigt; die Werte bleiben fuer den Rest des Laufs verschoben. Automatisierungen dieser acht Werte pausieren bei eingeschalteter Balance. Die beiden Schalter \"Zuwanderung veraendert die Welt\" und \"... jeden Wert einzeln\" bleiben fuer alle nicht ueberlappenden Werte aktiv; fuer die acht Balance-Werte hat diese Balance Vorrang. Andere Automatisierungen laufen weiter."},
    {"evo_genetic_mutation", L"An: die acht Werte dieser Gruppe (Gewichts-Mutationen, Schrittweite, Verbindungs-Mutationen, Formmutation, Neuronen je Formmutation, Rauschen auf neue Neuronen, Hebb-Mutationsschritt, Hebb-Gewichtsgrenze) werden Gene. Die eingestellten Werte sind dann nur die Startwerte; jeder Agent erbt seine eigenen und sie mutieren bei jeder Geburt mit einem Faktor (log-normal, Staerke = Mutations-Gen). So kann die Evolution selbst herausfinden, wie stark sie mutiert und wie stark im Leben gelernt wird. Ein Startwert 0 wird dabei zu einem kleinen Mindestwert, damit sich das Gen ueberhaupt veraendern kann. Aus: die Werte gelten fest fuer alle (wie bisher)."},
    {"evo_invest_output", L"An: jedes Netz bekommt einen weiteren Ausgang \"Investition\". Er bestimmt, welchen Anteil seiner Energie ein Agent bei einer Geburt ans Kind gibt (-1 .. +1 wird zu 2 % .. 95 %, derselbe Bereich wie beim Gen). Das Gen \"Investition\" wird dann nicht mehr benutzt. So kann das Netz je nach Lage entscheiden, z. B. viel geben, wenn es satt ist, wenig, wenn Hunter nah sind. Die Mindest-Geburtsenergie gilt weiter: ist das Angebot zu klein, findet keine Geburt statt. Aus: das Gen entscheidet. Aendert die Netzform, gilt daher erst nach einem Neustart."},
    {"evo_wrap", L"An: keine Waende. Wer an einer Seite hinauslaeuft, kommt auf der gegenueberliegenden wieder herein (Torus); es gibt keine Ecken, in die Agenten gedraengt werden koennen. Gras, Sicht und Abstaende laufen ueber den Rand. Aus: feste Waende."},
    {"evo_isolated_quarters", L"An: vier raeumlich und biologisch getrennte Viertelwelten. Der Torus gilt bei eingeschaltetem Torus-Schalter fuer jedes Viertel einzeln. Mindest- und Hoechstpopulation werden auf vier verteilt, auch die Reste; die harte Hoechstgrenze hat Vorrang. Migrations-Balance und Welt-Drift wirken lokal, die Cluster-Analyse umfasst alle Viertel. Aus: bisherige gemeinsame Welt. Aenderung erfordert Neustart."},
    {"evo_reset_epochs", L"An: Gras, Positionen und Energie werden jede Epoche neu gesetzt (Gene und Netze bleiben). Aus: eine durchlaufende Welt."},
    {"evo_start_prey", L"Anzahl zufaelliger Preys am Anfang."},
    {"evo_start_hunters", L"Anzahl zufaelliger Hunter am Anfang."},
    {"evo_min_prey", L"Faellt die Prey-Zahl darunter, wandern Preys zu. Stetige Gene und Netzform erhalten unabhaengige Normalziehungen um einen lebenden Prey oder die Startwerte (Staerke: Mutations-Gen, danach Rundung und Grenzen). 0 schaltet die Zuwanderung aus."},
    {"evo_min_hunters", L"Faellt die Hunter-Zahl darunter, wandern Hunter zu. Stetige Gene und Netzform erhalten unabhaengige Normalziehungen um einen lebenden Hunter oder die Startwerte (Staerke: Mutations-Gen, danach Rundung und Grenzen). 0 schaltet die Zuwanderung aus."},
    {"evo_max_agents", L"Obergrenze fuer Geburten (lebende Agenten gesamt)."},
    {"evo_hunter_share", L"Hunter duerfen hoechstens diesen Anteil der Plaetze belegen, damit Preys immer nachkommen koennen."},
    {"evo_min_birth_energy", L"Ein Kind braucht mindestens diesen Anteil seines Energiespeichers, sonst findet keine Geburt statt (gegen winzige Kinder im Sekundentakt)."},
    {"evo_grid", L"Aufloesung des Grases: Zellen je Seite."},
    {"evo_grass_max", L"Energie einer voll bewachsenen, voll fruchtbaren Zelle."},
    {"evo_grass_growth", L"Logistisches Wachstum je Step: wie schnell Gras zur Kapazitaet nachwaechst."},
    {"evo_grass_seed", L"Aussaat je Step (Anteil der Kapazitaet), damit kahl gefressene Zellen wieder wachsen."},
    {"evo_noise_scale", L"Wie viele grosse Grasflecken je Seite (Grundfrequenz des Rauschens)."},
    {"evo_noise_octaves", L"Detailstufen des Rauschens; mehr = ausgefranstere Flecken."},
    {"evo_speck_amount", L"Staerke der kleinen, verstreuten Grastupfer zusaetzlich zu den grossen Flecken."},
    {"evo_fertile_threshold", L"Nur wo das Rauschen ueber diesem Wert liegt, waechst Gras. Hoeher = weniger, kleinere Weiden."},
    {"evo_grass_contrast", L"Die Fruchtbarkeit jeder Zelle wird hoch diesen Wert genommen. 1 = wie das Rauschen; 3 bis 5 = schwache Stellen fallen fast auf 0, starke bleiben: wenige, dichte Weideflecken."},
    {"evo_grass_cap", L"An: begrenzt den Grasvorrat der Karte auf \"Gras hoechstens\" x Bedarf. Bedarf = Max. Agenten gesamt x Energiespeicher / Gras -> Energie. Auch die Fruchtbarkeitsgrenze jeder Zelle fuer Wachstum und Aussaat wird proportional gesenkt. Gras waechst dennoch laufend nach: die Grenze ist keine feste Populationsgrenze. Startenergie, Zuwanderung und Epochen-Reset bringen ebenfalls Energie. Aus = unveraendertes Wachstum. Bei Gras -> Energie 0 ist die Grenze nicht aktiv."},
    {"evo_grass_cap_share", L"Grasvorrat als Anteil des Bedarfs fuer \"Max. Agenten gesamt\" volle Agenten der Groesse 1: 0.5 entspricht der Haelfte davon. Auch Wachstum und Aussaat werden proportional zur abgesenkten Fruchtbarkeitsgrenze reduziert; kleiner = weniger Vorrat und Nachwuchs."},
    {"evo_grass_normalize", L"An: die Fruchtbarkeit wird so skaliert, dass die staerkste Stelle der Karte genau die volle Gras-Energie je Zelle hat (das Rauschen allein erreicht selten mehr als 70 %). Zusammen mit dem Kontrast: wenige Flecken mit voller Energie."},
    {"evo_graze_move_penalty", L"Grasen kostet Ruhe: gefressen wird Grasen-je-Step x (1 - Wert x Tempo/Hoechsttempo). 0 = Tempo egal; 1 = bei Hoechsttempo nichts, bei halbem Tempo die Haelfte. Macht Herumrasen ueber Weiden nutzlos. Im leichten Start gilt die Regel noch nicht und waechst im Uebergang auf volle Staerke."},
    {"evo_graze_dwell", L"Ein Prey frisst erst nach so vielen Steps auf derselben Weide. Die Weide umfasst den Koerperradius beim Betreten; solange der Koerper sie ueberlappt, zaehlt die Zeit weiter. Wer sie verlaesst, faengt von vorn an. 0 = sofort. Im leichten Start gilt die Regel noch nicht und waechst im Uebergang auf volle Staerke."},
    {"evo_speed_range", L"Hoechsttempo eines Agenten mit Muskel-Gen 1 als Vielfaches seines Grundtempos (Muskel 0 = 0.5-fach, dazwischen linear; Masse wirkt zusaetzlich). 1.5 = bisher. Groesser erlaubt Sprinter; Bewegung kostet ~ Tempo^2, also sehr teuer."},
    {"evo_crowding", L"Weiche Populationsgrenze: alle Kosten je Step x (1 + Wert x (Lebende der Art / Platzgrenze der Art)^2). Nahe der Grenze wird Leben teuer, sodass Futter und Geschick entscheiden, wer ueberlebt, statt der harte Deckel. 0 = aus. Im leichten Start gilt die Regel noch nicht und waechst im Uebergang auf volle Staerke."},
    {"evo_hunger_aging", L"Hungrige altern schneller: je Step altert ein Agent um 1 + Wert x (1 - Energie/Speicher) Steps. Wer satt ist, lebt laenger; schlechte Futtersucher sterben frueher, auch wenn sie nicht verhungern. 0 = aus. Im leichten Start gilt die Regel noch nicht und waechst im Uebergang auf volle Staerke."},
    {"evo_arch_step", L"Um so viele Neuronen waechst oder schrumpft ein Netz bei einer Formmutation (Encoder-Breite bzw. GRU); Schichten immer um 1."},
    {"evo_gene_rates", L"An: jedes Gen (alle Gen-Werte, Eingangszahl, Encoder-Breite, Schichten, GRU) bekommt eine eigene vererbte Mutationsrate, einen Faktor auf die Mutationsstaerke dieses Gens (Start 1). Stetige Gene: Faktor auf die Schrittweite; Schalter (sexuell, Gras-Praezision) und Eingangszahl: Faktor auf die Kipp-/Schrittwahrscheinlichkeit; Encoder-Breite, Schichten, GRU: Faktor auf deren Anteil der Formmutations-Wahrscheinlichkeit (Formmutation/3; mit Rate, Mindestbreite 1). Die Raten mutieren bei jeder Geburt und jeder Zuwanderung unabhaengig normalverteilt mit \"Mutation der Gen-Raten\" (Zuwanderer nutzen die Raten auch fuer ihre Streuung). Bereich der Raten 0.01 .. 20. Aus: Verhalten wie bisher."},
    {"evo_lineage", L"An: nach jeder Epoche (bzw. jeder n-ten) werden die genetischen Cluster beider Arten berechnet und als kompakte Zeile je Cluster festgehalten (Groesse, mittlere Gene, Hex-Name, Anteil der Vorfahren je Linie). Daraus entsteht die Ansicht \"Abstammung\" (Rechtsklick auf leere Flaeche im Cluster-Fenster). Es werden keine Agenten gespeichert; der Verlauf liegt nur im Speicher und geht beim Neustart verloren. Kostet je Protokoll-Epoche eine Cluster-Analyse."},
    {"evo_lineage_every", L"Nur mit \"Abstammung protokollieren\": nur jede so vielte Epoche wird festgehalten (1 = jede). Bei sehr langen Laeufen verdoppelt sich der Abstand automatisch, wenn der Speicher voll ist (2048 Eintraege je Art)."},
    {"evo_rate_mutation", L"Nur mit \"Eigene Mutationsrate je Gen\": Standardabweichung des normalverteilten Schritts (additiv, auf Rate 1 = unveraendert bezogen), mit dem jede Gen-Rate bei jeder Geburt bzw. Zuwanderung mutiert. Die Raten selbst haben keine eigene Rate (kein rekursives Wachstum). 0 = Raten bleiben wie vererbt."},
    {"evo_arch_noise", L"Neue Neuronen sind zuerst Kopien bestehender (Verhalten bleibt). Damit sie etwas Eigenes lernen koennen, bekommen ihre Eingangsgewichte Rauschen: diesen Wert x Schrittweite der Gewichts-Mutation. 0 = exakte Kopien (bleiben oft fuer immer Zwillinge)."},
    {"evo_hunter_pumping", L"An: jeder Hunter hat einen zusaetzlichen vererbten Netzausgang fuer die aktuelle Koerpergroesse (0..1 entspricht Masse 0.2..5). Das Groessen-Gen bleibt vererbt; die aktuelle Groesse bestimmt Physik und Kapazitaet. Beim Groessenwechsel bleibt gespeicherte Energie erhalten, auch oberhalb der neuen Kapazitaet. Neustart erforderlich."},
    {"evo_prey_size_neurons", L"An: die Groesse jedes Preys begrenzt seine gesamte Neuronenzahl. Gezaehlt werden Eingaben + Encoder-Breite x Schichten + GRU-Zustaende + Ausgaenge (nicht Gewichte oder einzelne GRU-Gates). Das Budget wird zwischen den beiden Grenzwerten linear interpoliert und abgerundet. Bei Geburt und Zuwanderung werden Eingaben und Netzform bei Bedarf gekuerzt. Hunter sind nicht betroffen. Neustart erforderlich."},
    {"evo_prey_neurons_min", L"Neuronengrenze fuer Preys der minimalen Groesse 0.2; mindestens 11 fuer fuenf Pflicht-Eingaben, Encoder, GRU und bis zu vier Ausgaenge. Zwischen Groesse 0.2 und 5.0 wird linear interpoliert; Werte duerfen auch abfallen. Neustart erforderlich."},
    {"evo_prey_neurons_max", L"Neuronengrenze fuer Preys der maximalen Groesse 5.0; mindestens 11 fuer fuenf Pflicht-Eingaben, Encoder, GRU und bis zu vier Ausgaenge. Zwischen Groesse 0.2 und 5.0 wird linear interpoliert; Werte duerfen auch abfallen. Neustart erforderlich."},
    {"evo_quadrants", L"An: die Welt ist in vier Quadranten geteilt, jeder mit eigener Gras-Physik (eigene Felder Q1 bis Q4: Energie, Wachstum, Aussaat, Fleckenzahl, Sprenkel, Fruchtbarkeits-Schwelle, Kontrast, Wanderung). Die allgemeinen Gras-Werte gelten dann nicht. Q1 = oben links, Q2 = oben rechts, Q3 = unten links, Q4 = unten rechts. Unterschiedliche Lebensraeume koennen zu verschiedenen Anpassungen fuehren."},
    {"evo_q1_grass_max", L"Quadrant 1 (oben links): Energie einer voll bewachsenen, voll fruchtbaren Zelle in diesem Quadranten."},
    {"evo_q1_grass_growth", L"Quadrant 1 (oben links): Wie schnell Gras in diesem Quadranten nachwaechst (logistisch)."},
    {"evo_q1_grass_seed", L"Quadrant 1 (oben links): Aussaat je Step in diesem Quadranten, damit kahle Zellen wieder wachsen."},
    {"evo_q1_noise_scale", L"Quadrant 1 (oben links): Wie viele grosse Flecken je Weltseite (Grundfrequenz des Rauschens) in diesem Quadranten; klein = wenige grosse Weiden, gross = viele kleine."},
    {"evo_q1_speck_amount", L"Quadrant 1 (oben links): Staerke der kleinen, verstreuten Grastupfer in diesem Quadranten."},
    {"evo_q1_fertile_threshold", L"Quadrant 1 (oben links): Nur wo das Rauschen ueber diesem Wert liegt, waechst in diesem Quadranten Gras. Hoeher = weniger, kleinere Weiden."},
    {"evo_q1_grass_contrast", L"Quadrant 1 (oben links): Fruchtbarkeit hoch diesem Wert: 3 bis 5 = wenige dichte Flecken, dazwischen fast nichts."},
    {"evo_q1_shift_rate", L"Quadrant 1 (oben links): Wie stark Abgrasen die Flecken in diesem Quadranten verschiebt. 0 = Weiden bleiben ortsfest."},
    {"evo_q2_grass_max", L"Quadrant 2 (oben rechts): Energie einer voll bewachsenen, voll fruchtbaren Zelle in diesem Quadranten."},
    {"evo_q2_grass_growth", L"Quadrant 2 (oben rechts): Wie schnell Gras in diesem Quadranten nachwaechst (logistisch)."},
    {"evo_q2_grass_seed", L"Quadrant 2 (oben rechts): Aussaat je Step in diesem Quadranten, damit kahle Zellen wieder wachsen."},
    {"evo_q2_noise_scale", L"Quadrant 2 (oben rechts): Wie viele grosse Flecken je Weltseite (Grundfrequenz des Rauschens) in diesem Quadranten; klein = wenige grosse Weiden, gross = viele kleine."},
    {"evo_q2_speck_amount", L"Quadrant 2 (oben rechts): Staerke der kleinen, verstreuten Grastupfer in diesem Quadranten."},
    {"evo_q2_fertile_threshold", L"Quadrant 2 (oben rechts): Nur wo das Rauschen ueber diesem Wert liegt, waechst in diesem Quadranten Gras. Hoeher = weniger, kleinere Weiden."},
    {"evo_q2_grass_contrast", L"Quadrant 2 (oben rechts): Fruchtbarkeit hoch diesem Wert: 3 bis 5 = wenige dichte Flecken, dazwischen fast nichts."},
    {"evo_q2_shift_rate", L"Quadrant 2 (oben rechts): Wie stark Abgrasen die Flecken in diesem Quadranten verschiebt. 0 = Weiden bleiben ortsfest."},
    {"evo_q3_grass_max", L"Quadrant 3 (unten links): Energie einer voll bewachsenen, voll fruchtbaren Zelle in diesem Quadranten."},
    {"evo_q3_grass_growth", L"Quadrant 3 (unten links): Wie schnell Gras in diesem Quadranten nachwaechst (logistisch)."},
    {"evo_q3_grass_seed", L"Quadrant 3 (unten links): Aussaat je Step in diesem Quadranten, damit kahle Zellen wieder wachsen."},
    {"evo_q3_noise_scale", L"Quadrant 3 (unten links): Wie viele grosse Flecken je Weltseite (Grundfrequenz des Rauschens) in diesem Quadranten; klein = wenige grosse Weiden, gross = viele kleine."},
    {"evo_q3_speck_amount", L"Quadrant 3 (unten links): Staerke der kleinen, verstreuten Grastupfer in diesem Quadranten."},
    {"evo_q3_fertile_threshold", L"Quadrant 3 (unten links): Nur wo das Rauschen ueber diesem Wert liegt, waechst in diesem Quadranten Gras. Hoeher = weniger, kleinere Weiden."},
    {"evo_q3_grass_contrast", L"Quadrant 3 (unten links): Fruchtbarkeit hoch diesem Wert: 3 bis 5 = wenige dichte Flecken, dazwischen fast nichts."},
    {"evo_q3_shift_rate", L"Quadrant 3 (unten links): Wie stark Abgrasen die Flecken in diesem Quadranten verschiebt. 0 = Weiden bleiben ortsfest."},
    {"evo_q4_grass_max", L"Quadrant 4 (unten rechts): Energie einer voll bewachsenen, voll fruchtbaren Zelle in diesem Quadranten."},
    {"evo_q4_grass_growth", L"Quadrant 4 (unten rechts): Wie schnell Gras in diesem Quadranten nachwaechst (logistisch)."},
    {"evo_q4_grass_seed", L"Quadrant 4 (unten rechts): Aussaat je Step in diesem Quadranten, damit kahle Zellen wieder wachsen."},
    {"evo_q4_noise_scale", L"Quadrant 4 (unten rechts): Wie viele grosse Flecken je Weltseite (Grundfrequenz des Rauschens) in diesem Quadranten; klein = wenige grosse Weiden, gross = viele kleine."},
    {"evo_q4_speck_amount", L"Quadrant 4 (unten rechts): Staerke der kleinen, verstreuten Grastupfer in diesem Quadranten."},
    {"evo_q4_fertile_threshold", L"Quadrant 4 (unten rechts): Nur wo das Rauschen ueber diesem Wert liegt, waechst in diesem Quadranten Gras. Hoeher = weniger, kleinere Weiden."},
    {"evo_q4_grass_contrast", L"Quadrant 4 (unten rechts): Fruchtbarkeit hoch diesem Wert: 3 bis 5 = wenige dichte Flecken, dazwischen fast nichts."},
    {"evo_q4_shift_rate", L"Quadrant 4 (unten rechts): Wie stark Abgrasen die Flecken in diesem Quadranten verschiebt. 0 = Weiden bleiben ortsfest."},
    {"evo_shift_rate", L"Abgrasen verschiebt das Rauschen an der Stelle: abgefressene Flecken verschwinden und tauchen daneben neu auf. 0 = Weiden bleiben ortsfest."},
    {"evo_shift_diffusion", L"Glaettet die Verschiebung zwischen Nachbarzellen, damit ganze Flecken wandern statt einzelner Zellen."},
    {"evo_cost_base", L"Grundumsatz je Step bei Groesse 1; skaliert mit Masse^0.75 (grosse Tiere sind je kg sparsamer)."},
    {"evo_cost_move", L"Bewegungskosten je Step bei voller Grundgeschwindigkeit und Groesse 1; skaliert mit Masse x (Tempo/Grundtempo)^2. Sprinten ist teuer."},
    {"evo_cost_turn", L"Kosten fuer Beschleunigen und Lenken, je Geschwindigkeitsaenderung und Masse."},
    {"evo_cost_sight", L"Kosten je Step fuers Sehen; skaliert mit Sicht-Gen^2."},
    {"evo_cost_neuron", L"Kosten je Neuron und Step. Bremst unnoetig grosse Gehirne."},
    {"evo_capacity", L"Energiespeicher bei Groesse 1; waechst linear mit der Masse."},
    {"evo_start_energy", L"Startenergie der Agenten zu Beginn (und nach einem Welt-Reset) als Anteil ihres Energiespeichers."},
    {"evo_immigrant_energy", L"Mit diesem Anteil ihres Energiespeichers kommen Zuwanderer an. Diese Energie entsteht aus dem Nichts: kleiner = Zuwanderung hilft einer schwachen Art weniger. Liegt sie unter dem Schwellen-Gen, koennen frische Zuwanderer nicht direkt fortpflanzen."},
    {"evo_world_drift", L"An: jeder Zuwanderer verschiebt die Welt ein Stueck. Alle Werte, die kein Gen beruehrt (Gras-Energie, -Wachstum, -Aussaat, Wandern der Flecken, alle Kosten, Grasen, Gras -> Energie, Beute -> Energie, Koerperwert, Hoechstalter, Geburtsverlust, Beute-Groessengrenze), machen je Zuwanderer einen zufaelligen Schritt. Viel Zuwanderung = die Welt aendert sich schnell, keine Zuwanderung = sie bleibt, wie sie ist. Die eingestellten Werte bleiben stehen; die Welt rechnet mit Wert x Drift-Faktor (im Evo-Fenster zu sehen). Im Vier-Quadranten-Modus bekommen alle Quadranten denselben Faktor."},
    {"evo_world_drift_all", L"An: jeder Zuwanderer verschiebt ALLE Werte, die nicht genetisch bestimmt sind, und jeden fuer sich mit eigenem Zufallsschritt (82 Werte). Zusaetzlich zu den Werten des Schalters darueber: jeder Quadrant einzeln, Form des Gras-Rauschens (Flecken, Sprenkel, Schwelle, Kontrast, Glaettung), Grundtempo und Wendigkeit beider Arten, Sichtweite, Koerperradius, Fressreichweite, Tempo-Bereich, Energiespeicher, Start- und Zuwanderer-Energie, Mindestenergie des Kinds, Hunter-Anteil, Gedraenge, Hunger-Altern, Grasen-Regeln, Bewegungsrauschen und (ohne \"Mutation & Lernen als Gene\") die Mutations- und Lernwerte, Mutation der Gen-Raten. Gilt auch ohne den Schalter darueber. Werte mit 0 bleiben 0; nichts verlaesst seinen erlaubten Bereich."},
    {"evo_drift_strength", L"Groesse des Schritts je Zuwanderer: Standardabweichung, um die sich jeder Welt-Wert (im Logarithmus) aendert. 0.02 = etwa 2 % je Zuwanderer; 100 Zuwanderer ergeben etwa 20 %."},
    {"evo_drift_limit", L"Grenze der Drift: jeder Welt-Wert bleibt zwischen eingestellt / diesem Faktor und eingestellt x diesem Faktor. 1 = keine Drift."},
    {"evo_stagnation_window", L"Alle so viele Steps wird bewertet, ob sich die Population noch veraendert. Gezaehlt werden je Art alle Ereignisse im Fenster: Geburten, gefressen, verhungert, an Alter gestorben, Zuwanderer. Daraus: wie viele Steps ein Agent im Mittel lebt, bis ihn ein Ereignis trifft (Lebens-Steps / Ereignisse). Stagnation = dieser Wert / (\"voll bei\" x Hoechstalter), hoechstens 1; die Welt = Mittel beider Arten. Anzeige im Evo-Fenster, im Dashboard und im Log (Spalte stagnation)."},
    {"evo_stagnation_scale", L"Massstab der Stagnation als Anteil des Hoechstalters: kommt auf einen Agenten nur alle (Wert x Hoechstalter) Steps ein Ereignis (Geburt, Tod, Zuwanderung), ist die Stagnation seiner Art 1; bei der Haelfte davon 0.5. Mit 0.5 ist eine Art voll festgefahren, wenn jeder nur noch an Altersschwaeche stirbt und genau einmal ersetzt wird. Kleiner = die Welt gilt schneller als festgefahren. Das Evo-Fenster zeigt die gemessenen Steps je Ereignis."},
    {"evo_stagnation_threshold", L"Schwelle 0..1 (0.9 = 90 %). Liegt die Stagnation ueber diesem Wert, driftet die Welt am Ende des Fensters zusaetzlich, auch ganz ohne Zuwanderung. Braucht einen der beiden Schalter \"Zuwanderung veraendert ...\"."},
    {"evo_stagnation_drift", L"Staerke der zusaetzlichen Welt-Drift bei Stagnation: Schrittweite je Fenster bei Stagnation 1 (0.15 = etwa 15 % je Wert); an der Schwelle 0, dazwischen linear. Zum Vergleich: ein Zuwanderer bewegt die Welt um \"Welt-Drift je Zuwanderer\" (0.02). 0 = aus."},
    {"evo_graze_rate", L"So viel Gras kann ein Prey (Groesse 1) je Step insgesamt aus den vom Koerper bedeckten Zellen fressen; skaliert mit der Masse."},
    {"evo_graze_efficiency", L"Anteil der gefressenen Gras-Energie, der im Speicher ankommt. Ueber 1 erzeugt Energie aus dem Nichts. Was ueber den Speicher geht, wird gar nicht erst gefressen."},
    {"evo_catch_efficiency", L"Anteil der Beute-Energie (Energie + Koerperwert), den ein Hunter bekommt. Ueber 1 erzeugt Energie aus dem Nichts (z. B. 2 = doppelt). Was ueber den Speicher des Hunters geht, verfaellt."},
    {"evo_body_value", L"Energie, die ein Koerper der Groesse 1 als Beute zusaetzlich zu seinem Speicher wert ist (Fleisch)."},
    {"evo_birth_overhead", L"Anteil der Investition, der bei einer Geburt verloren geht."},
    {"evo_max_age", L"Nach so vielen Steps stirbt ein Agent an Altersschwaeche; haelt die Population in Bewegung."},
    {"evo_predation_size_ratio", L"Hunter koennen nur Preys bis zu dieser Masse x eigene Masse fressen. Gross werden schuetzt also. 0 = jede Groesse."},
    {"evo_mutation_start", L"Startwert des Mutations-Gens. Es bestimmt, wie stark Kinder von den Eltern abweichen, und mutiert selbst mit."},
    {"evo_weight_sigma", L"Groesse eines Gewichts-Mutationsschritts (Standardabweichung) und der Startwerte neuer Verbindungen."},
    {"evo_weight_mutations", L"Erwartete Gewichts-Mutationen je Geburt = Mutations-Gen x dieser Wert. Nur vorhandene Verbindungen und Biases werden veraendert."},
    {"evo_struct_mutations", L"Erwartete Verbindungs-Mutationen je Geburt = Mutations-Gen x dieser Wert; jede fuegt eine Verbindung hinzu oder entfernt eine (siehe Verdrahtungs-Gen)."},
    {"evo_connect_start", L"Anteil aller moeglichen Verbindungen, die ein Zufallsnetz am Anfang hat."},
    {"evo_wiring_start", L"Startwert des Verdrahtungs-Gens: Wahrscheinlichkeit, dass eine Verbindungs-Mutation eine Verbindung hinzufuegt statt entfernt. Mutiert selbst."},
    {"evo_cost_synapse", L"Kosten je Verbindung und Step. Macht duenne Verdrahtung attraktiv."},
    {"evo_hebb_start", L"Startwert des Hebb-Staerke-Gens: wie stark Verbindungen im Leben lernen. 0 = Evolution muss das Lernen erst entdecken."},
    {"evo_hebb_mut", L"Schrittweite, mit der die Hebb-Staerke bei Mutation wandert (bei Mutations-Gen 0.05)."},
    {"evo_hebb_clip", L"Hebb-Lernen haelt jedes Gewicht innerhalb +-dieser Grenze."},
    {"evo_arch_mutation", L"Wahrscheinlichkeit je Geburt, dass sich die Netzform aendert: +-1 Encoder-Neuron, GRU-Neuron oder Schicht (Verhalten bleibt dabei erhalten)."},
    {"evo_sexual_start", L"Anteil sexueller Startagenten und frischer Zuwanderer vor Mutation. Sexuelle brauchen einen Partner, ungeschlechtliche teilen sich. Bei jedem Zuwanderer kippt das Gen mit Wahrscheinlichkeit 0 bei Mutationsstaerke 0, sonst mit der Staerke begrenzt auf 1 bis 50 %."},
    {"evo_look_spread", L"Wie verschieden die Startagenten aussehen: die drei Aussehens-Gene (Ecken, Zacken, Farbton) streuen um diesen Wert um die Mitte. 0 = alle gleich. Das Aussehen wird vererbt und mutiert; Agenten sehen es bei ihren Nachbarn."},
    {"evo_tolerance_start", L"Startwert des Toleranz-Gens: ein sexueller Agent akzeptiert einen Partner nur, wenn dessen Aussehen hoechstens so weit von seinem bevorzugten Aussehen entfernt ist (beide muessen zustimmen). 2 = jeder ist recht; kleiner = waehlerischer. Das Gen evolviert; so koennen sich Arten trennen."},
    {"evo_threshold_start", L"Startwert des Schwellen-Gens: ein Agent wird fruchtbar, sobald seine Energie diesen Anteil seines Speichers erreicht. Das Gen wird vererbt und mutiert; jede Linie findet ihren eigenen Wert."},
    {"evo_invest_start", L"Startwert des Investitions-Gens: Anteil seiner aktuellen Energie, den ein Elternteil dem Kind gibt (viel = wenige starke Kinder, wenig = viele schwache). Das Gen wird vererbt und mutiert."},
    {"evo_fertility_prey", L"Startwert des Fruchtbarkeits-Gens der Preys: Steps nach Geburt bzw. letztem Kind, bis wieder fruchtbar."},
    {"evo_fertility_hunter", L"Startwert des Fruchtbarkeits-Gens der Hunter: Steps nach Geburt bzw. letztem Kind, bis wieder fruchtbar."},
    {"evo_init_scale", L"Groesse der Zufallsgewichte der Ausgabeschicht bei neuen Zufallsnetzen (groesser = lebhaftere Bewegung am Anfang)."},
    {"evo_action_noise", L"Zufallsrauschen auf jede Bewegung, damit gleiche Netze nicht exakt gleich handeln."},
    {"evo_baseline_steps", L"So lange wird gemessen, wie lange Zufallsnetze ueberleben (Basislinie fuer den leichten Start)."},
    {"evo_easy_target", L"Der leichte Start endet, wenn beide Arten so viel laenger ueberleben als die Zufalls-Basislinie (1.2 = 20 % laenger)."},
    {"evo_easy_cost_factor", L"Alle Kosten im leichten Start x diesem Faktor."},
    {"evo_easy_grass_factor", L"Graswachstum im leichten Start x diesem Faktor."},
    {"evo_easy_max_steps", L"Spaetestens nach so vielen Steps endet der leichte Start, auch wenn das Ziel nicht erreicht ist."},
    {"evo_easy_ramp_steps", L"Ueber so viele Steps gehen Kosten und Graswachstum von leicht auf normal."},
    {"evo_survival_window", L"Zeitfenster (Steps) des gleitenden Mittels der Ueberlebensdauer."},
};

const wchar_t* cfg_param_help(const char* key){
    for(size_t i = 0; i < sizeof(cfg_help) / sizeof(cfg_help[0]); i++) if(strcmp(cfg_help[i].key, key) == 0) return cfg_help[i].text;
    return NULL;
}


// ===== Kategorien im Startfenster =====
// Reihenfolge und Gruppierung der Felder je Modus: Ueberschrift + Schluessel (durch Leerzeichen getrennt), in der
// Reihenfolge, in der sie erscheinen. Sichtbare Parameter, die hier fehlen, landen unter "Sonstiges".

typedef struct { const wchar_t* title; const char* keys; } cfg_group;

static const cfg_group cfg_groups_rl[] = {
    {L"Ablauf", "evo_mode epochs render_start_epoch start_steps_per_epoch max_steps_per_epoch step_ramp_epochs save_every_epochs"},
    {L"Welt & Physik", "border_length dt body_radius eat_tolerance max_speed_hunter max_speed_prey hunter_agility prey_agility sight_radius hunter_sight_factor"},
    {L"Agenten & Population", "count_agents hunter_count agent_input_cap everything_mode prey_split_steps hunter_max hunter_birth_catches hunter_starve_factor hunter_starve_ramp hunter_starve_penalty"},
    {L"Regeln", "rule_height_map hill_count hill_slowdown rule_energy energy_dash_factor energy_drain energy_regen rule_cave cave_count cave_radius rule_hive_mind rule_sexual_reproduction crossover_mix"},
    {L"Rewards", "catch_reward step_reward hunter_team_reward catch_team_share rarity_bonus first_contact_bonus assist_bonus assist_cap wall_penalty shaping_reward prey_offspring_bonus"},
    {L"Netz", "nn_hidden nn_layers nn_memory output_init_scale action_repeat sticky_slots role_shared_nets"},
    {L"Netz-Wachstum", "grow_every_epochs grow_on_plateau grow_hidden_step grow_memory_step grow_max_hidden grow_max_memory grow_max_layers"},
    {L"Lernen (Policy-Gradient)", "actor_lr rl_gamma rl_n_step bptt_steps gae_lambda action_std adam_batch adam_beta1 adam_beta2 adam_eps grad_clip advantage_clip advantage_ema action_z_clip direction_reg"},
    {L"Critic & PPO", "use_critic critic_hidden critic_memory critic_norm_rate critic_huber ppo ppo_rollout ppo_batch ppo_minibatches ppo_epochs ppo_clip"},
    {L"Sippen & PBT", "sippen_min_agents hunter_sippen_min stichproben_groesse merz_faktor mutation_strength pbt_perturb pbt_init_spread pbt_architecture arch_mutation_prob hof_epoch_probability pop_size pop_every pop_fraction"},
    {L"Fortschritts-Test (Anker)", "anchor_eval_every anchor_eval_steps plateau_window plateau_min_gain"},
};

static const cfg_group cfg_groups_evo[] = {
    {L"Ablauf", "evo_mode epochs evo_epoch_steps evo_lineage evo_lineage_every evo_reset_epochs render_start_epoch save_every_epochs"},
    {L"Welt & Physik", "evo_wrap evo_isolated_quarters border_length dt body_radius eat_tolerance max_speed_hunter max_speed_prey evo_speed_range hunter_agility prey_agility sight_radius hunter_sight_factor"},
    {L"Gras", "evo_quadrants evo_grid evo_grass_max evo_grass_growth evo_grass_seed evo_noise_scale evo_noise_octaves evo_speck_amount evo_fertile_threshold evo_grass_contrast evo_grass_normalize evo_grass_cap evo_grass_cap_share evo_shift_rate evo_shift_diffusion"},
    {L"Quadrant 1 (oben links)", "evo_q1_grass_max evo_q1_grass_growth evo_q1_grass_seed evo_q1_noise_scale evo_q1_speck_amount evo_q1_fertile_threshold evo_q1_grass_contrast evo_q1_shift_rate"},
    {L"Quadrant 2 (oben rechts)", "evo_q2_grass_max evo_q2_grass_growth evo_q2_grass_seed evo_q2_noise_scale evo_q2_speck_amount evo_q2_fertile_threshold evo_q2_grass_contrast evo_q2_shift_rate"},
    {L"Quadrant 3 (unten links)", "evo_q3_grass_max evo_q3_grass_growth evo_q3_grass_seed evo_q3_noise_scale evo_q3_speck_amount evo_q3_fertile_threshold evo_q3_grass_contrast evo_q3_shift_rate"},
    {L"Quadrant 4 (unten rechts)", "evo_q4_grass_max evo_q4_grass_growth evo_q4_grass_seed evo_q4_noise_scale evo_q4_speck_amount evo_q4_fertile_threshold evo_q4_grass_contrast evo_q4_shift_rate"},
    {L"Energie & Kosten", "evo_capacity evo_start_energy evo_cost_base evo_cost_move evo_cost_turn evo_cost_sight evo_cost_neuron evo_cost_synapse evo_max_age evo_hunger_aging"},
    {L"Fressen", "evo_graze_rate evo_graze_efficiency evo_graze_move_penalty evo_graze_dwell evo_catch_efficiency evo_body_value evo_predation_size_ratio"},
    {L"Population", "evo_start_prey evo_start_hunters evo_max_agents evo_hunter_share evo_min_prey evo_min_hunters evo_immigrant_energy evo_migration_balance evo_world_drift evo_world_drift_all evo_drift_strength evo_drift_limit evo_stagnation_window evo_stagnation_scale evo_stagnation_threshold evo_stagnation_drift evo_crowding"},
    {L"Fortpflanzung", "evo_mate_output evo_invest_output evo_birth_overhead evo_min_birth_energy"},
    {L"Gene (Startwerte)", "evo_mutation_start evo_sexual_start evo_threshold_start evo_invest_start evo_look_spread evo_tolerance_start evo_fertility_prey evo_fertility_hunter evo_wiring_start evo_hebb_start"},
    {L"Gehirn (Startform)", "nn_hidden nn_layers nn_memory evo_connect_start evo_init_scale evo_action_noise"},
    {L"Mutation & Lernen im Leben", "evo_hunter_pumping evo_prey_size_neurons evo_prey_neurons_min evo_prey_neurons_max evo_genetic_mutation evo_gene_rates evo_rate_mutation evo_weight_mutations evo_weight_sigma evo_struct_mutations evo_arch_mutation evo_arch_step evo_arch_noise evo_hebb_mut evo_hebb_clip"},
    {L"Leichter Start", "evo_baseline_steps evo_easy_target evo_easy_cost_factor evo_easy_grass_factor evo_easy_max_steps evo_easy_ramp_steps evo_survival_window"},
};

int cfg_layout_items(bool evo, cfg_layout_item* out, int max){
    const cfg_group* groups = evo ? cfg_groups_evo : cfg_groups_rl;
    int group_count = evo ? (int)(sizeof(cfg_groups_evo) / sizeof(cfg_groups_evo[0])) : (int)(sizeof(cfg_groups_rl) / sizeof(cfg_groups_rl[0]));
    int n = 0;
    int count = cfg_param_count();
    bool* used = calloc((size_t)count, sizeof(bool));
    for(int g = 0; g < group_count; g++){
        if(n < max){ out[n].param = -1; out[n].header = groups[g].title; n++; }
        const char* k = groups[g].keys;
        while(*k){
            while(*k == ' ') k++;
            const char* e = k;
            while(*e && *e != ' ') e++;
            if(e > k){
                char key[64];
                size_t len = (size_t)(e - k) < sizeof(key) - 1 ? (size_t)(e - k) : sizeof(key) - 1;
                memcpy(key, k, len);
                key[len] = '\0';
                for(int i = 0; i < count; i++){
                    if(strcmp(cfg_param_at(i)->key, key) == 0 && cfg_param_visible(cfg_param_at(i), evo) && !used[i] && n < max){
                        out[n].param = i; out[n].header = NULL; n++; used[i] = true;
                        break;
                    }
                }
            }
            k = e;
        }
    }
    bool header_done = false;
    for(int i = 0; i < count; i++){
        if(used[i] || !cfg_param_visible(cfg_param_at(i), evo)) continue;
        if(!header_done && n < max){ out[n].param = -1; out[n].header = L"Sonstiges"; n++; header_done = true; }
        if(n < max){ out[n].param = i; out[n].header = NULL; n++; }
    }
    free(used);
    return n;
}

// ===== Genetisch veraenderlich? (Tooltip im Evolutions-Modus) =====
typedef struct cfg_genetics_entry{ const char* key; const wchar_t* text; } cfg_genetics_entry;

static const cfg_genetics_entry cfg_genetics[] = {
    // Startwerte von Genen
    {"evo_mutation_start",   L"Genetisch: JA - Startwert des Gens \"Mutation\" (vererbt, mutiert mit sich selbst)."},
    {"evo_sexual_start",     L"Genetisch: JA - Anteil sexueller Agenten beim Start; das Gen \"sexuell\" wird vererbt und kann bei Mutation kippen."},
    {"evo_threshold_start",  L"Genetisch: JA - Startwert des Gens \"Schwelle\" (vererbt und mutiert)."},
    {"evo_invest_start",     L"Genetisch: JA - Startwert des Gens \"Investition\" (vererbt und mutiert). Mit evo_invest_output entscheidet stattdessen das (vererbte) Netz."},
    {"evo_look_spread",      L"Genetisch: JA - Streuung der Startwerte der Gene Aussehen und Vorliebe (vererbt und mutiert)."},
    {"evo_tolerance_start",  L"Genetisch: JA - Startwert des Gens \"Toleranz\" (vererbt und mutiert)."},
    {"evo_fertility_prey",   L"Genetisch: JA - Startwert des Gens \"Fruchtbarkeit\" der Preys (vererbt und mutiert)."},
    {"evo_fertility_hunter", L"Genetisch: JA - Startwert des Gens \"Fruchtbarkeit\" der Hunter (vererbt und mutiert)."},
    {"evo_wiring_start",     L"Genetisch: JA - Startwert des Gens \"Verdrahtung\" (vererbt und mutiert)."},
    {"evo_hebb_start",       L"Genetisch: JA - Startwert des Gens \"Hebb-Staerke\" (vererbt; Schrittweite siehe evo_hebb_mut)."},
    // Nur mit dem Schalter
    {"evo_weight_mutations", L"Genetisch: mit \"Mutation & Lernen als Gene\" JA (Startwert des Gens \"Gewichts-Mutationen\"), sonst fest fuer alle."},
    {"evo_weight_sigma",     L"Genetisch: mit \"Mutation & Lernen als Gene\" JA (Startwert des Gens \"Mutations-Schritt\"), sonst fest fuer alle."},
    {"evo_struct_mutations", L"Genetisch: mit \"Mutation & Lernen als Gene\" JA (Startwert des Gens \"Verbindungs-Mutationen\"), sonst fest fuer alle."},
    {"evo_arch_mutation",    L"Genetisch: mit \"Mutation & Lernen als Gene\" JA (Startwert des Gens \"Formmutation\"), sonst fest fuer alle."},
    {"evo_arch_step",        L"Genetisch: mit \"Mutation & Lernen als Gene\" JA (Startwert des Gens \"Neuronen je Formmutation\"), sonst fest fuer alle."},
    {"evo_arch_noise",       L"Genetisch: mit \"Mutation & Lernen als Gene\" JA (Startwert des Gens \"Rauschen auf neue Neuronen\"), sonst fest fuer alle."},
    {"evo_hebb_mut",         L"Genetisch: mit \"Mutation & Lernen als Gene\" JA (Startwert des Gens \"Hebb-Mutationsschritt\"), sonst fest fuer alle."},
    {"evo_hebb_clip",        L"Genetisch: mit \"Mutation & Lernen als Gene\" JA (Startwert des Gens \"Hebb-Grenze\"), sonst fest fuer alle."},
    {"evo_genetic_mutation", L"Genetisch: nein - Schalter; macht die acht Werte dieser Gruppe zu Genen."},
    {"evo_lineage",          L"Genetisch: nein - Schalter fuer das Protokoll, beeinflusst die Simulation nicht."},
    {"evo_lineage_every",    L"Genetisch: nein - betrifft nur das Protokoll."},
    {"evo_gene_rates",       L"Genetisch: nein - Schalter; die Raten selbst sind je Agent vererbte Werte."},
    {"evo_rate_mutation",    L"Genetisch: nein - fester fuer alle; steuert die Mutation der vererbten Gen-Raten."},
    {"evo_mate_output",      L"Genetisch: nein - Schalter; die Entscheidung trifft dann das Netz, und das Netz wird vererbt und mutiert."},
    {"evo_migration_balance",L"Genetisch: nein - Schalter; Migration verschiebt die Laufzeitparameter, nicht die Gene."},
    {"evo_invest_output",    L"Genetisch: nein - Schalter; die Investition bestimmt dann das Netz, und das Netz wird vererbt und mutiert."},
    // Startform des vererbten Netzes
    {"nn_hidden",            L"Genetisch: JA (ueber das Netz) - Startbreite; die Netzform wird vererbt und aendert sich durch Formmutationen."},
    {"nn_layers",            L"Genetisch: JA (ueber das Netz) - Start-Schichtzahl; die Netzform wird vererbt und aendert sich durch Formmutationen."},
    {"nn_memory",            L"Genetisch: JA (ueber das Netz) - Start-GRU-Groesse; die Netzform wird vererbt und aendert sich durch Formmutationen."},
    {"evo_connect_start",    L"Genetisch: JA (ueber das Netz) - Startdichte; Verbindungen werden vererbt und durch Verbindungs-Mutationen angelegt oder entfernt."},
    {"evo_init_scale",       L"Genetisch: JA (ueber das Netz) - Groesse der Startgewichte; die Gewichte werden vererbt und mutieren."},
    // Grundwerte, die ein Gen je Agent skaliert
    {"sight_radius",         L"Genetisch: Grundwert fest; das Gen \"Sicht\" multipliziert ihn je Agent."},
    {"hunter_sight_factor",  L"Genetisch: Grundwert fest; das Gen \"Sicht\" multipliziert ihn je Agent."},
    {"max_speed_hunter",     L"Genetisch: Grundwert fest; die Gene \"Muskel\" und \"Groesse\" bestimmen je Agent, wie viel davon er erreicht."},
    {"max_speed_prey",       L"Genetisch: Grundwert fest; die Gene \"Muskel\" und \"Groesse\" bestimmen je Agent, wie viel davon er erreicht."},
    {"evo_speed_range",      L"Genetisch: Bereich fest; das Gen \"Muskel\" legt fest, wo im Bereich ein Agent liegt."},
    {"hunter_agility",       L"Genetisch: Grundwert fest; die Gene \"Muskel\" und \"Groesse\" veraendern ihn je Agent."},
    {"prey_agility",         L"Genetisch: Grundwert fest; die Gene \"Muskel\" und \"Groesse\" veraendern ihn je Agent."},
    {"body_radius",          L"Genetisch: Grundwert fest; das Gen \"Groesse\" skaliert ihn je Agent (Radius ~ Wurzel der Groesse)."},
    {"evo_capacity",         L"Genetisch: Grundwert fest; das Gen \"Groesse\" skaliert die Kapazitaet je Agent."},
};

const wchar_t* cfg_param_genetics(const char* key){
    for(size_t i = 0; i < sizeof(cfg_genetics) / sizeof(cfg_genetics[0]); i++){
        if(strcmp(cfg_genetics[i].key, key) == 0) return cfg_genetics[i].text;
    }
    return L"Genetisch: nein - gilt fest fuer alle Agenten.";
}
