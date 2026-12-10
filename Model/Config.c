#include <math.h>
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
    CFG_DE(evo_cost_base,          "Evo: Kosten Grundumsatz",         CFG_LIVE,    0.0, CFG_NO_MAX, 0.0002),
    CFG_DE(evo_cost_move,          "Evo: Kosten Bewegung (Vollgas)",  CFG_LIVE,    0.0, CFG_NO_MAX, 0.001),
    CFG_DE(evo_cost_turn,          "Evo: Kosten Lenken/Beschleunigen",CFG_LIVE,    0.0, CFG_NO_MAX, 0.0005),
    CFG_DE(evo_cost_sight,         "Evo: Kosten Sicht (Basis-Radius)",CFG_LIVE,    0.0, CFG_NO_MAX, 0.0001),
    CFG_DE(evo_cost_neuron,        "Evo: Kosten je Neuron",           CFG_LIVE,    0.0, CFG_NO_MAX, 0.000001),
    CFG_DE(evo_capacity,           "Evo: Energiespeicher (Groesse 1)",CFG_LIVE,    0.001, CFG_NO_MAX, 1.0),
    CFG_DE(evo_start_energy,       "Evo: Startenergie (Anteil)",      CFG_LIVE,    0.0, 1.0, 0.7),
    CFG_DE(evo_graze_rate,         "Evo: Grasen je Step",             CFG_LIVE,    0.0, CFG_NO_MAX, 0.01),
    CFG_DE(evo_graze_efficiency,   "Evo: Gras -> Energie",            CFG_LIVE,    0.0, 1.0, 0.8),
    CFG_DE(evo_catch_efficiency,   "Evo: Beute -> Energie",           CFG_LIVE,    0.0, 1.0, 0.6),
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
    CFG_DE(evo_sexual_start,       "Evo: Anteil sexuell (Start)",     CFG_RESTART, 0.0, 1.0, 0.5),
    CFG_DE(evo_threshold_start,    "Evo: Fortpfl.-Schwelle (Start)",  CFG_RESTART, 0.0, 1.0, 0.6),
    CFG_DE(evo_invest_start,       "Evo: Investition (Start)",        CFG_RESTART, 0.0, 1.0, 0.4),
    CFG_IE(evo_fertility_prey,     "Evo: Fruchtbar nach (Prey, Start)",CFG_RESTART,1.0, CFG_NO_MAX, 400),
    CFG_IE(evo_fertility_hunter,   "Evo: Fruchtbar nach (Hunter, Start)",CFG_RESTART,1.0,CFG_NO_MAX, 1500),
    CFG_DE(evo_init_scale,         "Evo: Ausgangsgewichte Zufallsnetz",CFG_RESTART,0.0, CFG_NO_MAX, 1.0),
    CFG_DE(evo_action_noise,       "Evo: Bewegungsrauschen",          CFG_LIVE,    0.0, 1.0, 0.05),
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

bool cfg_load_preset(sim_config* cfg, const char* name){
    char path[256];
    preset_path(name, path, sizeof(path));
    return cfg_load_file(cfg, path);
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
