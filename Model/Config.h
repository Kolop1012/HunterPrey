#ifndef CONFIG_H
#define CONFIG_H

#include <stdbool.h>
#include <stddef.h>

// ===== Compile-Zeit Grenzen (Array-Groessen, Fenster) =====
#define MAX_COUNT_AGENTS 1900
#define NN_NEIGHBOURS  32   // Nachbar-Slots je Agent (je 4 Werte)
#define NN_SLOT_HUNTERS 5   // davon fuer Hunter: Hunter sehen 27 Preys + 5 Kollegen, Preys 5 Hunter + 27 Teammates
#define NN_INPUT       (NN_NEIGHBOURS * 4 + NN_INPUT_TAIL)
#define NN_OUTPUT       2   // Aktion: Wunschgeschwindigkeit x/y (das Gedaechtnis steckt im GRU)
#define NN_VALUE        2   // Index des Wert-Ausgangs im Critic-Netz (linear)
#define NN_NET_OUTPUT   3   // Ausgaenge des Critic-Netzes (die ersten NN_OUTPUT bleiben ungenutzt)
#define NN_INPUT_TAIL   6   // Anhang des Inputs: 4 Wand-Abstaende + 2 eigene Geschw.
#define NN_MAX_INPUT   (4 * MAX_COUNT_AGENTS + NN_INPUT_TAIL)  // groesster Input (Everything-Mode, cap = MAX)
// Netz-Grenzen sind nur Plausibilitaetsgrenzen: alle Netz-Puffer liegen auf dem Heap und richten sich nach der
// eingestellten Form (GRU-Zustaende: Zeilenlaenge a->h_stride, siehe sim_h_stride_cfg).
#define NN_MAX_HIDDEN  NN_MAX_INPUT
#define NN_MAX_LAYERS  64
#define NN_MAX_MEMORY  4096  // groesste GRU-Breite
#define PBT_N_STEP_MAX 100000 // Obergrenze der (mutierten) GAE-Fensterlaenge (Speicher waechst mit)
#define PBT_BPTT_MAX   100000 // Obergrenze der (mutierten) BPTT-Fensterlaenge (Speicher waechst mit)
#define SIPPEN_MAX     16   // Sippen je Rolle (jede Sippe haelt eigene Netze + Adam-Zustand im Speicher)
#define HOF_SIZE       32
#define PLATEAU_HISTORY_MAX 4096  // Anker-Testwerte fuer die Plateau-Erkennung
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
#define DEF_HUNTER_STARVE_FACTOR    2.0    // Hunter verhungert nach Faktor x prey_split_steps Steps ohne Fang (0 = aus)
#define DEF_HUNTER_STARVE_RAMP      150    // Epochen, in denen die Hunger-Grenze von der Epochenlaenge auf das Ziel faellt
#define DEF_HUNTER_STARVE_PENALTY   1.0    // Reward beim Verhungern (negativ; sonst waere Sterben billiger als Weiterleben)
#define DEF_HUNTER_BIRTH_CATCHES    15     // Hunter teilt sich nach so vielen Faengen (0 = aus)
#define DEF_HUNTER_MAX              8      // Hunter-Plaetze (Start + Nachwuchs), hoechstens MAX_HUNTER_SLOTS
#define MAX_HUNTER_SLOTS          512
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
#define DEF_STEP_RAMP_EPOCHS        500
#define DEF_PREY_SPLIT_STEPS        150    // 0 = aus
#define DEF_PREY_OFFSPRING_BONUS    0.25
#define DEF_SIPPEN_MIN_AGENTS       8
#define DEF_STICHPROBEN_GROESSE     8
#define DEF_MERZ_FAKTOR             0.25
#define DEF_MUTATION_STRENGTH       0.005
#define DEF_HOF_EPOCH_PROBABILITY   0.25
#define DEF_STEP_REWARD             0.001
#define DEF_CATCH_REWARD            1.0
#define DEF_CATCH_TEAM_SHARE        0.5    // Anteil des Fang-Grundwerts fuer jeden anderen Hunter, der das Prey sieht
#define DEF_RARITY_BONUS            0.0    // aus: haengt von nicht beobachtbarem Zustand ab
#define DEF_FIRST_CONTACT_BONUS     0.0
#define DEF_ASSIST_BONUS            0.0
#define DEF_ASSIST_CAP              4
#define DEF_WALL_PENALTY            0.01
#define DEF_SHAPING_REWARD          0.0    // aus: belohnte gieriges Verfolgen des Naechsten
#define DEF_NN_HIDDEN               8      // Start klein, Net2Net laesst das Netz wachsen
#define DEF_NN_LAYERS               2
#define DEF_NN_MEMORY               8      // GRU-Einheiten (Start)
#define DEF_GROW_EVERY_EPOCHS       0      // fester Takt; 0 = aus (Standard: Wachstum bei Plateau)
#define DEF_GROW_ON_PLATEAU         1
#define DEF_PBT_ARCHITECTURE        0      // 1 = jede Sippe hat ihre eigene Netzform (keine Checkpoints)
#define DEF_ARCH_MUTATION_PROB      0.05   // Formmutation je Kopie auch ohne Plateau
#define DEF_ANCHOR_EVAL_EVERY       8      // Anker-Test alle N Epochen; 0 = aus
#define DEF_ANCHOR_EVAL_STEPS       2000
#define DEF_PLATEAU_WINDOW          6      // Anker-Tests je Gruppe, ueber die der Trend gemessen wird
#define DEF_PLATEAU_MIN_GAIN        0.02
#define DEF_GROW_HIDDEN_STEP        4
#define DEF_GROW_MEMORY_STEP        4
#define DEF_GROW_MAX_HIDDEN         64
#define DEF_GROW_MAX_MEMORY         32
#define DEF_GROW_MAX_LAYERS         NN_MAX_LAYERS
#define DEF_PBT_PERTURB             1.25   // PBT-Explore: Faktor x1.25 oder /1.25
#define DEF_PBT_INIT_SPREAD         2.0    // Startwerte je Sippe log-gleichverteilt in [Wert/2, Wert*2]
#define DEF_RL_N_STEP               8      // N-Step-Fenster (mit Critic: GAE-Fenster, danach schaetzt der Critic den Rest)
#define DEF_GAE_LAMBDA              0.95   // GAE: 1 = nur echte Rewards, 0 = voll dem Critic vertrauen
#define DEF_CRITIC_HIDDEN           32     // eigener Critic: Encoder-Breite (1 Schicht)
#define DEF_CRITIC_MEMORY           8      // eigener Critic: GRU-Breite
#define DEF_CRITIC_NORM_RATE        3e-4   // PopArt: Anpassungsrate der Ziel-Statistik je Sample (0 = keine Normierung)
#define DEF_CRITIC_HUBER            3.0    // Critic-Fehler (in Standardabweichungen) wird hier abgeschnitten
#define DEF_PPO_ROLLOUT             128    // PPO: hoechstens so viele Entscheidungen je Agent bis zum naechsten Update
#define DEF_PPO_BATCH               2048   // PPO: Update einer Rolle, sobald so viele Entscheidungen gesammelt sind
#define DEF_PPO_MINIBATCHES         4      // PPO: Minibatches je Durchgang (je einer ein Adam-Schritt)
#define DEF_ACTION_REPEAT           1      // Simulations-Steps je Entscheidung (Aktion wird gehalten); 8 = ~6x schneller, im Test aber schwaecher je Epoche
#define DEF_POP_SIZE                1      // PBT ueber Arenen: Anzahl Arenen (1 = aus)
#define DEF_POP_EVERY               10     // PBT ueber Arenen: Auswahl alle N Epochen
#define DEF_POP_FRACTION            0.25   // PBT ueber Arenen: Anteil der schwaechsten Arenen, die kopieren
#define DEF_PPO_EPOCHS              4      // PPO: Durchgaenge ueber den Batch
#define DEF_PPO_CLIP                0.2    // PPO: erlaubte Abweichung des Wahrscheinlichkeits-Verhaeltnisses
#define DEF_HUNTER_SIPPEN_MIN       1
#define DEF_BPTT_STEPS              8
#define DEF_RL_GAMMA                0.99
#define DEF_ACTOR_LR                0.001
#define DEF_ADAM_BATCH              64
#define DEF_ADAM_BETA1              0.9
#define DEF_ADAM_BETA2              0.999
#define DEF_ADAM_EPS                1e-8
#define DEF_ACTION_STD              0.20
#define DEF_ADVANTAGE_CLIP          5.0
#define DEF_GRAD_CLIP               5.0
#define DEF_OUTPUT_INIT_SCALE       0.1
#define DEF_DIRECTION_REG           0.5
#define DEF_ADVANTAGE_EMA           0.001
#define DEF_ACTION_Z_CLIP           3.0
#define DEF_SAVE_EVERY_EPOCHS       20
// Regeln
#define DEF_HILL_COUNT              6      // Hoehenkarte: Anzahl weicher Huegel (neu je Epoche)
#define DEF_HILL_SLOWDOWN           0.5    // Hoehenkarte: Geschwindigkeitsverlust auf Hoehe 1 (0.5 = halbe Geschw.)
#define DEF_ENERGY_DASH_FACTOR      1.6    // Energie: Sprint-Geschwindigkeit der Hunter = Faktor x Maximalgeschw.
#define DEF_ENERGY_DRAIN            0.02   // Energie: Verbrauch je Step bei vollem Sprint (Energie 0..1)
#define DEF_ENERGY_REGEN            0.004  // Energie: Erholung je Step ohne Sprint
#define DEF_CAVE_COUNT              3      // Hoehle: Anzahl Hoehlen (neu je Epoche)
#define DEF_CAVE_RADIUS             0.07   // Hoehle: Radius als Anteil der Arena-Kantenlaenge
#define DEF_CROSSOVER_MIX           0.5    // Sexuelle Fortpflanzung: max. Abweichung des Mischanteils von 50:50
#define MAX_HILLS                 256
#define MAX_CAVES                 128

// Alle zur Laufzeit einstellbaren Parameter einer Arena. Die Registry (cfg_params[]) beschreibt
// jeden Eintrag (Schluessel, Beschriftung, Typ, Offset, Grenzen, Apply-Zeitpunkt) und liefert so
// kostenlos die GUI-Felder, das key=value Dateiformat und Presets.
// Automatisierung (Startfenster, Ansicht "Automatisierung"): ein Parameter laeuft ueber die Epochen von seinem
// eingestellten Wert (Start, Epoche 1) zu max_value (erreicht in end_epoch, danach konstant).
// Verlauf: start + (max - start) * t^k mit t = (Epoche - 1) / (end_epoch - 1); bend = Wert der Kurve bei t = 0.5
// (0.5 = gerade), daraus k = ln(bend) / ln(0.5).
#define CFG_AUTO_MAX 8
typedef struct cfg_automation{
    char key[40];
    double max_value;
    int end_epoch;
    double bend;
    bool bypass;      // pausiert (Dashboard: Bypass-Symbol aufs Feld ziehen); nur zur Laufzeit, nicht im Preset
} cfg_automation;

typedef struct sim_config{
    // Population
    int    count_agents;
    int    hunter_count;
    bool   preys_are_team;
    bool   everything_mode;    // 1 = alle Agenten stehen an festen Input-Slots (statt 5 naechste)
    int    agent_input_cap;    // max. Agentenzahl inkl. Prey-Teilung; im Everything-Mode zugleich die Input-Slots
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
    int    step_ramp_epochs;   // Step-Limit waechst linear bis zu dieser Epoche
    // Vermehrung / Evolution
    int    prey_split_steps;
    double prey_offspring_bonus;
    int    sippen_min_agents;
    int    hunter_sippen_min;
    double hunter_starve_factor;
    double hunter_starve_penalty;
    int    hunter_starve_ramp;
    int    hunter_birth_catches;
    int    hunter_max;
    int    stichproben_groesse;
    double merz_faktor;
    double mutation_strength;  // (PBT)
    double hof_epoch_probability;
    // Rewards
    double step_reward;
    double catch_reward;
    double catch_team_share;
    double rarity_bonus;
    double first_contact_bonus;
    double assist_bonus;
    int    assist_cap;
    double wall_penalty;
    double shaping_reward;
    // Netz (Encoder -> GRU -> Output) und Wachstum (Net2Net)
    int    nn_hidden;          // Start-Breite des Encoders
    int    nn_layers;          // Encoder-Schichten
    int    nn_memory;          // Start-Breite des GRU
    int    grow_every_epochs;
    int    grow_hidden_step;
    int    grow_memory_step;
    int    grow_max_hidden;
    int    grow_max_memory;
    int    grow_max_layers;
    bool   grow_on_plateau;    // ohne PBT-Architektur: alle Netze wachsen, wenn eine Gruppe stagniert
    bool   pbt_architecture;   // Netzform je Sippe, Evolution entscheidet ueber Wachsen/Schrumpfen
    double arch_mutation_prob;
    int    anchor_eval_every;
    int    anchor_eval_steps;
    int    plateau_window;
    double plateau_min_gain;
    // RL. Die mit (PBT) markierten Werte sind nur Startwerte: jede Sippe hat eigene Kopien
    // (tribe_hparams), die die Evolution mutiert. Aendern im GUI setzt alle Sippen neu darauf.
    int    rl_n_step;          // (PBT)
    double gae_lambda;         // (PBT)
    int    critic_hidden;
    int    critic_memory;
    double critic_norm_rate;
    double critic_huber;
    bool   ppo;
    int    ppo_batch;
    int    ppo_minibatches;
    int    action_repeat;
    bool   role_shared_nets;
    bool   hunter_team_reward;
    int    pop_size;
    int    pop_every;
    double pop_fraction;
    int    ppo_rollout;
    int    ppo_epochs;
    double ppo_clip;
    bool   use_critic;
    bool   sticky_slots;
    int    bptt_steps;         // (PBT)
    double rl_gamma;           // (PBT)
    double actor_lr;           // (PBT)
    int    adam_batch;         // (PBT)
    double adam_beta1;         // (PBT)
    double adam_beta2;         // (PBT)
    double adam_eps;
    double action_std;         // (PBT)
    double advantage_clip;
    double grad_clip;          // (PBT)
    double output_init_scale;
    double direction_reg;
    double advantage_ema;      // (PBT)
    double action_z_clip;      // (PBT)
    double pbt_perturb;
    double pbt_init_spread;
    // Regel-Flags (frei kombinierbar)
    bool   rule_cave;
    bool   rule_sexual_reproduction;
    bool   rule_energy;
    bool   rule_hive_mind;
    bool   rule_height_map;
    int    hill_count;
    double hill_slowdown;
    double energy_dash_factor;
    double energy_drain;
    double energy_regen;
    int    cave_count;
    double cave_radius;
    double crossover_mix;
    // Evolutions-Modus (Model/Evolution.c): kein Backprop, nur Energie, Fortpflanzung, Mutation, Selektion
    bool   evo_mode;
    int    evo_epoch_steps;        // Steps je Epoche (Log-/Automatisierungs-Intervall)
    bool   evo_reset_epochs;       // Welt (Gras, Positionen, Energie) jede Epoche neu; sonst laeuft sie durch
    bool   evo_wrap;               // Welt ohne Waende: wer rechts hinauslaeuft, kommt links wieder herein (Torus)
    bool   evo_isolated_quarters;  // vier raeumlich und biologisch getrennte Viertelwelten
    bool   evo_mate_output;        // dritter Netz-Ausgang: Paarungs-Flanke von <= 0.1 auf >= 0.9
    bool   evo_migration_balance;  // Zuwanderung verschiebt Kernparameter zugunsten der unterlegenen Art
    bool   evo_genetic_mutation;   // Mutations- und Lern-Parameter (Gruppe "Mutation & Lernen im Leben") als vererbte Gene
    bool   evo_gene_rates;         // jedes Gen hat eine eigene vererbte Mutationsrate (Faktor auf die Mutationsstaerke)
    double evo_rate_mutation;      // Standardabweichung (normalverteilt) des Schritts, mit dem alle Gen-Raten mutieren
    bool   evo_lineage;            // Abstammungs-Protokoll: nach jeder Epoche die Cluster je Art festhalten (Ansicht "Abstammung")
    int    evo_lineage_every;      // nur jede so vielte Epoche protokollieren
    bool   evo_invest_output;      // weiterer Netz-Ausgang "Investition": das Netz bestimmt den Energie-Anteil fuers Kind (statt Gen)
    int    evo_start_prey, evo_start_hunters;
    int    evo_min_prey, evo_min_hunters;   // darunter wandern Agenten zu (Kopien Lebender, sonst zufaellig)
    int    evo_max_agents;
    double evo_hunter_share;       // hoechstens dieser Anteil von evo_max_agents sind Hunter (Geburten)
    double evo_min_birth_energy;   // Kind braucht mindestens diesen Anteil seiner Kapazitaet, sonst keine Geburt
    int    evo_grid;               // Gras-Zellen je Seite
    double evo_grass_max;          // Energie je Zelle bei voller Fruchtbarkeit
    double evo_grass_growth;       // logistisches Wachstum je Step
    double evo_grass_seed;         // Aussaat je Step (Anteil der Kapazitaet), damit kahle Zellen wieder wachsen
    double evo_noise_scale;        // Flecken je Seite (Grundfrequenz des Rauschens)
    int    evo_noise_octaves;
    double evo_speck_amount;       // kleine, hochfrequente Flecken
    double evo_fertile_threshold;  // Rauschwert, ab dem eine Zelle fruchtbar ist
    double evo_shift_rate;         // Abgrasen verschiebt das Rauschen an der Stelle (je gefressene Kapazitaet)
    double evo_shift_diffusion;    // Glaettung der Verschiebung zwischen Nachbarzellen
    double evo_grass_contrast;     // Fruchtbarkeit hoch diesem Wert: > 1 = schwache Stellen gegen 0, starke bleiben
    bool   evo_grass_normalize;    // staerkste Stelle der Karte = volle Gras-Energie
    bool   evo_grass_cap;          // Gras-Energie der ganzen Karte bleibt unter evo_grass_cap_share x Bedarf fuer evo_max_agents
    double evo_grass_cap_share;    // Anteil (1 = genau so viel Gras, wie evo_max_agents volle Agenten brauchen)
    double evo_graze_move_penalty; // Grasen x (1 - Wert x Tempo/Hoechsttempo): wer rennt, frisst weniger
    // Vier Quadranten mit eigener Gras-Physik (Index 0 oben links, 1 oben rechts, 2 unten links, 3 unten rechts)
    bool   evo_quadrants;
    double evo_q_grass_max[4];
    double evo_q_grass_growth[4];
    double evo_q_grass_seed[4];
    double evo_q_noise_scale[4];
    double evo_q_speck_amount[4];
    double evo_q_fertile_threshold[4];
    double evo_q_grass_contrast[4];
    double evo_q_shift_rate[4];
    int    evo_graze_dwell;        // so viele Steps muss ein Prey in derselben Graszelle sein, bevor es frisst
    double evo_speed_range;        // Hoechsttempo bei Muskel 1 (x Grundtempo); Muskel 0 = 0.5
    double evo_crowding;           // Kosten x (1 + Wert x (Lebende der Art / Platzgrenze der Art)^2)
    double evo_hunger_aging;       // Altern je Step = 1 + Wert x (1 - Energie/Speicher): Hunger laesst schneller altern
    int    evo_arch_step;          // Neuronen je Formmutation
    double evo_arch_noise;         // Rauschen auf die Eingangsgewichte neuer Neuronen (x Schrittweite Gewichts-Mutation)
    bool   evo_hunter_pumping;     // Hunter steuern ihre aktuelle Groesse ueber einen Netzausgang
    bool   evo_prey_size_neurons;  // Groesse begrenzt die Gesamtzahl der Neuronen eines Preys
    int    evo_prey_neurons_min, evo_prey_neurons_max; // Budget bei Groesse 0.2 bzw. 5.0
    double evo_cost_base, evo_cost_move, evo_cost_turn, evo_cost_sight, evo_cost_neuron;
    double evo_capacity;           // Energiespeicher bei Groesse 1
    double evo_start_energy;       // Anteil der Kapazitaet fuer die Startagenten
    double evo_immigrant_energy;   // Anteil der Kapazitaet, mit dem Zuwanderer ankommen
    bool   evo_world_drift;        // jeder Zuwanderer verschiebt die nicht-genetischen Welt-Werte zufaellig (Evolution.c: evo_drift_*)
    bool   evo_world_drift_all;    // jeder Zuwanderer verschiebt ALLE nicht genetisch bestimmten Werte, jeden mit eigenem Faktor
    double evo_drift_strength;     // Schrittweite je Zuwanderer (Standardabweichung des log-Faktors)
    double evo_drift_limit;        // die Welt-Werte bleiben zwischen eingestellt / Wert und eingestellt x Wert
    int    evo_stagnation_window;  // alle so viele Steps wird die Stagnation der Welt neu bewertet (Evolution.c: update_stagnation)
    double evo_stagnation_scale;   // Stagnation 1, wenn auf einen Agenten nur alle (Wert x Hoechstalter) Steps ein Ereignis (Geburt, Tod, Zuwanderung) kommt
    double evo_stagnation_threshold; // ab dieser Stagnation (0..1) driftet die Welt zusaetzlich
    double evo_stagnation_drift;   // Schrittweite der Welt-Drift je Fenster bei Stagnation 1 (0 = aus)
    double evo_graze_rate, evo_graze_efficiency;
    double evo_catch_efficiency, evo_body_value;
    double evo_birth_overhead;
    int    evo_max_age;
    double evo_predation_size_ratio;   // Hunter frisst nur Preys bis x eigene Masse (0 = jede Groesse)
    double evo_mutation_start;     // Startwert des Mutations-Gens
    double evo_weight_sigma;       // Gewichtsrauschen = Mutations-Gen x dieser Wert
    double evo_arch_mutation;      // Wahrscheinlichkeit je Geburt fuer +-1 Neuron (Encoder oder GRU)
    double evo_sexual_start;       // Anteil der Startagenten mit Gen "sexuell"
    double evo_threshold_start, evo_invest_start;
    double evo_look_spread;        // Streuung der Aussehens-Gene der Startagenten um die Mitte (0 = alle gleich)
    double evo_tolerance_start;    // Startwert des Toleranz-Gens fuer die Partnerwahl (2 = jeder wird akzeptiert)
    int    evo_fertility_prey, evo_fertility_hunter;   // Startwert des Fruchtbarkeits-Gens (Steps bis fruchtbar)
    double evo_init_scale;         // Ausgangsschicht der Zufallsnetze
    double evo_connect_start;      // Anteil der moeglichen Verbindungen, die ein Zufallsnetz hat
    double evo_wiring_start;       // Startwert des Verdrahtungs-Gens (Anteil "hinzufuegen" bei Verbindungs-Mutationen)
    double evo_weight_mutations;   // erwartete Gewichts-Mutationen je Geburt = Mutations-Gen x dieser Wert
    double evo_struct_mutations;   // erwartete Verbindungs-Mutationen (hinzu/weg) je Geburt = Mutations-Gen x dieser Wert
    double evo_cost_synapse;       // Energie je Verbindung und Step
    double evo_hebb_start;         // Startwert des Hebb-Staerke-Gens (0 = keine Plastizitaet)
    double evo_hebb_mut;           // Schrittweite der Hebb-Staerke bei Mutation (x Mutations-Gen / 0.05)
    double evo_hebb_clip;          // Hebb-Lernen haelt Gewichte in +-dieser Grenze
    double evo_action_noise;
    int    evo_baseline_steps;     // so lange wird die Zufalls-Ueberlebensdauer gemessen
    double evo_easy_target;        // leichter Modus endet bei Ueberlebensdauer >= x * Zufalls-Basislinie (beide Arten)
    double evo_easy_cost_factor;   // Kosten im leichten Modus x
    double evo_easy_grass_factor;  // Graswachstum im leichten Modus x
    int    evo_easy_max_steps;     // spaetestens dann endet der leichte Modus
    int    evo_easy_ramp_steps;    // Uebergang leicht -> normal
    int    evo_survival_window;    // Steps im gleitenden Mittel der Ueberlebensdauer
    // Sonstiges
    int    save_every_epochs;
    int    auto_count;
    cfg_automation autos[CFG_AUTO_MAX];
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
    int            scope;   // CFG_SCOPE_RL (0, Standard) oder CFG_SCOPE_EVO; gemeinsame siehe cfg_param_scope()
} cfg_param;

#define CFG_SCOPE_RL   0
#define CFG_SCOPE_EVO  1
#define CFG_SCOPE_BOTH 2
int cfg_param_scope(const cfg_param* p);
// Kurze Erklaerung eines Parameters (Tooltip im Startfenster); NULL wenn keine hinterlegt ist.
const wchar_t* cfg_param_help(const char* key);
// Evolutions-Modus: ist der Wert genetisch veraenderlich? Immer ein Satz (fuer den Tooltip), nie NULL.
const wchar_t* cfg_param_genetics(const char* key);
// Felder des Startfensters in Anzeige-Reihenfolge: Kategorie-Ueberschriften (param = -1) und Parameter (Registry-Index).
typedef struct cfg_layout_item { int param; const wchar_t* header; } cfg_layout_item;
int cfg_layout_items(bool evo, cfg_layout_item* out, int max);
static inline bool cfg_param_visible(const cfg_param* p, bool evo_mode){
    int s = cfg_param_scope(p);
    return s == CFG_SCOPE_BOTH || (s == CFG_SCOPE_EVO) == evo_mode;
}

#define CFG_NO_MIN (-1e30)
#define CFG_NO_MAX ( 1e30)

// Hunter-Plaetze: Start-Hunter + Platz fuer Nachwuchs (nur wenn Hunter sich teilen koennen; nicht im Everything-Mode).
static inline int cfg_hunter_slots(const sim_config* cfg){
    int slots = cfg->hunter_count;
    if(cfg->hunter_birth_catches > 0 && !cfg->everything_mode && cfg->hunter_max > slots) slots = cfg->hunter_max;
    return slots > MAX_HUNTER_SLOTS ? MAX_HUNTER_SLOTS : slots;
}

// Zusatz-Inputs der Regeln (hinter dem Tail, in dieser Reihenfolge):
// Energie 1 (eigene Energie), Hoehenkarte 3 (Hoehe, Steigung x/y), Hoehle 3 (in Hoehle, Naehe-Vektor zur naechsten).
#define RULE_INPUT_ENERGY 1
#define RULE_INPUT_HEIGHT 3
#define RULE_INPUT_CAVE   3
#define HIVE_INPUT_EXTRA  2   // je weiterem Hunter im Hive: relative Position x/y

// Beobachtung eines einzelnen Agenten: normal 5 Nachbarn x 4 + Tail, im Everything-Mode
// agent_input_cap feste Agenten-Slots x 4 + Tail; dazu die Regel-Inputs.
static inline int cfg_agent_obs(const sim_config* cfg){
    int base = cfg->everything_mode ? 4 * cfg->agent_input_cap + NN_INPUT_TAIL : NN_INPUT;
    return base + (cfg->rule_energy ? RULE_INPUT_ENERGY : 0) + (cfg->rule_height_map ? RULE_INPUT_HEIGHT : 0)
                + (cfg->rule_cave ? RULE_INPUT_CAVE : 0);
}

// Effektive Input-Dimension der Netze. Hive-Mind: das eine Hunter-Netz sieht die Beobachtungen aller Hunter
// (eigene zuerst, dann die der anderen mit ihrer relativen Position); Preys bekommen ihre Beobachtung, Rest 0.
static inline int cfg_nn_input(const sim_config* cfg){
    int obs = cfg_agent_obs(cfg);
    return cfg->rule_hive_mind ? obs + (cfg_hunter_slots(cfg) - 1) * (obs + HIVE_INPUT_EXTRA) : obs;
}

// Regeln, die die Bedeutung der Inputs aendern (Checkpoints passen nur bei gleicher Maske).
static inline int cfg_rule_mask(const sim_config* cfg){
    return (cfg->rule_energy ? 1 : 0) | (cfg->rule_height_map ? 2 : 0) | (cfg->rule_cave ? 4 : 0) | (cfg->rule_hive_mind ? 8 : 0);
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
// Aktiven Modus um aktuelle Werte variieren; Kombinationen danach mit cfg_validate pruefen.
void             cfg_randomize(sim_config* cfg, unsigned int* rng);
// Wie cfg_validate, schreibt aber jede Anpassung ("Label: alt -> neu; ...") nach out. Rueckgabe: Anzahl Anpassungen.
int              cfg_validate_report(sim_config* cfg, wchar_t* out, int out_size);
// Automatisierung: Wert des Parameters in einer Epoche (start = eingestellter Wert); Kurvenform aus bend.
double cfg_automation_value(const cfg_automation* au, double start, int epoch);
// Kann ein Parameter automatisiert werden (Zahl, kein Neustart noetig)?
bool cfg_automatable(const cfg_param* p);
// Parameter fuer die Auswahlliste: die wichtigsten zuerst, dann alle uebrigen automatisierbaren (Registry-Reihenfolge).
int cfg_automation_candidates(const cfg_param** out, int max_count);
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
