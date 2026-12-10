#include <stdlib.h>
#include <stdbool.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#include <omp.h>
#include "Config.h"
#include "NeuralLogic.h"
#include "Simulation.h"
#include "Training.h"

// ===== Population Based Training: Hyperparameter je Sippe =====

// HP_LOG: multiplikativ mutieren (Wert x Faktor). HP_LOG_ONE_MINUS: Werte nahe 1 (gamma, Adam-Betas) werden
// ueber 1 - Wert mutiert, sonst wuerde x1.25 sofort ueber 1 springen.
typedef enum { HP_LOG, HP_LOG_ONE_MINUS } hp_scale;

typedef struct hp_desc{
    size_t cfg_offset;
    size_t hp_offset;
    bool is_int;
    hp_scale scale;
    double min, max;
    double mutate_max;   // Obergrenze, ueber die Mutation/Start-Streuung nicht hinaustreiben (eigene Werte darueber bleiben)
} hp_desc;

#define HP_D(field, scale_, lo, hi) {offsetof(sim_config, field), offsetof(tribe_hparams, field), false, scale_, lo, hi, hi}
#define HP_I(field, lo, hi)         {offsetof(sim_config, field), offsetof(tribe_hparams, field), true, HP_LOG, lo, hi, hi}
#define HP_W(field, lo, hi, mut)    {offsetof(sim_config, field), offsetof(tribe_hparams, field), true, HP_LOG, lo, hi, mut}

static const hp_desc hp_table[] = {
    HP_D(actor_lr,          HP_LOG,           1e-6,  0.1),
    HP_D(adam_beta1,        HP_LOG_ONE_MINUS, 0.0,   0.999),
    HP_D(adam_beta2,        HP_LOG_ONE_MINUS, 0.9,   0.99999),
    HP_D(rl_gamma,          HP_LOG_ONE_MINUS, 0.5,   0.9999),
    HP_D(action_std,        HP_LOG,           0.01,  1.0),
    HP_D(grad_clip,         HP_LOG,           0.1,   1e30),
    HP_D(advantage_ema,     HP_LOG,           1e-5,  1.0),
    HP_D(action_z_clip,     HP_LOG,           0.5,   1e30),
    HP_D(mutation_strength, HP_LOG,           1e-5,  10.0),
    HP_D(gae_lambda,        HP_LOG_ONE_MINUS, 0.0,   0.999),
    HP_I(adam_batch,        8,                1000000000),
    // Fenster: Speicher waechst mit der Laenge, daher treibt die Mutation sie nicht ueber 128 / 32 hinaus;
    // ein groesserer eingestellter Wert wird aber genommen.
    HP_W(rl_n_step,         1,                PBT_N_STEP_MAX, 128),
    HP_W(bptt_steps,        1,                PBT_BPTT_MAX,   32),
};
#define HP_COUNT ((int)(sizeof(hp_table) / sizeof(hp_table[0])))

static double hp_from_cfg(const sim_config* cfg, const hp_desc* d){
    const char* base = (const char*)cfg + d->cfg_offset;
    return d->is_int ? (double)*(const int*)base : *(const double*)base;
}

static double hp_get(const tribe_hparams* hp, const hp_desc* d){
    const char* base = (const char*)hp + d->hp_offset;
    return d->is_int ? (double)*(const int*)base : *(const double*)base;
}

static void hp_set(tribe_hparams* hp, const hp_desc* d, double value){
    value = clamp(value, d->min, d->max);
    char* base = (char*)hp + d->hp_offset;
    if(d->is_int) *(int*)base = (int)lround(value);
    else *(double*)base = value;
}

// Wert x Faktor im passenden Raum. Ganzzahlen bewegen sich mindestens um 1, sonst blieben kleine Werte
// (z. B. N-Step 2 x 1.25 = 2.5 -> 2) fuer immer stehen.
static double hp_scaled(const hp_desc* d, double value, double factor){
    if(d->is_int){
        double scaled = round(value * factor);
        if(scaled == value) scaled = value + (factor > 1.0 ? 1.0 : -1.0);
        return scaled;
    }
    if(d->scale == HP_LOG_ONE_MINUS) return 1.0 - (1.0 - value) * factor;
    return value * factor;
}

// Startwerte einer Sippe: log-gleichverteilt in [Wert / spread, Wert * spread], damit die Population
// von Anfang an verschiedene Einstellungen ausprobiert.
static void hp_init_tribe(tribe_hparams* hp, const sim_config* cfg){
    double log_spread = log(cfg->pbt_init_spread);
    for(int k = 0; k < HP_COUNT; k++){
        const hp_desc* d = &hp_table[k];
        double factor = exp(rand_range(-1.0, 1.0) * log_spread);
        double value = hp_from_cfg(cfg, d);
        double v = d->is_int ? round(value * factor) : hp_scaled(d, value, factor);
        double cap = value > d->mutate_max ? value : d->mutate_max;
        hp_set(hp, d, v > cap ? cap : v);
    }
}

// PBT-Explore: jeder Hyperparameter wird mit pbt_perturb multipliziert oder dadurch geteilt.
static void hp_perturb(tribe_hparams* hp, double perturb){
    for(int k = 0; k < HP_COUNT; k++){
        const hp_desc* d = &hp_table[k];
        double factor = rand01() < 0.5 ? perturb : 1.0 / perturb;
        double value = hp_get(hp, d);
        double v = hp_scaled(d, value, factor);
        double cap = value > d->mutate_max ? value : d->mutate_max;
        hp_set(hp, d, v > cap ? cap : v);
    }
}

// Sexuelle Fortpflanzung: jeder Hyperparameter des Kindes stammt zufaellig von einem der beiden Eltern.
static void hp_crossover(tribe_hparams* child, const tribe_hparams* a, const tribe_hparams* b){
    *child = *a;
    for(int k = 0; k < HP_COUNT; k++){
        const hp_desc* d = &hp_table[k];
        if(rand01() < 0.5) hp_set(child, d, hp_get(b, d));
    }
}

// Wurde ein (PBT-Start)-Wert im GUI geaendert, uebernehmen ihn alle Sippen; sonst bleibt die Evolution unberuehrt.
static void hp_apply_center_edits(arena* a){
    for(int k = 0; k < HP_COUNT; k++){
        const hp_desc* d = &hp_table[k];
        double value = hp_from_cfg(&a->cfg, d);
        if(value == hp_from_cfg(&a->hp_center, d)) continue;
        for(int s = 0; s < 2 * SIPPEN_MAX; s++) hp_set(&a->tribe_hp[s], d, value);
    }
    a->hp_center = a->cfg;
}

static void update_hp_metrics(arena* a){
    int hunter_tribes = sim_hunter_sippen(&a->cfg);
    int prey_tribes = sim_sippen_count(&a->cfg, a->count_agents_base - a->hunter_slots);
    double std_sum = 0.0, lr_sum = 0.0, n_sum = 0.0, h_sum = 0.0, l_sum = 0.0, m_sum = 0.0, lambda_sum = 0.0, ev_sum = 0.0;
    int count = 0;
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        bool used = s < SIPPEN_MAX ? s < hunter_tribes : s - SIPPEN_MAX < prey_tribes;
        if(!used) continue;
        std_sum += a->tribe_hp[s].action_std;
        lr_sum += a->tribe_hp[s].actor_lr;
        n_sum += a->tribe_hp[s].rl_n_step;
        lambda_sum += a->tribe_hp[s].gae_lambda;
        ev_sum += a->critic_ev[s];
        h_sum += a->brains[s].L.hidden;
        l_sum += a->brains[s].L.layers;
        m_sum += a->brains[s].L.memory;
        count++;
    }
    a->current_action_std = std_sum / count;
    a->mean_actor_lr = lr_sum / count;
    a->mean_n_step = n_sum / count;
    a->mean_gae_lambda = lambda_sum / count;
    a->mean_critic_ev = ev_sum / count;
    a->mean_hidden = h_sum / count;
    a->mean_layers = l_sum / count;
    a->mean_memory = m_sum / count;
}

static bool mutate_architecture(arena* a, int slot);

// ===== Verlauf und Training =====

void arena_free_history(arena* a){
    free(a->hist_input);
    free(a->hist_h);
    free(a->hist_mean);
    free(a->hist_action);
    free(a->hist_value);
    free(a->hist_ch);
    free(a->hist_adv);
    free(a->hist_ret);
    free(a->hist_reward);
    free(a->hist_terminal);
    a->hist_input = a->hist_h = a->hist_mean = a->hist_action = a->hist_value = a->hist_ch = a->hist_reward = NULL;
    a->hist_adv = a->hist_ret = NULL;
    a->hist_terminal = NULL;
    a->hist_capacity = 0;
}

// Ring je Agent: Platz fuer ein volles BPTT-Fenster plus die N Steps, deren GAE (N Rewards + Wert danach) noch fehlt.
static bool alloc_history(arena* a){
    arena_free_history(a);
    int capacity = 0;
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        int need = a->tribe_hp[s].rl_n_step + a->tribe_hp[s].bptt_steps + 2;
        if(need > capacity) capacity = need;
    }
    // PPO: das Rollout bleibt liegen, bis alle Durchgaenge gelaufen sind (in der Zeit kommen weitere Steps dazu).
    if(a->cfg.ppo && a->cfg.ppo_rollout + 2 > capacity) capacity = a->cfg.ppo_rollout + 2;
    // Platz nur fuer so viele Agenten-Indizes, wie leben koennen (+ tote Startplaetze, die nicht wiederverwendet
    // werden); Geburten darueber hinaus unterbleiben.
    int agents = sim_agent_limit(a) + a->count_agents_base;
    if(agents > a->max_live_agents) agents = a->max_live_agents;
    a->hist_agents = agents;
    size_t rows = (size_t)agents * (size_t)capacity;
    a->hist_capacity = capacity;
    a->hist_input = malloc(sizeof(double) * rows * (size_t)a->layout.input);
    a->hist_h = malloc(sizeof(double) * rows * (size_t)a->h_stride);
    a->hist_mean = malloc(sizeof(double) * rows * NN_OUTPUT);
    a->hist_action = malloc(sizeof(double) * rows * NN_OUTPUT);
    a->hist_value = malloc(sizeof(double) * rows);
    a->hist_ch = malloc(sizeof(double) * rows * (size_t)a->critic_layout.memory);
    a->hist_adv = malloc(sizeof(double) * rows);
    a->hist_ret = malloc(sizeof(double) * rows);
    a->hist_reward = malloc(sizeof(double) * rows);
    a->hist_terminal = malloc(rows);
    if(a->hist_input == NULL || a->hist_h == NULL || a->hist_mean == NULL || a->hist_action == NULL
       || a->hist_value == NULL || a->hist_ch == NULL || a->hist_adv == NULL || a->hist_ret == NULL || a->hist_reward == NULL || a->hist_terminal == NULL){
        arena_free_history(a);
        return false;
    }
    return true;
}

static inline size_t hist_row(const arena* a, int agent, int t){
    return (size_t)agent * (size_t)a->hist_capacity + (size_t)(t % a->hist_capacity);
}

// Thread-lokaler Puffer fuer ein BPTT-Fenster (Inputs am Stueck + Output-Gradienten).
static _Thread_local double* chunk_buf = NULL;
static _Thread_local size_t chunk_size = 0;

static double* chunk_scratch(size_t count){
    if(chunk_size < count){
        free(chunk_buf);
        chunk_buf = malloc(count * sizeof(double));
        chunk_size = count;
    }
    return chunk_buf;
}

// Trainiert die count aeltesten gespeicherten Steps des Agenten in einem BPTT-Durchlauf.
// Actor-Critic: Advantage per GAE ueber hoechstens rl_n_step Steps, delta_k = r_k + gamma V(k+1) - V(k), gewichtet
// mit (gamma lambda)^k; der Critic bootstrappt so alles jenseits des Fensters. Wie stark dem Critic vertraut wird,
// regelt lambda (PBT: Sippen mit schwachem Critic fahren mit lambda nahe 1 besser). Ziel des Critics = Advantage + V.
// Am Epochenende ohne Nachfolger wird V(k+1) durch V(k) ersetzt (abgeschnitten, nicht terminal).
// Das Netz wird ab dem gespeicherten GRU-Zustand vor dem ersten Step neu durchgerechnet.
static void train_chunk(arena* a, int i, int count){
    int slot = sim_brain_slot(a, i);
    const tribe_hparams* hp = &a->tribe_hp[slot];
    const neural_net* brain = &a->brains[slot];
    if(a->actor_grad[i].g == NULL || a->actor_grad[i].size != brain->L.param_count){
        grad_free(&a->actor_grad[i]);
        grad_alloc(&a->actor_grad[i], brain->L.param_count);
    }
    int I = a->layout.input;
    int CI = a->critic_layout.input;
    int t0 = a->hist_first[i];
    double* inputs = chunk_scratch((size_t)count * (size_t)(I + NN_OUTPUT + 1 + CI + NN_NET_OUTPUT));
    double* d_output = inputs + (size_t)count * (size_t)I;
    double* targets = d_output + (size_t)count * NN_OUTPUT;
    double* critic_in = targets + count;
    double* critic_d = critic_in + (size_t)count * (size_t)CI;
    agent_advantage_scale* scale = &a->advantage_scale[i];
    agent_train_stats* stats = &a->train_stats[i];
    double gamma = hp->rl_gamma;
    double gl = hp->rl_gamma * hp->gae_lambda;

    for(int k = 0; k < count; k++){
        int t = t0 + k;
        size_t row = hist_row(a, i, t);
        double v_t = a->hist_value[row];
        double gae = 0.0, weight = 1.0;
        for(int j = 0; j < hp->rl_n_step && t + j < a->hist_next[i]; j++){
            size_t rj = hist_row(a, i, t + j);
            bool terminal = a->hist_terminal[rj];
            double v_next = terminal ? 0.0 : (t + j + 1 < a->hist_next[i] ? a->hist_value[hist_row(a, i, t + j + 1)] : a->hist_value[rj]);
            gae += weight * (a->hist_reward[rj] + gamma * v_next - a->hist_value[rj]);
            weight *= gl;
            if(terminal) break;
        }
        double advantage = gae;
        if(!a->cfg.use_critic){
            // Ohne Critic (Vergleich): N-Step-Return ohne Bootstrap minus gleitendes Mittel je Agent.
            double ret = 0.0, discount = 1.0;
            for(int j = 0; j < hp->rl_n_step && t + j < a->hist_next[i]; j++){
                size_t rj = hist_row(a, i, t + j);
                ret += discount * a->hist_reward[rj];
                if(a->hist_terminal[rj]) break;
                discount *= gamma;
            }
            double rate_b = 1.0 / (double)(scale->count + 1);
            if(rate_b < hp->advantage_ema) rate_b = hp->advantage_ema;
            advantage = ret - scale->baseline;
            scale->baseline += rate_b * advantage;
        }
        double target = advantage + v_t;
        targets[k] = target;
        stats->value_err2 += (target - v_t) * (target - v_t);
        stats->target_sum += target;
        stats->target_sq += target * target;
        stats->value_sum += v_t;
        stats->adv_abs += fabs(advantage);

        // Massstab: anfangs ein normales Mittel der Quadrate, danach gleitend.
        double rate = 1.0 / (double)(++scale->count);
        if(rate < hp->advantage_ema) rate = hp->advantage_ema;
        scale->mean_square += rate * (advantage * advantage - scale->mean_square);
        double adv = clamp(advantage / sqrt(scale->mean_square + 1e-8), -a->cfg.advantage_clip, a->cfg.advantage_clip);

        memcpy(inputs + (size_t)k * (size_t)I, a->hist_input + row * (size_t)I, sizeof(double) * (size_t)I);
        const double* mean = a->hist_mean + row * NN_OUTPUT;
        const double* action = a->hist_action + row * NN_OUTPUT;
        double* d = d_output + (size_t)k * NN_OUTPUT;
        // Critic-Input wie beim Handeln: Beobachtung + Actor-GRU vor dem Step
        double* cin = critic_in + (size_t)k * (size_t)CI;
        memcpy(cin, a->hist_input + row * (size_t)I, sizeof(double) * (size_t)I);
        memcpy(cin + I, a->hist_h + row * (size_t)a->h_stride, sizeof(double) * (size_t)a->critic_mem_in);
        for(int o = 0; o < NN_NET_OUTPUT; o++) critic_d[(size_t)k * NN_NET_OUTPUT + o] = 0.0;
        // Policy-Gradient eines Gauss-Aktors, mit std^2 skaliert: -A * z, z = normierte Exploration.
        double std = a->agent_action_std[i];
        for(int o = 0; o < NN_OUTPUT; o++){
            double z = std > 0.0 ? clamp((action[o] - mean[o]) / std, -hp->action_z_clip, hp->action_z_clip) : 0.0;
            d[o] = -adv * z;
        }
        // (mean[0], mean[1]) ist die Wunschgeschwindigkeit, alles ueber Laenge 1 wird abgeschnitten. Jenseits davon
        // driftet die Laenge frei in die tanh-Saettigung, deshalb wird sie dort zurueck zu 1 gezogen.
        double radius = sqrt(mean[0] * mean[0] + mean[1] * mean[1]);
        if(radius > 1.0){
            d[0] += a->cfg.direction_reg * (radius - 1.0) * mean[0] / radius;
            d[1] += a->cfg.direction_reg * (radius - 1.0) * mean[1] / radius;
        }
        a->train_stats[i].actor_loss += fabs(adv);
        a->train_stats[i].updates++;
    }
    const double* h0 = a->hist_h + hist_row(a, i, t0) * (size_t)a->h_stride;
    nn_bptt(brain, &a->actor_grad[i], count, inputs, h0, d_output, NULL, 0.0, hp->grad_clip);
    if(a->cfg.use_critic){
        // Eigener Critic: Regression auf die Ziele, eigenes BPTT ab seinem gespeicherten GRU-Zustand.
        const neural_net* critic = &a->critics[slot];
        if(a->critic_grad[i].g == NULL || a->critic_grad[i].size != critic->L.param_count){
            grad_free(&a->critic_grad[i]);
            grad_alloc(&a->critic_grad[i], critic->L.param_count);
        }
        const double* ch0 = a->hist_ch + hist_row(a, i, t0) * (size_t)a->critic_layout.memory;
        // PopArt: der Critic lernt normierte Ziele; die Statistik wird erst beim Sammeln (seriell je Sippe) bewegt.
        double mu = a->critic_mu[slot], sigma = sim_critic_sigma(a, slot);
        for(int k = 0; k < count; k++){
            stats->norm_sum += targets[k];
            stats->norm_sq += targets[k] * targets[k];
            stats->norm_n += 1.0;
            targets[k] = (targets[k] - mu) / sigma;
        }
        // Fehler werden bei critic_huber Standardabweichungen abgeschnitten (Huber): einzelne Fang-Spitzen zaehlen,
        // dominieren das Lernen aber nicht.
        nn_bptt(critic, &a->critic_grad[i], count, critic_in, ch0, critic_d, targets, 1.0, a->cfg.critic_huber);
    }
    a->hist_first[i] += count;
}

static void train_remaining(arena* a, int i){
    if(a->cfg.ppo) return;   // PPO trainiert rollenweise (ppo_role_update)
    int window = a->tribe_hp[sim_brain_slot(a, i)].bptt_steps;
    while(a->hist_first[i] < a->hist_next[i]){
        int rest = a->hist_next[i] - a->hist_first[i];
        train_chunk(a, i, rest < window ? rest : window);
    }
}

// Traegt die Gradienten aller Agenten in die Netze ihrer Sippen ein und macht dort einen Adam-Schritt, sobald
// die Batch-Groesse der Sippe erreicht ist (flush_all: immer, damit am Epochenende nichts liegen bleibt).
// PopArt: Ziel-Statistik der Sippe nachfuehren und die Ausgabeschicht des Critics so umrechnen, dass seine
// Schaetzungen in Return-Einheiten gleich bleiben. Ohne Normierung (Rate 0) bleiben mu = 0, sigma = 1.
static void update_critic_norm(arena* a, int s){
    double sum = 0.0, sq = 0.0, n = 0.0;
    for(int i = 0; i < a->count_agents; i++){
        if(sim_brain_slot(a, i) != s || a->train_stats[i].norm_n <= 0.0) continue;
        sum += a->train_stats[i].norm_sum;
        sq += a->train_stats[i].norm_sq;
        n += a->train_stats[i].norm_n;
        a->train_stats[i].norm_sum = a->train_stats[i].norm_sq = a->train_stats[i].norm_n = 0.0;
    }
    if(n <= 0.0 || a->cfg.critic_norm_rate <= 0.0) return;
    double w = 1.0 - pow(1.0 - a->cfg.critic_norm_rate, n);
    double mu_old = a->critic_mu[s], sigma_old = sim_critic_sigma(a, s);
    a->critic_mu[s] = (1.0 - w) * a->critic_mu[s] + w * (sum / n);
    a->critic_nu[s] = (1.0 - w) * a->critic_nu[s] + w * (sq / n);
    double sigma_new = sim_critic_sigma(a, s);
    neural_net* c = &a->critics[s];
    for(int m = 0; m < c->L.memory; m++) NN_W_OUT(&c->L, c, NN_VALUE, m) *= sigma_old / sigma_new;
    NN_B_OUT(&c->L, c, NN_VALUE) = (sigma_old * NN_B_OUT(&c->L, c, NN_VALUE) + mu_old - a->critic_mu[s]) / sigma_new;
}

// Nur hier aendern sich die Gewichte. Parallel je Sippe: jede Sippe sammelt die Gradienten ihrer Agenten
// (jeder Agent gehoert zu genau einer Sippe, es gibt also keine gemeinsamen Schreibzugriffe).
static void apply_gradients(arena* a, bool flush_all){
    #pragma omp parallel for schedule(dynamic, 1) if(a->count_agents >= OMP_MIN_AGENTS)
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        for(int i = 0; i < a->count_agents; i++){
            if(sim_brain_slot(a, i) != s) continue;
            if(a->actor_grad[i].g != NULL && a->actor_grad[i].count > 0) adam_collect(&a->actor_adam[s], &a->actor_grad[i]);
            if(a->critic_grad[i].g != NULL && a->critic_grad[i].count > 0) adam_collect(&a->critic_adam[s], &a->critic_grad[i]);
        }
        update_critic_norm(a, s);
        const tribe_hparams* hp = &a->tribe_hp[s];
        if(flush_all || a->actor_adam[s].batch_count >= hp->adam_batch){
            adam_flush(&a->brains[s], &a->actor_adam[s], hp->actor_lr, hp->adam_beta1, hp->adam_beta2, a->cfg.adam_eps);
        }
        if(flush_all || a->critic_adam[s].batch_count >= hp->adam_batch){
            adam_flush(&a->critics[s], &a->critic_adam[s], hp->actor_lr, hp->adam_beta1, hp->adam_beta2, a->cfg.adam_eps);
        }
    }
}

// In einer HOF-Epoche spielt eine Gruppe komplett mit eingefrorenen Champions aus ihrer Hall of Fame.
// Die andere Gruppe lernt so auch gegen alte Strategien und verlernt sie nicht wieder.
// Ein Anker-Test ist faellig: abwechselnd werden Hunter (gegen Anker-Preys) und Preys (gegen Anker-Hunter) gemessen.
static bool select_anchor_epoch(arena* a, int epoch){
    if(a->cfg.anchor_eval_every <= 0 || epoch % a->cfg.anchor_eval_every != 0) return false;
    for(int attempt = 0; attempt < 2; attempt++){
        int measured = (epoch / a->cfg.anchor_eval_every + attempt) % 2;   // 0 = Hunter, 1 = Preys
        if(!a->anchor_valid[1 - measured]) continue;
        a->last_epoch_kind = measured == 0 ? EPOCH_ANCHOR_PREYS : EPOCH_ANCHOR_HUNTERS;
        return true;
    }
    return false;
}

static void select_epoch_opponents(arena* a, int epoch){
    a->last_epoch_kind = EPOCH_NORMAL;
    if(select_anchor_epoch(a, epoch)){
        int frozen_group = a->last_epoch_kind == EPOCH_ANCHOR_HUNTERS ? 0 : 1;
        for(int i = 0; i < a->count_agents; i++){
            bool frozen = (frozen_group == 0) == sim_is_hunter(a, i);
            a->agent_frozen[i] = frozen;
            a->agents[i].brain = frozen ? &a->anchor[frozen_group] : &a->brains[sim_brain_slot(a, i)];
            a->agent_action_std[i] = frozen ? a->anchor_std[frozen_group] : a->tribe_hp[sim_brain_slot(a, i)].action_std;
        }
        return;
    }
    if(rand01() < a->cfg.hof_epoch_probability){
        bool hunters_possible = a->hunter_hof.count > 0;
        bool preys_possible = a->prey_hof.count > 0;
        if(hunters_possible && preys_possible) a->last_epoch_kind = (rand() % 2 == 0) ? EPOCH_HOF_HUNTERS : EPOCH_HOF_PREYS;
        else if(hunters_possible) a->last_epoch_kind = EPOCH_HOF_HUNTERS;
        else if(preys_possible) a->last_epoch_kind = EPOCH_HOF_PREYS;
    }
    for(int i = 0; i < a->count_agents; i++){
        hall_of_fame* hof = NULL;
        if(a->last_epoch_kind == EPOCH_HOF_HUNTERS && sim_is_hunter(a, i)) hof = &a->hunter_hof;
        if(a->last_epoch_kind == EPOCH_HOF_PREYS && sim_is_prey(a, i)) hof = &a->prey_hof;
        a->agent_frozen[i] = hof != NULL;
        if(hof != NULL){
            int champion = rand() % hof->count;
            a->agents[i].brain = &hof->brains[champion];
            a->agent_action_std[i] = hof->action_std[champion];
        } else {
            a->agents[i].brain = &a->brains[sim_brain_slot(a, i)];
            a->agent_action_std[i] = a->tribe_hp[sim_brain_slot(a, i)].action_std;
        }
    }
}

// Automatisierte Parameter fuer diese Epoche setzen (Startwert = Wert bei Trainingsbeginn, auto_start).
static void apply_automations(arena* a, int epoch){
    for(int k = 0; k < a->cfg.auto_count; k++){
        const cfg_automation* au = &a->cfg.autos[k];
        const cfg_param* p = cfg_param_find(au->key);
        if(!cfg_automatable(p) || au->bypass) continue;   // Bypass: der von Hand gesetzte Wert gilt
        double v = cfg_automation_value(au, a->auto_start[k], epoch);
        if(v < p->min) v = p->min;
        if(v > p->max) v = p->max;
        cfg_set(&a->cfg, p, p->type == CFG_T_INT ? floor(v + 0.5) : v);
    }
}

static bool begin_training_epoch(arena* a, int epoch){
    apply_automations(a, epoch);
    hp_apply_center_edits(a);
    update_hp_metrics(a);
    int start_steps = a->cfg.start_steps_per_epoch < a->cfg.max_steps_per_epoch ? a->cfg.start_steps_per_epoch : a->cfg.max_steps_per_epoch;
    select_epoch_opponents(a, epoch);
    bool anchor_epoch = a->last_epoch_kind == EPOCH_ANCHOR_HUNTERS || a->last_epoch_kind == EPOCH_ANCHOR_PREYS;
    if(anchor_epoch){
        a->current_step_limit = a->cfg.anchor_eval_steps;   // feste Laenge, damit die Tests vergleichbar sind
    } else if(a->cfg.step_ramp_epochs > 1 && epoch <= a->cfg.step_ramp_epochs){
        a->current_step_limit = start_steps + (int)((double)(a->cfg.max_steps_per_epoch - start_steps) * (double)(epoch - 1) / (double)(a->cfg.step_ramp_epochs - 1));
    } else {
        a->current_step_limit = a->cfg.max_steps_per_epoch;
    }
    // Hunger-Curriculum: die Grenze faellt ueber hunter_starve_ramp Epochen linear von der Epochenlaenge (praktisch
    // aus) auf hunter_starve_factor x prey_split_steps. Ohne Anlauf verhungern untrainierte Hunter, bevor sie lernen.
    int target = (int)(a->cfg.hunter_starve_factor * (double)a->cfg.prey_split_steps);
    if(target <= 0 || anchor_epoch){
        a->starve_limit = 0;
    } else if(a->cfg.hunter_starve_ramp > 0 && epoch <= a->cfg.hunter_starve_ramp && a->current_step_limit > target){
        double f = (double)(epoch - 1) / (double)a->cfg.hunter_starve_ramp;
        a->starve_limit = a->current_step_limit + (int)((double)(target - a->current_step_limit) * f);
    } else {
        a->starve_limit = target;
    }

    a->last_epoch_actor_loss = 0.0;
    a->last_epoch_rl_updates = 0;
    a->last_epoch_culled = false;
    a->last_epoch_prey_culled = false;
    a->last_epoch_grew = false;
    a->last_epoch_plateau[0] = a->last_epoch_plateau[1] = false;
    a->last_anchor_score[0] = a->last_anchor_score[1] = NAN;
    a->alive_integral = 0.0;
    a->evolution_event_count = 0;

    if(!alloc_history(a)) return false;
    memset(a->hist_first, 0, sizeof(a->hist_first));
    memset(a->hist_next, 0, sizeof(a->hist_next));
    memset(a->train_stats, 0, sizeof(a->train_stats));
    return true;
}

// ===== PPO =====
// Jeder Agent sammelt ppo_rollout Steps. Dann rechnet der Critic die Werte des ganzen Rollouts mit seinen
// aktuellen Gewichten neu, GAE laeuft rueckwaerts ueber das Rollout (Bootstrap mit dem Wert danach), und das Rollout
// wird ppo_epochs mal trainiert: ein Durchgang je Simulations-Step, damit zwischen den Durchgaengen wirklich ein
// Adam-Schritt liegt. Der Actor-Gradient ist der geclippte PPO-Gradient: Verhaeltnis r = pi_neu(a) / pi_alt(a)
// (Gauss mit fester Streuung der Sippe, pi_alt = beim Handeln gespeichertes Mittel); ist r schon ausserhalb von
// 1 +- ppo_clip in Richtung des Advantage, traegt der Step nichts mehr bei.

// Frische Werte und GAE fuer die Zeilen hist_first .. hist_first + R - 1 (Zeile R, falls vorhanden, fuer den Bootstrap).
static void ppo_prepare(arena* a, int i, int R){
    int slot = sim_brain_slot(a, i);
    const tribe_hparams* hp = &a->tribe_hp[slot];
    const neural_net* critic = &a->critics[slot];
    int I = a->layout.input, CI = a->critic_layout.input, CM = a->critic_layout.memory;
    int t0 = a->hist_first[i];
    int rows = R + (t0 + R < a->hist_next[i] ? 1 : 0);
    double* cin = chunk_scratch((size_t)CI + (size_t)rows);
    double* value = cin + CI;
    double h[a->h_stride], h_next[a->h_stride], out[NN_NET_OUTPUT];
    memcpy(h, a->hist_ch + hist_row(a, i, t0) * (size_t)CM, sizeof(double) * (size_t)CM);
    double mu = a->critic_mu[slot], sigma = sim_critic_sigma(a, slot);
    for(int k = 0; k < rows; k++){
        size_t row = hist_row(a, i, t0 + k);
        memcpy(cin, a->hist_input + row * (size_t)I, sizeof(double) * (size_t)I);
        memcpy(cin + I, a->hist_h + row * (size_t)a->h_stride, sizeof(double) * (size_t)a->critic_mem_in);
        nn_step(critic, cin, h, h_next, out);
        memcpy(h, h_next, sizeof(double) * (size_t)CM);
        value[k] = mu + sigma * out[NN_VALUE];
    }
    agent_train_stats* stats = &a->train_stats[i];
    double gae = 0.0;
    for(int k = R - 1; k >= 0; k--){
        size_t row = hist_row(a, i, t0 + k);
        bool terminal = a->hist_terminal[row];
        double v_next = terminal ? 0.0 : (k + 1 < rows ? value[k + 1] : value[k]);
        if(terminal) gae = 0.0;
        double delta = a->hist_reward[row] + hp->rl_gamma * v_next - value[k];
        gae = delta + hp->rl_gamma * hp->gae_lambda * gae;
        a->hist_ret[row] = gae + value[k];
        a->hist_adv[row] = gae;
    }
    for(int k = 0; k < R; k++){
        size_t row = hist_row(a, i, t0 + k);
        double advantage = a->hist_adv[row], target = a->hist_ret[row];
        stats->value_err2 += (target - value[k]) * (target - value[k]);
        stats->target_sum += target;
        stats->target_sq += target * target;
        stats->value_sum += value[k];
        stats->adv_abs += fabs(advantage);
        stats->norm_sum += target;
        stats->norm_sq += target * target;
        stats->norm_n += 1.0;
    }
    a->ppo_len[i] = R;
}

// Ein Trainings-Durchgang ueber das Rollout, in BPTT-Fenstern (Actor geclippt, Critic auf die festen Ziele).
static void ppo_pass_run(arena* a, int i){
    int slot = sim_brain_slot(a, i);
    const tribe_hparams* hp = &a->tribe_hp[slot];
    const neural_net* brain = &a->brains[slot];
    const neural_net* critic = &a->critics[slot];
    if(a->actor_grad[i].g == NULL || a->actor_grad[i].size != brain->L.param_count){
        grad_free(&a->actor_grad[i]);
        grad_alloc(&a->actor_grad[i], brain->L.param_count);
    }
    if(a->critic_grad[i].g == NULL || a->critic_grad[i].size != critic->L.param_count){
        grad_free(&a->critic_grad[i]);
        grad_alloc(&a->critic_grad[i], critic->L.param_count);
    }
    int I = a->layout.input, CI = a->critic_layout.input, CM = a->critic_layout.memory, M = brain->L.memory;
    int R = a->ppo_len[i], t0 = a->hist_first[i];
    int window = hp->bptt_steps;
    double std = a->agent_action_std[i];
    double mu = a->critic_mu[slot], sigma = sim_critic_sigma(a, slot);
    for(int w0 = 0; w0 < R; w0 += window){
        int count = R - w0 < window ? R - w0 : window;
        double* inputs = chunk_scratch((size_t)count * (size_t)(I + NN_OUTPUT + 1 + CI + NN_NET_OUTPUT));
        double* d_output = inputs + (size_t)count * (size_t)I;
        double* targets = d_output + (size_t)count * NN_OUTPUT;
        double* critic_in = targets + count;
        double* critic_d = critic_in + (size_t)count * (size_t)CI;
        double h[a->h_stride], h_next[a->h_stride], mean_new[NN_OUTPUT];
        const double* h0 = a->hist_h + hist_row(a, i, t0 + w0) * (size_t)a->h_stride;
        memcpy(h, h0, sizeof(double) * (size_t)M);
        for(int k = 0; k < count; k++){
            size_t row = hist_row(a, i, t0 + w0 + k);
            double* in = inputs + (size_t)k * (size_t)I;
            memcpy(in, a->hist_input + row * (size_t)I, sizeof(double) * (size_t)I);
            nn_step(brain, in, h, h_next, mean_new);   // Mittel der aktuellen Politik
            memcpy(h, h_next, sizeof(double) * (size_t)M);
            const double* mean_old = a->hist_mean + row * NN_OUTPUT;
            const double* action = a->hist_action + row * NN_OUTPUT;
            double adv = a->hist_adv[row];
            double* d = d_output + (size_t)k * NN_OUTPUT;
            double log_ratio = 0.0;
            for(int o = 0; o < NN_OUTPUT; o++){
                double dn = action[o] - mean_new[o], dold = action[o] - mean_old[o];
                log_ratio += std > 0.0 ? -(dn * dn - dold * dold) / (2.0 * std * std) : 0.0;
            }
            double ratio = exp(clamp(log_ratio, -20.0, 20.0));
            bool clipped = (adv > 0.0 && ratio > 1.0 + a->cfg.ppo_clip) || (adv < 0.0 && ratio < 1.0 - a->cfg.ppo_clip);
            for(int o = 0; o < NN_OUTPUT; o++){
                double z = std > 0.0 ? clamp((action[o] - mean_new[o]) / std, -hp->action_z_clip, hp->action_z_clip) : 0.0;
                d[o] = clipped ? 0.0 : -adv * ratio * z;
            }
            double radius = sqrt(mean_new[0] * mean_new[0] + mean_new[1] * mean_new[1]);
            if(radius > 1.0){
                d[0] += a->cfg.direction_reg * (radius - 1.0) * mean_new[0] / radius;
                d[1] += a->cfg.direction_reg * (radius - 1.0) * mean_new[1] / radius;
            }
            a->train_stats[i].actor_loss += fabs(adv);
            a->train_stats[i].updates++;
            double* cin = critic_in + (size_t)k * (size_t)CI;
            memcpy(cin, in, sizeof(double) * (size_t)I);
            memcpy(cin + I, a->hist_h + row * (size_t)a->h_stride, sizeof(double) * (size_t)a->critic_mem_in);
            for(int o = 0; o < NN_NET_OUTPUT; o++) critic_d[(size_t)k * NN_NET_OUTPUT + o] = 0.0;
            targets[k] = (a->hist_ret[row] - mu) / sigma;
        }
        nn_bptt(brain, &a->actor_grad[i], count, inputs, h0, d_output, NULL, 0.0, hp->grad_clip);
        const double* ch0 = a->hist_ch + hist_row(a, i, t0 + w0) * (size_t)CM;
        nn_bptt(critic, &a->critic_grad[i], count, critic_in, ch0, critic_d, targets, 1.0, a->cfg.critic_huber);
    }
}

// Synchrones PPO-Update einer Rolle (0 = Hunter, 1 = Preys): alle lernenden Agenten der Rolle geben ihre gesammelten
// Entscheidungen ab (die letzte bleibt als Bootstrap-Zeile fuer das naechste Rollout liegen, ausser bei Tod oder am
// Epochenende). Frische Critic-Werte + GAE je Agent, Advantage ueber den ganzen Batch normiert, dann ppo_epochs
// Durchgaenge mit je ppo_minibatches Minibatches (Agenten zufaellig verteilt), nach jedem Minibatch ein Adam-Schritt.
static void ppo_role_update(arena* a, int group, bool final){
    int list[MAX_COUNT_AGENTS];
    int count = 0;
    for(int i = 0; i < a->count_agents && i < a->hist_agents; i++){
        if((group == 0) != sim_is_hunter(a, i) || a->agent_frozen[i]) continue;
        int rows = a->hist_next[i] - a->hist_first[i];
        if(rows <= 0) continue;
        bool done = final || a->hist_terminal[hist_row(a, i, a->hist_next[i] - 1)] || a->agents[i].tot;
        int R = done ? rows : rows - 1;
        if(R <= 0) continue;
        a->ppo_len[i] = R;
        list[count++] = i;
    }
    a->role_samples[group] = 0;
    if(count == 0) return;

    #pragma omp parallel for schedule(dynamic, 1) if(count >= 4)
    for(int k = 0; k < count; k++) ppo_prepare(a, list[k], a->ppo_len[list[k]]);
    // PopArt-Statistik mit den neuen Zielen, Advantage-Normierung ueber den ganzen Batch
    int slot_first = group == 0 ? 0 : SIPPEN_MAX;
    for(int s = slot_first; s < slot_first + SIPPEN_MAX; s++) update_critic_norm(a, s);
    double sum = 0.0, sq = 0.0, n = 0.0;
    for(int k = 0; k < count; k++){
        int i = list[k];
        for(int t = 0; t < a->ppo_len[i]; t++){
            double v = a->hist_adv[hist_row(a, i, a->hist_first[i] + t)];
            sum += v; sq += v * v; n += 1.0;
        }
    }
    double mean = sum / n, sd = sqrt(fmax(sq / n - mean * mean, 1e-12));
    for(int k = 0; k < count; k++){
        int i = list[k];
        for(int t = 0; t < a->ppo_len[i]; t++){
            size_t row = hist_row(a, i, a->hist_first[i] + t);
            a->hist_adv[row] = clamp((a->hist_adv[row] - mean) / sd, -a->cfg.advantage_clip, a->cfg.advantage_clip);
        }
    }

    int mb_count = a->cfg.ppo_minibatches < count ? a->cfg.ppo_minibatches : count;
    for(int epoch = 0; epoch < a->cfg.ppo_epochs; epoch++){
        for(int k = count - 1; k > 0; k--){
            int j = rand() % (k + 1);
            int tmp = list[k]; list[k] = list[j]; list[j] = tmp;
        }
        for(int mb = 0; mb < mb_count; mb++){
            int lo = mb * count / mb_count, hi = (mb + 1) * count / mb_count;
            #pragma omp parallel for schedule(dynamic, 1) if(hi - lo >= 4)
            for(int k = lo; k < hi; k++) ppo_pass_run(a, list[k]);
            for(int s = slot_first; s < slot_first + SIPPEN_MAX; s++){
                bool used = false;
                for(int k = lo; k < hi; k++){
                    int i = list[k];
                    if(sim_brain_slot(a, i) != s) continue;
                    used = true;
                    if(a->actor_grad[i].g != NULL) adam_collect(&a->actor_adam[s], &a->actor_grad[i]);
                    if(a->critic_grad[i].g != NULL) adam_collect(&a->critic_adam[s], &a->critic_grad[i]);
                }
                if(!used) continue;
                const tribe_hparams* hp = &a->tribe_hp[s];
                adam_flush(&a->brains[s], &a->actor_adam[s], hp->actor_lr, hp->adam_beta1, hp->adam_beta2, a->cfg.adam_eps);
                adam_flush(&a->critics[s], &a->critic_adam[s], hp->actor_lr, hp->adam_beta1, hp->adam_beta2, a->cfg.adam_eps);
            }
        }
    }
    for(int k = 0; k < count; k++) a->hist_first[list[k]] += a->ppo_len[list[k]];
}

// Nach jedem Simulations-Step: Rewards je Agent aufsummieren; ist das Entscheidungs-Intervall des Agenten vorbei
// (act_timer == 0) oder ist er gestorben, wird ein Uebergang gespeichert (Beobachtung, GRU-Zustaende, Aktion und
// Wert der letzten Entscheidung + Summe der Rewards seitdem).
static void record_training_step(arena* a){
    int I = a->layout.input;
    #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(a->count_agents >= OMP_MIN_AGENTS)
    for(int i = 0; i < a->count_agents; i++){
        if(!a->step_active[i] || a->agent_frozen[i] || !a->has_decision[i] || i >= a->hist_agents) continue;
        a->acc_reward[i] += a->step_reward[i] + a->step_shaping[i];
        bool terminal = a->agents[i].tot || a->alive_prey <= 0 || a->alive_hunters <= 0;
        if(a->act_timer[i] > 0 && !terminal) continue;
        size_t row = hist_row(a, i, a->hist_next[i]);
        memcpy(a->hist_input + row * (size_t)I, a->step_input + (size_t)i * (size_t)I, sizeof(double) * (size_t)I);
        memcpy(a->hist_h + row * (size_t)a->h_stride, a->step_h_prev + (size_t)i * (size_t)a->h_stride, sizeof(double) * (size_t)a->h_stride);
        memcpy(a->hist_mean + row * NN_OUTPUT, a->step_mean[i], sizeof(double) * NN_OUTPUT);
        memcpy(a->hist_action + row * NN_OUTPUT, a->step_action[i], sizeof(double) * NN_OUTPUT);
        a->hist_value[row] = a->step_value[i];
        memcpy(a->hist_ch + row * (size_t)a->critic_layout.memory, a->critic_h_prev + (size_t)i * (size_t)a->critic_layout.memory,
               sizeof(double) * (size_t)a->critic_layout.memory);
        a->hist_reward[row] = a->acc_reward[i];
        a->hist_terminal[row] = terminal;
        a->hist_next[i]++;
        a->acc_reward[i] = 0.0;
        a->has_decision[i] = !terminal;

        if(a->cfg.ppo) continue;   // PPO: rollenweise, siehe unten
        if(terminal){
            train_remaining(a, i);
        } else {
            // Step t ist trainierbar, sobald seine N Rewards und der Wert danach da sind; in vollen BPTT-Fenstern.
            const tribe_hparams* hp = &a->tribe_hp[sim_brain_slot(a, i)];
            while(a->hist_next[i] - hp->rl_n_step - a->hist_first[i] >= hp->bptt_steps) train_chunk(a, i, hp->bptt_steps);
        }
    }
    if(a->cfg.ppo){
        // Update einer Rolle, sobald ihr Batch voll ist oder ein Agent sein Rollout-Maximum erreicht hat
        int samples[2] = {0, 0};
        bool full[2] = {false, false};
        for(int i = 0; i < a->count_agents && i < a->hist_agents; i++){
            if(a->agent_frozen[i]) continue;
            int g = sim_is_hunter(a, i) ? 0 : 1;
            int rows = a->hist_next[i] - a->hist_first[i];
            samples[g] += rows;
            if(rows >= a->cfg.ppo_rollout) full[g] = true;
        }
        for(int g = 0; g < 2; g++){
            a->role_samples[g] = samples[g];
            if(samples[g] >= a->cfg.ppo_batch || full[g]) ppo_role_update(a, g, false);
        }
        return;
    }
    apply_gradients(a, false);
}

// Fitness einer Epoche = z-Score des Epochen-Scores innerhalb der eigenen Gruppe.
// Damit sind Epochen mit unterschiedlicher Laenge, Preyzahl und Gegnerstaerke vergleichbar.
static double score_group(arena* a, int first, int count, bool learned, bool with_offspring){
    double raw_sum = 0.0;
    double value[MAX_COUNT_AGENTS];
    double sum = 0.0;
    // Nur Agenten, die in dieser Epoche gelebt haben (leere Hunter-Plaetze bekommen z = 0).
    int lived = 0;
    for(int i = first; i < first + count; i++){
        if(a->life_steps[i] <= 0) continue;
        raw_sum += a->agents[i].score;
        value[i] = a->agents[i].score + (with_offspring ? a->cfg.prey_offspring_bonus * (double)a->lineage_offspring[i] : 0.0);
        sum += value[i];
        lived++;
    }
    if(lived == 0){
        for(int i = first; i < first + count; i++) a->agent_fitness[i] = 0.0;
        return 0.0;
    }
    double mean = sum / (double)lived;
    double variance = 0.0;
    for(int i = first; i < first + count; i++){
        if(a->life_steps[i] > 0) variance += (value[i] - mean) * (value[i] - mean);
    }
    double deviation = sqrt(variance / (double)lived);
    for(int i = first; i < first + count; i++){
        a->agent_fitness[i] = (learned && deviation > 1e-9 && a->life_steps[i] > 0) ? (value[i] - mean) / deviation : 0.0;
        if(learned) a->fitness_sum[i] += a->agent_fitness[i];
    }
    return raw_sum / (double)lived;
}

static void add_evolution_event(arena* a, char group, char type, int target, int source, double target_fitness, double source_fitness){
    if(a->evolution_event_count >= 2 * MAX_COUNT_AGENTS) return;
    evolution_event* event = &a->evolution_events[a->evolution_event_count++];
    const neural_net* net = type == 'H' ? &(group == 'H' ? &a->hunter_hof : &a->prey_hof)->brains[target] : &a->brains[target];
    event->hidden = net->L.hidden;
    event->layers = net->L.layers;
    event->memory = net->L.memory;
    event->group = group;
    event->type = type;
    event->target = target;
    event->source = source;
    event->target_fitness = target_fitness;
    event->source_fitness = source_fitness;
}

// Ende einer Generation (PBT exploit + explore): die Fitness einer Sippe ist das Mittel ihrer Agenten. Die beste
// Sippe kommt in die Hall of Fame. Die schlechtesten (merz_faktor, mindestens eine, sobald es zwei Sippen gibt)
// werden durch Kopien guter Sippen ersetzt: Gewichte, Adam-Zustand und Hyperparameter. Danach werden die kopierten
// Hyperparameter mutiert, jede zweite Kopie bekommt zusaetzlich Rauschen auf die Gewichte.
// slot_base: 0 fuer Hunter-Sippen, SIPPEN_MAX fuer Prey-Sippen (kompakte Slots).
static bool evolve_group(arena* a, char group, int agent_first, int count, int slot_base, hall_of_fame* hof, int* generation_epochs, int* generation, int epoch){
    (*generation_epochs)++;
    if(*generation_epochs < a->cfg.stichproben_groesse) return false;

    int sippen = group == 'H' ? sim_hunter_sippen(&a->cfg) : sim_sippen_count(&a->cfg, count);
    double sippen_fitness[SIPPEN_MAX] = {0.0};
    int members[SIPPEN_MAX] = {0};
    for(int i = agent_first; i < agent_first + count; i++){
        sippen_fitness[sim_brain_slot(a, i) - slot_base] += a->fitness_sum[i];
        members[sim_brain_slot(a, i) - slot_base]++;
    }
    // Sippen absteigend nach Fitness sortieren (Insertion-Sort, SIPPEN_MAX ist klein).
    int order[SIPPEN_MAX];
    double fit[SIPPEN_MAX];
    for(int s = 0; s < sippen; s++){
        order[s] = s;
        fit[s] = members[s] > 0 ? sippen_fitness[s] / (double)members[s] : 0.0;
    }
    for(int s = 1; s < sippen; s++){
        int o = order[s];
        double f = fit[s];
        int k = s - 1;
        while(k >= 0 && fit[k] < f){
            fit[k + 1] = fit[k];
            order[k + 1] = order[k];
            k--;
        }
        fit[k + 1] = f;
        order[k + 1] = o;
    }
    double samples = (double)*generation_epochs;

    int group_index = group == 'H' ? 0 : 1;
    int slot = hof->count < HOF_SIZE ? hof->count++ : rand() % HOF_SIZE;
    copy_brain(&hof->brains[slot], &a->brains[slot_base + order[0]]);
    hof->fitness[slot] = fit[0] / samples;
    hof->action_std[slot] = a->tribe_hp[slot_base + order[0]].action_std;
    hof->epoch[slot] = epoch;
    a->hof_last[group_index] = slot;
    add_evolution_event(a, group, 'H', slot, slot_base + order[0], 0.0, hof->fitness[slot]);
    // Der erste Champion einer Gruppe wird ihr Anker: ab jetzt wird die andere Gruppe an ihm gemessen.
    if(!a->anchor_valid[group_index]){
        copy_brain(&a->anchor[group_index], &a->brains[slot_base + order[0]]);
        a->anchor_std[group_index] = a->tribe_hp[slot_base + order[0]].action_std;
        a->anchor_valid[group_index] = true;
    }
    // PBT der Netzform: nach einem Plateau bekommen alle Kopien dieser Generation eine Formmutation,
    // sonst jede Kopie mit arch_mutation_prob. Bei nur einer Sippe mutiert sie selbst (keine Auswahl moeglich).
    bool arch_round = a->cfg.pbt_architecture && a->arch_pending[group_index];
    if(arch_round) a->arch_pending[group_index] = false;

    int replace_count = (int)((double)sippen * a->cfg.merz_faktor);
    if(replace_count < 1 && sippen >= 2 && a->cfg.merz_faktor > 0.0) replace_count = 1;
    if(replace_count > sippen - 1) replace_count = sippen - 1;
    for(int k = 0; k < replace_count; k++){
        int r = rand() % (sippen - replace_count);   // Quelle: eine der nicht ersetzten (besseren) Sippen
        int target = slot_base + order[sippen - 1 - k];
        int source = slot_base + order[r];
        bool mutate = true;   // jede Kopie bekommt Gewichtsrauschen: identische Sippen bringen der Suche nichts
        // Sexuelle Fortpflanzung: ein zweiter Elter aus den besseren Sippen, Kind = Mischung beider Netze
        // (bei gleicher Netzform) und der Hyperparameter.
        bool crossed = false;
        int parents = sippen - replace_count;
        if(a->cfg.rule_sexual_reproduction && parents >= 2){
            int r2 = rand() % (parents - 1);
            if(r2 >= r) r2++;
            int source2 = slot_base + order[r2];
            crossed = crossover_brain(&a->brains[target], &a->brains[source], &a->brains[source2], a->cfg.crossover_mix);
            hp_crossover(&a->tribe_hp[target], &a->tribe_hp[source], &a->tribe_hp[source2]);
        } else {
            copy_brain(&a->brains[target], &a->brains[source]);
            a->tribe_hp[target] = a->tribe_hp[source];
        }
        adam_copy(&a->actor_adam[target], &a->actor_adam[source]);
        copy_brain(&a->critics[target], &a->critics[source]);   // der Critic gehoert zur Sippe des ersten Elters
        adam_copy(&a->critic_adam[target], &a->critic_adam[source]);
        a->critic_mu[target] = a->critic_mu[source];
        a->critic_nu[target] = a->critic_nu[source];
        a->critic_ev[target] = a->critic_ev[source];
        hp_perturb(&a->tribe_hp[target], a->cfg.pbt_perturb);
        if(mutate) mutate_brain(&a->brains[target], a->tribe_hp[target].mutation_strength);
        add_evolution_event(a, group, crossed ? 'X' : (mutate ? 'M' : 'C'), target, source, fit[sippen - 1 - k] / samples, fit[r] / samples);
        if(a->cfg.pbt_architecture && (arch_round || rand01() < a->cfg.arch_mutation_prob) && mutate_architecture(a, target)){
            add_evolution_event(a, group, 'A', target, source, fit[sippen - 1 - k] / samples, fit[r] / samples);
        }
    }
    if(arch_round && sippen == 1 && mutate_architecture(a, slot_base)){
        add_evolution_event(a, group, 'A', slot_base, slot_base, fit[0] / samples, fit[0] / samples);
    }

    for(int i = agent_first; i < agent_first + count; i++) a->fitness_sum[i] = 0.0;
    *generation_epochs = 0;
    (*generation)++;
    return replace_count > 0;
}

// Alle Netze der Arena auf eine gemeinsame Form (ohne PBT-Architektur, und beim Laden eines Checkpoints).
void arena_set_net_shape(arena* a, int hidden, int layers, int memory, bool net2net){
    nn_layout to = nn_make_layout(a->layout.input, hidden, layers, memory);
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        if(net2net){
            nn_reshape(&a->brains[s], &a->actor_adam[s], hidden, layers, memory);
        } else {
            nn_alloc(&a->brains[s], &to);
            randomize_brain(&a->brains[s], a->cfg.output_init_scale);
            adam_free(&a->actor_adam[s]);
            adam_alloc(&a->actor_adam[s], to.param_count);
        }
    }
    for(int s = 0; s < HOF_SIZE; s++){
        if(net2net && s < a->hunter_hof.count) nn_reshape(&a->hunter_hof.brains[s], NULL, hidden, layers, memory);
        else nn_alloc(&a->hunter_hof.brains[s], &to);
        if(net2net && s < a->prey_hof.count) nn_reshape(&a->prey_hof.brains[s], NULL, hidden, layers, memory);
        else nn_alloc(&a->prey_hof.brains[s], &to);
    }
    for(int g = 0; g < 2; g++){
        if(net2net && a->anchor_valid[g]) nn_reshape(&a->anchor[g], NULL, hidden, layers, memory);
        else nn_alloc(&a->anchor[g], &to);
        if(!net2net) a->anchor_valid[g] = false;
    }
    if(!net2net){
        a->hunter_hof.count = 0;
        a->prey_hof.count = 0;
    }
    // Gradienten-Puffer werden bei Bedarf neu angelegt.
    for(int i = 0; i < MAX_COUNT_AGENTS; i++){
        grad_free(&a->actor_grad[i]);
        grad_free(&a->critic_grad[i]);
    }
    arena_free_history(a);
    a->layout = to;
    if(memory > a->h_stride) arena_alloc_memory_state(a);   // z. B. Checkpoint mit groesserem GRU
    update_hp_metrics(a);
}

// Formmutation einer Sippe (PBT-Architektur): meist wachsen (breiter, tiefer oder groesseres GRU), in einem
// Viertel der Faelle schrumpfen. Optionen an ihren Grenzen fallen weg. true, wenn sich etwas geaendert hat.
static bool mutate_architecture(arena* a, int slot){
    const nn_layout* L = &a->brains[slot].L;
    int H = L->hidden, LY = L->layers, M = L->memory;
    int hstep = a->cfg.grow_hidden_step > 0 ? a->cfg.grow_hidden_step : 1;
    int mstep = a->cfg.grow_memory_step > 0 ? a->cfg.grow_memory_step : 1;
    bool width_ok = !a->cfg.everything_mode;   // im Everything-Mode ist der Encoder so breit wie der Input
    int options[6][3];
    int count = 0;
    bool shrink = rand01() < 0.25;
    for(int pass = 0; pass < 2 && count == 0; pass++, shrink = !shrink){
        if(!shrink){
            if(width_ok && H < a->cfg.grow_max_hidden){ options[count][0] = H + hstep < a->cfg.grow_max_hidden ? H + hstep : a->cfg.grow_max_hidden; options[count][1] = LY; options[count][2] = M; count++; }
            if(LY < a->cfg.grow_max_layers){ options[count][0] = H; options[count][1] = LY + 1; options[count][2] = M; count++; }
            if(M < a->cfg.grow_max_memory){ options[count][0] = H; options[count][1] = LY; options[count][2] = M + mstep < a->cfg.grow_max_memory ? M + mstep : a->cfg.grow_max_memory; count++; }
        } else {
            if(width_ok && H > 2){ options[count][0] = H - hstep > 2 ? H - hstep : 2; options[count][1] = LY; options[count][2] = M; count++; }
            if(LY > 1){ options[count][0] = H; options[count][1] = LY - 1; options[count][2] = M; count++; }
            if(M > 1){ options[count][0] = H; options[count][1] = LY; options[count][2] = M - mstep > 1 ? M - mstep : 1; count++; }
        }
    }
    if(count == 0) return false;
    int pick = rand() % count;
    nn_reshape(&a->brains[slot], &a->actor_adam[slot], options[pick][0], options[pick][1], options[pick][2]);
    return true;
}

// Ohne PBT-Architektur: alle Netze wachsen gemeinsam (Checkpoints bleiben moeglich), reihum breiter, GRU, tiefer.
static bool grow_all(arena* a){
    int H = a->layout.hidden, LY = a->layout.layers, M = a->layout.memory;
    for(int attempt = 0; attempt < 3; attempt++){
        int kind = a->global_grow_kind++ % 3;
        int h = H, l = LY, m = M;
        if(kind == 0 && !a->cfg.everything_mode && H < a->cfg.grow_max_hidden){
            h = H + a->cfg.grow_hidden_step;
            if(h > a->cfg.grow_max_hidden) h = a->cfg.grow_max_hidden;
        } else if(kind == 1 && M < a->cfg.grow_max_memory){
            m = M + a->cfg.grow_memory_step;
            if(m > a->cfg.grow_max_memory) m = a->cfg.grow_max_memory;
        } else if(kind == 2 && LY < a->cfg.grow_max_layers){
            l = LY + 1;
        }
        if(h != H || l != LY || m != M){
            arena_set_net_shape(a, h, l, m, true);
            return true;
        }
    }
    return false;
}

// Fester Takt (grow_every_epochs), nur ohne PBT-Architektur.
static bool grow_if_due(arena* a, int epoch){
    if(a->cfg.pbt_architecture || a->cfg.grow_every_epochs <= 0 || epoch % a->cfg.grow_every_epochs != 0) return false;
    return grow_all(a);
}

// Bester aktueller Stand einer Gruppe = juengster HOF-Champion.
static void refresh_anchor(arena* a, int group){
    hall_of_fame* hof = group == 0 ? &a->hunter_hof : &a->prey_hof;
    if(hof->count == 0) return;
    copy_brain(&a->anchor[group], &hof->brains[a->hof_last[group]]);
    a->anchor_std[group] = hof->action_std[a->hof_last[group]];
}

// Ergebnis eines Anker-Tests (0..1, hoeher = besser) fuer Gruppe group eintragen und auf ein Plateau pruefen:
// Mittel der neueren Haelfte des Fensters gegen die aeltere. Fortschritt nur, wenn der Zuwachs groesser ist als
// plateau_min_gain UND als sein Standardfehler (sonst koennte es Zufall sein). Plateau -> Formmutationen bzw.
// gemeinsames Wachstum, danach beginnt das Fenster neu. Ist der Anker zu schwach geworden (Ergebnis ueber
// ANCHOR_SATURATION), wird er durch den aktuellen Champion der Gegner ersetzt und das Fenster neu begonnen.
static void record_anchor_result(arena* a, int group, double value){
    a->last_anchor_score[group] = value;
    double* history = a->plateau_history[group];
    if(a->plateau_count[group] == PLATEAU_HISTORY_MAX){
        memmove(history, history + 1, sizeof(double) * (PLATEAU_HISTORY_MAX - 1));
        a->plateau_count[group]--;
    }
    history[a->plateau_count[group]++] = value;
    if(value > ANCHOR_SATURATION){
        refresh_anchor(a, 1 - group);
        a->plateau_count[group] = 0;
        return;
    }
    int window = a->cfg.plateau_window;
    int count = a->plateau_count[group];
    if(count < window) return;
    int half = window / 2;
    const double* older = history + count - window;
    const double* newer = history + count - (window - half);
    int n_old = half, n_new = window - half;
    double mean_old = 0.0, mean_new = 0.0, var_old = 0.0, var_new = 0.0;
    for(int k = 0; k < n_old; k++) mean_old += older[k] / n_old;
    for(int k = 0; k < n_new; k++) mean_new += newer[k] / n_new;
    for(int k = 0; k < n_old; k++) var_old += (older[k] - mean_old) * (older[k] - mean_old) / (n_old > 1 ? n_old - 1 : 1);
    for(int k = 0; k < n_new; k++) var_new += (newer[k] - mean_new) * (newer[k] - mean_new) / (n_new > 1 ? n_new - 1 : 1);
    double gain = mean_new - mean_old;
    double standard_error = sqrt(var_old / n_old + var_new / n_new);
    double needed = a->cfg.plateau_min_gain > standard_error ? a->cfg.plateau_min_gain : standard_error;
    if(gain > needed) return;
    a->last_epoch_plateau[group] = true;
    a->plateau_count[group] = 0;
    if(a->cfg.pbt_architecture) a->arch_pending[group] = true;
    else if(a->cfg.grow_on_plateau && grow_all(a)) a->last_epoch_grew = true;
}

// Explained Variance des Critics je Sippe (Anzeige): 1 - Var(Ziel - V) / Var(Ziel). 1 = perfekt, 0 = nicht
// besser als ein konstanter Wert, negativ = schlechter.
static void update_critic_stats(arena* a){
    double err2[2 * SIPPEN_MAX] = {0.0}, sum[2 * SIPPEN_MAX] = {0.0}, sq[2 * SIPPEN_MAX] = {0.0};
    long long n[2 * SIPPEN_MAX] = {0};
    for(int i = 0; i < a->count_agents; i++){
        if(a->agent_frozen[i] || a->train_stats[i].updates == 0) continue;
        int s = sim_brain_slot(a, i);
        err2[s] += a->train_stats[i].value_err2;
        sum[s] += a->train_stats[i].target_sum;
        sq[s] += a->train_stats[i].target_sq;
        n[s] += a->train_stats[i].updates;
    }
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        if(n[s] < 100) continue;
        double mean = sum[s] / (double)n[s];
        double var = sq[s] / (double)n[s] - mean * mean;
        if(var < 1e-12) continue;
        a->critic_ev[s] = 1.0 - (err2[s] / (double)n[s]) / var;
    }
}

static void end_training_epoch(arena* a, int epoch){
    if(a->cfg.ppo){
        ppo_role_update(a, 0, true);
        ppo_role_update(a, 1, true);
    } else {
        #pragma omp parallel for schedule(dynamic, OMP_CHUNK) if(a->count_agents >= OMP_MIN_AGENTS)
        for(int i = 0; i < a->count_agents; i++){
            if(!a->agent_frozen[i]) train_remaining(a, i);
        }
    }
    arena_free_history(a);
    apply_gradients(a, true);
    for(int i = 0; i < a->count_agents; i++){
        a->last_epoch_actor_loss += a->train_stats[i].actor_loss;
        a->last_epoch_rl_updates += (int)a->train_stats[i].updates;
        a->agents[i].brain = &a->brains[sim_brain_slot(a, i)];
    }
    if(a->last_epoch_rl_updates > 0) a->last_epoch_actor_loss /= (double)a->last_epoch_rl_updates;
    update_critic_stats(a);

    int prey_count = a->count_agents_base - a->hunter_slots;
    bool hunters_learned = a->last_epoch_steps > 0 && a->last_epoch_kind != EPOCH_HOF_HUNTERS && a->last_epoch_kind != EPOCH_ANCHOR_HUNTERS;
    bool preys_learned = a->last_epoch_steps > 0 && a->last_epoch_kind != EPOCH_HOF_PREYS && a->last_epoch_kind != EPOCH_ANCHOR_PREYS;
    a->last_epoch_catch_fraction = (double)a->caught_prey / (double)(a->initial_prey_count + a->born_prey);
    a->last_epoch_hunter_avg = score_group(a, 0, a->hunter_slots, hunters_learned, false);
    a->last_epoch_prey_avg = score_group(a, a->hunter_slots, prey_count, preys_learned, true);

    if(hunters_learned){
        a->best_hunter_score = a->agents[0].score;
        for(int h = 1; h < a->hunter_slots; h++){
            if(a->agents[h].score > a->best_hunter_score) a->best_hunter_score = a->agents[h].score;
        }
        if(a->best_hunter_score > a->record_hunter_score) a->record_hunter_score = a->best_hunter_score;
        a->last_epoch_culled = evolve_group(a, 'H', 0, a->hunter_slots, 0, &a->hunter_hof, &a->hunter_generation_epochs, &a->hunter_generation, epoch);
    }
    if(preys_learned){
        a->last_epoch_prey_culled = evolve_group(a, 'P', a->hunter_slots, prey_count, SIPPEN_MAX, &a->prey_hof, &a->prey_generation_epochs, &a->prey_generation, epoch);
    }
    a->last_epoch_born_prey = a->born_prey;
    a->last_epoch_born_hunters = a->born_hunters;
    a->last_epoch_starved_hunters = a->starved_hunters;
    a->count_agents = a->count_agents_base;

    // Anker-Test auswerten: mittlerer Anteil lebender Preys ueber die festen anchor_eval_steps
    // (nach dem letzten Fang zaehlen die restlichen Steps mit 0). Hunter wollen ihn klein, Preys gross.
    if(a->last_epoch_steps > 0 && (a->last_epoch_kind == EPOCH_ANCHOR_PREYS || a->last_epoch_kind == EPOCH_ANCHOR_HUNTERS)){
        double alive = a->alive_integral / (double)a->current_step_limit;
        if(a->last_epoch_kind == EPOCH_ANCHOR_PREYS) record_anchor_result(a, 0, 1.0 - alive);
        else record_anchor_result(a, 1, alive);
    }
    if(grow_if_due(a, epoch)) a->last_epoch_grew = true;
    update_hp_metrics(a);
}

void arena_init_training(arena* a){
    for(int i = 0; i < MAX_COUNT_AGENTS; i++){
        a->advantage_scale[i].baseline = 0.0;
        a->advantage_scale[i].mean_square = 1.0;
        a->advantage_scale[i].count = 0;
        a->fitness_sum[i] = 0.0;
        a->agent_fitness[i] = 0.0;
        a->agent_frozen[i] = false;
    }
    for(int s = 0; s < 2 * SIPPEN_MAX; s++){
        adam_alloc(&a->actor_adam[s], a->brains[s].L.param_count);
        adam_alloc(&a->critic_adam[s], a->critics[s].L.param_count);
        a->critic_mu[s] = 0.0;
        a->critic_nu[s] = 1.0;
        hp_init_tribe(&a->tribe_hp[s], &a->cfg);
        a->critic_ev[s] = 0.0;
    }
    a->hp_center = a->cfg;
    for(int i = 0; i < MAX_COUNT_AGENTS; i++) a->agent_action_std[i] = a->tribe_hp[sim_brain_slot(a, i)].action_std;
    a->hunter_hof.count = 0;
    a->prey_hof.count = 0;
    for(int g = 0; g < 2; g++){
        a->anchor_valid[g] = false;
        a->hof_last[g] = 0;
        a->plateau_count[g] = 0;
        a->arch_pending[g] = false;
        a->last_epoch_plateau[g] = false;
        a->last_anchor_score[g] = NAN;
    }
    a->global_grow_kind = 0;
    update_hp_metrics(a);
}

bool arena_epoch_begin(arena* a, int epoch){
    a->epoch_step = 0;
    reset_simulation(a);
    return begin_training_epoch(a, epoch);
}

int arena_epoch_step(arena* a){
    simulation_step(a);
    record_training_step(a);
    int total = a->initial_prey_count + a->born_prey;
    a->alive_integral += total > 0 ? (double)a->alive_prey / (double)total : 0.0;
    return a->epoch_step++;
}

bool arena_epoch_running(const arena* a){
    return a->alive_prey > 0 && a->alive_hunters > 0 && a->epoch_step < a->current_step_limit;
}

void arena_epoch_end(arena* a, int epoch){
    a->last_epoch_steps = a->epoch_step;
    end_training_epoch(a, epoch);
}

// ===== Vergleich und Austausch zwischen Arenen (PBT ueber Arenen, Benchmarks) =====

// Benchmark gegen feste Gegner (keine Lernschritte, keine Teilung, ohne Explorationsrauschen): mittlerer Anteil
// lebender Preys ueber max_steps_per_epoch Steps, gemittelt ueber episodes Durchlaeufe mit festen Seeds.
// scripted_group: 0 = Hunter nach Regel (misst die Preys), 1 = Preys nach Regel (misst die Hunter).
double arena_benchmark(arena* a, int scripted_group, int episodes){
    int split = a->cfg.prey_split_steps, birth = a->cfg.hunter_birth_catches;
    double starve = a->cfg.hunter_starve_factor;
    a->cfg.prey_split_steps = 0;       // Benchmark: keine Teilung, kein Verhungern, kein Hunter-Nachwuchs
    a->cfg.hunter_birth_catches = 0;
    a->cfg.hunter_starve_factor = 0.0;
    int starve_limit = a->starve_limit;
    a->starve_limit = 0;
    a->scripted[scripted_group] = true;
    double total = 0.0;
    for(int ep = 0; ep < episodes; ep++){
        srand(1000 + ep);
        reset_simulation(a);
        for(int i = 0; i < a->count_agents; i++){
            a->agents[i].brain = &a->brains[sim_brain_slot(a, i)];
            a->agent_action_std[i] = 0.0;
            a->agent_frozen[i] = true;   // kein Critic, keine Aufzeichnung
        }
        double alive = 0.0;
        for(int t = 0; t < a->cfg.max_steps_per_epoch; t++){
            if(a->alive_prey > 0) simulation_step(a);
            alive += (double)a->alive_prey / (double)a->initial_prey_count;
        }
        total += alive / (double)a->cfg.max_steps_per_epoch;
    }
    for(int i = 0; i < MAX_COUNT_AGENTS; i++) a->agent_frozen[i] = false;
    a->scripted[scripted_group] = false;
    a->cfg.prey_split_steps = split;
    a->cfg.hunter_birth_catches = birth;
    a->cfg.hunter_starve_factor = starve;
    a->starve_limit = starve_limit;
    a->count_agents = a->count_agents_base;
    return total / (double)episodes;
}

// Uebernimmt fuer eine Rolle (0 = Hunter, 1 = Preys) alles Gelernte von src: Netze, Critics, Adam-Zustaende,
// PopArt-Statistik und Hyperparameter aller Sippen-Plaetze der Rolle.
void arena_copy_role(arena* dst, const arena* src, int group){
    int first = group == 0 ? 0 : SIPPEN_MAX;
    for(int s = first; s < first + SIPPEN_MAX; s++){
        copy_brain(&dst->brains[s], &src->brains[s]);
        copy_brain(&dst->critics[s], &src->critics[s]);
        adam_copy(&dst->actor_adam[s], &src->actor_adam[s]);
        adam_copy(&dst->critic_adam[s], &src->critic_adam[s]);
        dst->critic_mu[s] = src->critic_mu[s];
        dst->critic_nu[s] = src->critic_nu[s];
        dst->tribe_hp[s] = src->tribe_hp[s];
    }
}

// PBT-Explore fuer eine Rolle: jeder Hyperparameter x/: pbt_perturb (wie bei den Sippen).
void arena_perturb_role(arena* a, int group){
    int first = group == 0 ? 0 : SIPPEN_MAX;
    for(int s = first; s < first + SIPPEN_MAX; s++) hp_perturb(&a->tribe_hp[s], a->cfg.pbt_perturb);
    update_hp_metrics(a);
}
