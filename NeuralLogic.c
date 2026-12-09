#include <stdlib.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "NeuralLogic.h"

void nn_alloc(const nn_layout* layout, neural_net* net){
    free(net->p);
    net->p = calloc((size_t)layout->param_count, sizeof(double));
}

void nn_free(neural_net* net){
    free(net->p);
    net->p = NULL;
}

void nn_update_layout(nn_layout* layout){
    int H = layout->hidden, L = layout->layers;
    layout->off_w_h = H * layout->input;
    layout->off_b_h = layout->off_w_h + (L - 1) * H * H;
    layout->off_w_out = layout->off_b_h + L * H;
    layout->off_b_out = layout->off_w_out + layout->output * H;
    layout->param_count = layout->off_b_out + layout->output;
}

double rand01(void){
    return (double)rand() / (double)RAND_MAX;
}

double rand_range(double min, double max){
    return min + (max - min) * rand01();
}

double rand_normal(void){
    double u1 = rand01();
    double u2 = rand01();
    if(u1 < 0.000001) u1 = 0.000001;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * 3.14159265358979323846 * u2);
}

uint64_t rng_seed_from_rand(void){
    uint64_t z = ((uint64_t)rand() << 45) ^ ((uint64_t)rand() << 30) ^ ((uint64_t)rand() << 15) ^ (uint64_t)rand();
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return z != 0 ? z : 0x9E3779B97F4A7C15ULL;
}

static inline double rng_uniform(uint64_t* state){
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return (double)((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
}

void rng_normal_fill(uint64_t* state, double* dest, int count, double scale){
    for(int i = 0; i < count; i += 2){
        double u1 = rng_uniform(state);
        double u2 = rng_uniform(state);
        if(u1 < 1e-300) u1 = 1e-300;
        double radius = sqrt(-2.0 * log(u1)) * scale;
        double angle = 2.0 * 3.14159265358979323846 * u2;
        dest[i] = radius * cos(angle);
        if(i + 1 < count) dest[i + 1] = radius * sin(angle);
    }
}

double clamp(double value, double min, double max){
    if(value < min) return min;
    if(value > max) return max;
    return value;
}

double activation(double x){
    return tanh(x);
}

void normalize2(double v[2]){
    double length = sqrt(v[0] * v[0] + v[1] * v[1]);
    if(length > 0.000001){
        v[0] /= length;
        v[1] /= length;
    }else{
        v[0] = 1.0;
        v[1] = 0.0;
    }
}

// Xavier-Initialisierung: die Gewichte sind so skaliert, dass tanh am Anfang nicht saettigt.
// Die Ausgabeschicht startet klein, damit Aktionen und Critic-Werte anfangs nahe 0 liegen.
void randomize_brain(const nn_layout* layout, neural_net* brain, double output_init_scale){
    int H = layout->hidden, L = layout->layers;
    double limit_in = sqrt(6.0 / (double)(layout->input + H));
    double limit_hidden = sqrt(6.0 / (double)(H + H));
    double limit_out = output_init_scale * sqrt(6.0 / (double)(H + layout->output));
    for(int h = 0; h < H; h++){
        NN_B_H(layout, brain, 0, h) = 0.0;
        for(int i = 0; i < layout->input; i++) NN_W_IN(layout, brain, h, i) = rand_range(-limit_in, limit_in);
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            NN_B_H(layout, brain, l+1, h) = 0.0;
            for(int prev = 0; prev < H; prev++) NN_W_H(layout, brain, l, h, prev) = rand_range(-limit_hidden, limit_hidden);
        }
    }
    for(int o = 0; o < layout->output; o++){
        NN_B_OUT(layout, brain, o) = 0.0;
        for(int h = 0; h < H; h++) NN_W_OUT(layout, brain, o, h) = rand_range(-limit_out, limit_out);
    }
}

void mutate_brain(const nn_layout* layout, neural_net* brain, double strength){
    int H = layout->hidden, L = layout->layers;
    for(int h = 0; h < H; h++){
        NN_B_H(layout, brain, 0, h) += rand_range(-strength, strength);
        for(int i = 0; i < layout->input; i++) NN_W_IN(layout, brain, h, i) += rand_range(-strength, strength);
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            NN_B_H(layout, brain, l+1, h) += rand_range(-strength, strength);
            for(int prev = 0; prev < H; prev++) NN_W_H(layout, brain, l, h, prev) += rand_range(-strength, strength);
        }
    }
    for(int o = 0; o < layout->output; o++){
        NN_B_OUT(layout, brain, o) += rand_range(-strength, strength);
        for(int h = 0; h < H; h++) NN_W_OUT(layout, brain, o, h) += rand_range(-strength, strength);
    }
}

void copy_brain(const nn_layout* layout, neural_net* dest, const neural_net* src){
    memcpy(dest->p, src->p, sizeof(double) * (size_t)layout->param_count);
}

static inline double dot_product(const double* restrict w, const double* restrict x, int n, double sum){
    #pragma omp simd reduction(+:sum)
    for(int i = 0; i < n; i++) sum += w[i] * x[i];
    return sum;
}

static inline void add_scaled(double* restrict dest, const double* restrict x, double factor, int n){
    for(int i = 0; i < n; i++) dest[i] += factor * x[i];
}

static void zero_gradient(const nn_layout* layout, adam_state* state){
    memset(state->g, 0, sizeof(double) * (size_t)layout->param_count);
    state->batch_count = 0;
}

void adam_alloc(const nn_layout* layout, adam_state* state){
    state->m = calloc((size_t)layout->param_count, sizeof(double));
    state->v = calloc((size_t)layout->param_count, sizeof(double));
    state->g = calloc((size_t)layout->param_count, sizeof(double));
    state->t = 0;
    state->batch_count = 0;
}

void adam_free(adam_state* state){
    free(state->m);
    free(state->v);
    free(state->g);
    state->m = state->v = state->g = NULL;
    state->t = 0;
    state->batch_count = 0;
}

void adam_reset(const nn_layout* layout, adam_state* state){
    memset(state->m, 0, sizeof(double) * (size_t)layout->param_count);
    memset(state->v, 0, sizeof(double) * (size_t)layout->param_count);
    state->t = 0;
    zero_gradient(layout, state);
}

void adam_copy(const nn_layout* layout, adam_state* dest, const adam_state* src){
    memcpy(dest->m, src->m, sizeof(double) * (size_t)layout->param_count);
    memcpy(dest->v, src->v, sizeof(double) * (size_t)layout->param_count);
    dest->t = src->t;
    zero_gradient(layout, dest);
}

void grad_alloc(const nn_layout* layout, grad_buffer* grad){
    grad->g = calloc((size_t)layout->param_count, sizeof(double));
    grad->count = 0;
}

void grad_free(grad_buffer* grad){
    free(grad->g);
    grad->g = NULL;
    grad->count = 0;
}

// Uebertraegt die gesammelten Gradienten eines Agenten in den Mini-Batch des Netzes und leert den Sammler.
void adam_collect(const nn_layout* layout, adam_state* state, grad_buffer* grad){
    if(grad->count <= 0) return;
    add_scaled(state->g, grad->g, 1.0, layout->param_count);
    state->batch_count += grad->count;
    memset(grad->g, 0, sizeof(double) * (size_t)layout->param_count);
    grad->count = 0;
}

// Ein Adam-Schritt mit dem Mittel der gesammelten Mini-Batch-Gradienten.
void adam_flush(const nn_layout* layout, neural_net* brain, adam_state* state, double lr, double beta1, double beta2, double eps){
    if(state->batch_count <= 0) return;
    state->t++;
    double correction1 = 1.0 - pow(beta1, (double)state->t);
    double correction2 = 1.0 - pow(beta2, (double)state->t);
    double step = lr * sqrt(correction2) / correction1;
    double inverse_count = 1.0 / (double)state->batch_count;
    double* restrict w = brain->p;
    double* restrict m = state->m;
    double* restrict v = state->v;
    double* restrict g = state->g;
    for(int i = 0; i < layout->param_count; i++){
        double grad = g[i] * inverse_count;
        m[i] += (1.0 - beta1) * (grad - m[i]);
        v[i] += (1.0 - beta2) * (grad * grad - v[i]);
        w[i] -= step * m[i] / (sqrt(v[i]) + eps);
    }
    zero_gradient(layout, state);
}

// Thread-lokaler Scratch fuer die Hidden-Aktivierungen (flach, [l * H + h]). Heap statt Stack:
// im Everything-Mode kann hidden == input mehrere tausend Neuronen gross sein. Laeuft je
// OMP-Thread einmal mit, waechst bei Bedarf.
static _Thread_local double* nn_scratch_buf[2] = {NULL, NULL};
static _Thread_local size_t nn_scratch_size[2] = {0, 0};

// Wichtig: jeder Puffer waechst unabhaengig — backprop_outputs haelt hidden (Slot 0) vom
// Aufrufer, waehrend Slot 1 fuer hidden_delta waechst; ein gemeinsames Realloc waere UAF.
static double* nn_scratch(int which, size_t count){
    if(nn_scratch_size[which] < count){
        free(nn_scratch_buf[which]);
        nn_scratch_buf[which] = (double*)malloc(count * sizeof(double));
        nn_scratch_size[which] = count;
    }
    return nn_scratch_buf[which];
}

static void forward_outputs(const nn_layout* layout, const neural_net* brain, const double* input, double* hidden, double* output, int n_out, bool linear){
    int H = layout->hidden, L = layout->layers;
    for(int h = 0; h < H; h++){
        hidden[h] = activation(dot_product(&NN_W_IN(layout, brain, h, 0), input, layout->input, NN_B_H(layout, brain, 0, h)));
    }
    for(int l = 1; l < L; l++){
        for(int h = 0; h < H; h++){
            hidden[l * H + h] = activation(dot_product(&NN_W_H(layout, brain, l-1, h, 0), hidden + (l-1) * H, H, NN_B_H(layout, brain, l, h)));
        }
    }
    for(int o = 0; o < n_out; o++){
        double sum = dot_product(&NN_W_OUT(layout, brain, o, 0), hidden + (L-1) * H, H, NN_B_OUT(layout, brain, o));
        output[o] = linear ? sum : activation(sum);
    }
}

void forward_brain_cached(const nn_layout* layout, const neural_net* brain, const double* input, double* hidden, double* output){
    forward_outputs(layout, brain, input, hidden, output, layout->output, false);
}

void forward_brain(const nn_layout* layout, const neural_net* brain, const double* input, double* output){
    forward_brain_cached(layout, brain, input, nn_scratch(0, (size_t)layout->layers * (size_t)layout->hidden), output);
}

static void backprop_outputs(const nn_layout* layout, const neural_net* brain, grad_buffer* grad, const double* input, const double* hidden, const double* output, const double* d_output, int n_out, bool linear, double grad_clip){
    neural_net g_wrap = { .p = grad->g };
    const neural_net* g = &g_wrap;
    int H = layout->hidden, L = layout->layers;
    double out_delta[NN_OUTPUT];
    double* hidden_delta = nn_scratch(1, (size_t)L * (size_t)H);
    for(int o = 0; o < n_out; o++){
        double clipped = clamp(d_output[o], -grad_clip, grad_clip);
        out_delta[o] = linear ? clipped : clipped * (1.0 - output[o] * output[o]);
    }
    for(int h = 0; h < H; h++) hidden_delta[(L-1) * H + h] = 0.0;
    for(int o = 0; o < n_out; o++) add_scaled(hidden_delta + (L-1) * H, &NN_W_OUT(layout, brain, o, 0), out_delta[o], H);
    for(int h = 0; h < H; h++) hidden_delta[(L-1) * H + h] *= 1.0 - hidden[(L-1) * H + h] * hidden[(L-1) * H + h];
    for(int l = L - 2; l >= 0; l--){
        for(int h = 0; h < H; h++) hidden_delta[l * H + h] = 0.0;
        for(int next = 0; next < H; next++) add_scaled(hidden_delta + l * H, &NN_W_H(layout, brain, l, next, 0), hidden_delta[(l+1) * H + next], H);
        for(int h = 0; h < H; h++) hidden_delta[l * H + h] *= 1.0 - hidden[l * H + h] * hidden[l * H + h];
    }
    for(int o = 0; o < n_out; o++){
        NN_B_OUT(layout, g, o) += out_delta[o];
        add_scaled(&NN_W_OUT(layout, g, o, 0), hidden + (L-1) * H, out_delta[o], H);
    }
    for(int l = L - 1; l >= 1; l--){
        for(int h = 0; h < H; h++){
            NN_B_H(layout, g, l, h) += hidden_delta[l * H + h];
            add_scaled(&NN_W_H(layout, g, l-1, h, 0), hidden + (l-1) * H, hidden_delta[l * H + h], H);
        }
    }
    for(int h = 0; h < H; h++){
        NN_B_H(layout, g, 0, h) += hidden_delta[h];
        add_scaled(&NN_W_IN(layout, g, h, 0), input, hidden_delta[h], layout->input);
    }
    grad->count++;
}

void backprop_brain(const nn_layout* layout, const neural_net* brain, grad_buffer* grad, const double* input, const double* d_output, double grad_clip){
    double* hidden = nn_scratch(0, (size_t)layout->layers * (size_t)layout->hidden);
    double output[NN_OUTPUT];
    forward_outputs(layout, brain, input, hidden, output, layout->output, false);
    backprop_outputs(layout, brain, grad, input, hidden, output, d_output, layout->output, false, grad_clip);
}

// Der Critic hat einen linearen Ausgang (kein tanh): Returns sind nach oben nicht begrenzt, ein gesaettigter
// Ausgang lernt nicht mehr. VALUE_CLIP ist nur noch der Massstab des Ausgangs.
double critic_value(const nn_layout* layout, const neural_net* critic, const double* input, double value_clip){
    double* hidden = nn_scratch(0, (size_t)layout->layers * (size_t)layout->hidden);
    double output[NN_OUTPUT];
    forward_outputs(layout, critic, input, hidden, output, 1, true);
    return output[0] * value_clip;
}

double train_critic(const nn_layout* layout, const neural_net* critic, grad_buffer* grad, const double* input, double target_value, double* value_before, double value_clip, double grad_clip){
    double* hidden = nn_scratch(0, (size_t)layout->layers * (size_t)layout->hidden);
    double output[NN_OUTPUT];
    double d_output[NN_OUTPUT] = {0.0};
    forward_outputs(layout, critic, input, hidden, output, 1, true);
    double prediction = output[0] * value_clip;
    double error = prediction - target_value;
    d_output[0] = error / value_clip;
    backprop_outputs(layout, critic, grad, input, hidden, output, d_output, 1, true, grad_clip);
    *value_before = prediction;
    return error * error;
}

double train_actor(const nn_layout* layout, const neural_net* actor, grad_buffer* grad, const double* input, const double* mean, const double* action, double advantage, const sim_config* cfg, double action_std_now){
    double d_output[NN_OUTPUT] = {0.0};
    double adv = clamp(advantage, -cfg->value_clip, cfg->value_clip);
    // Policy-Gradient eines Gauss-Aktors, mit std^2 skaliert (natuerlicher Gradient): -A * z * std,
    // z = normierte Exploration. Mit kleiner Exploration werden auch die Schritte kleiner, sonst
    // wuerde das Netz bei kaum noch messbarem Signal nur noch zufaellig driften.
    double step_scale = cfg->action_std > 0.0 ? action_std_now / cfg->action_std : 1.0;
    for(int o = 0; o < layout->output; o++){
        double z = action_std_now > 0.0 ? clamp((action[o] - mean[o]) / action_std_now, -cfg->action_z_clip, cfg->action_z_clip) : 0.0;
        d_output[o] = -adv * z * step_scale;
    }
    // (mean[0], mean[1]) ist die Wunschgeschwindigkeit, alles ueber Laenge 1 wird abgeschnitten. Jenseits davon
    // driftet die Laenge frei in die tanh-Saettigung (dann sind nur noch die vier Diagonalen moeglich), deshalb
    // wird sie dort zurueck zu 1 gezogen. Die Memory-Ausgaenge werden leicht zu 0 gezogen.
    double radius = sqrt(mean[0] * mean[0] + mean[1] * mean[1]);
    if(radius > 1.0){
        d_output[0] += cfg->direction_reg * (radius - 1.0) * mean[0] / radius;
        d_output[1] += cfg->direction_reg * (radius - 1.0) * mean[1] / radius;
    }
    for(int o = 2; o < layout->output; o++) d_output[o] += cfg->memory_reg * mean[o];
    backprop_brain(layout, actor, grad, input, d_output, cfg->grad_clip);
    return fabs(adv);
}
