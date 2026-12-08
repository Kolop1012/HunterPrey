#include <stdlib.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "NeuralLogic.h"

int NN_HIDDEN_RT = NN_HIDDEN;
int NN_LAYERS_RT = NN_LAYERS;
double current_action_std = ACTION_STD;
int nn_off_w_h = 0;
int nn_off_b_h = 0;
int nn_off_w_out = 0;
int nn_off_b_out = 0;
int nn_param_count = 0;

void nn_update_layout(void){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    nn_off_w_h = H * NN_INPUT;
    nn_off_b_h = nn_off_w_h + (L - 1) * H * H;
    nn_off_w_out = nn_off_b_h + L * H;
    nn_off_b_out = nn_off_w_out + NN_OUTPUT * H;
    nn_param_count = nn_off_b_out + NN_OUTPUT;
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
void randomize_brain(neural_net* brain){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    double limit_in = sqrt(6.0 / (double)(NN_INPUT + H));
    double limit_hidden = sqrt(6.0 / (double)(H + H));
    double limit_out = OUTPUT_INIT_SCALE * sqrt(6.0 / (double)(H + NN_OUTPUT));
    for(int h = 0; h < H; h++){
        NN_B_H(brain, 0, h) = 0.0;
        for(int i = 0; i < NN_INPUT; i++) NN_W_IN(brain, h, i) = rand_range(-limit_in, limit_in);
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            NN_B_H(brain, l+1, h) = 0.0;
            for(int prev = 0; prev < H; prev++) NN_W_H(brain, l, h, prev) = rand_range(-limit_hidden, limit_hidden);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        NN_B_OUT(brain, o) = 0.0;
        for(int h = 0; h < H; h++) NN_W_OUT(brain, o, h) = rand_range(-limit_out, limit_out);
    }
}

void mutate_brain(neural_net* brain, double strength){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        NN_B_H(brain, 0, h) += rand_range(-strength, strength);
        for(int i = 0; i < NN_INPUT; i++) NN_W_IN(brain, h, i) += rand_range(-strength, strength);
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            NN_B_H(brain, l+1, h) += rand_range(-strength, strength);
            for(int prev = 0; prev < H; prev++) NN_W_H(brain, l, h, prev) += rand_range(-strength, strength);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        NN_B_OUT(brain, o) += rand_range(-strength, strength);
        for(int h = 0; h < H; h++) NN_W_OUT(brain, o, h) += rand_range(-strength, strength);
    }
}

void copy_brain(neural_net* dest, const neural_net* src){
    memcpy(dest->p, src->p, sizeof(double) * (size_t)nn_param_count);
}

static inline double dot_product(const double* restrict w, const double* restrict x, int n, double sum){
    #pragma omp simd reduction(+:sum)
    for(int i = 0; i < n; i++) sum += w[i] * x[i];
    return sum;
}

static inline void add_scaled(double* restrict dest, const double* restrict x, double factor, int n){
    for(int i = 0; i < n; i++) dest[i] += factor * x[i];
}

static void zero_gradient(adam_state* state){
    memset(state->g, 0, sizeof(double) * (size_t)nn_param_count);
    state->batch_count = 0;
}

void adam_alloc(adam_state* state){
    state->m = calloc((size_t)nn_param_count, sizeof(double));
    state->v = calloc((size_t)nn_param_count, sizeof(double));
    state->g = calloc((size_t)nn_param_count, sizeof(double));
    state->t = 0;
    state->batch_count = 0;
}

void adam_reset(adam_state* state){
    memset(state->m, 0, sizeof(double) * (size_t)nn_param_count);
    memset(state->v, 0, sizeof(double) * (size_t)nn_param_count);
    state->t = 0;
    zero_gradient(state);
}

void adam_copy(adam_state* dest, const adam_state* src){
    memcpy(dest->m, src->m, sizeof(double) * (size_t)nn_param_count);
    memcpy(dest->v, src->v, sizeof(double) * (size_t)nn_param_count);
    dest->t = src->t;
    zero_gradient(dest);
}

void grad_alloc(grad_buffer* grad){
    grad->g = calloc((size_t)nn_param_count, sizeof(double));
    grad->count = 0;
}

// Uebertraegt die gesammelten Gradienten eines Agenten in den Mini-Batch des Netzes und leert den Sammler.
void adam_collect(adam_state* state, grad_buffer* grad){
    if(grad->count <= 0) return;
    add_scaled(state->g, grad->g, 1.0, nn_param_count);
    state->batch_count += grad->count;
    memset(grad->g, 0, sizeof(double) * (size_t)nn_param_count);
    grad->count = 0;
}

// Ein Adam-Schritt mit dem Mittel der gesammelten Mini-Batch-Gradienten.
void adam_flush(neural_net* brain, adam_state* state, double lr){
    if(state->batch_count <= 0) return;
    state->t++;
    double correction1 = 1.0 - pow(ADAM_BETA1, (double)state->t);
    double correction2 = 1.0 - pow(ADAM_BETA2, (double)state->t);
    double step = lr * sqrt(correction2) / correction1;
    double inverse_count = 1.0 / (double)state->batch_count;
    double* restrict w = brain->p;
    double* restrict m = state->m;
    double* restrict v = state->v;
    double* restrict g = state->g;
    for(int i = 0; i < nn_param_count; i++){
        double grad = g[i] * inverse_count;
        m[i] += (1.0 - ADAM_BETA1) * (grad - m[i]);
        v[i] += (1.0 - ADAM_BETA2) * (grad * grad - v[i]);
        w[i] -= step * m[i] / (sqrt(v[i]) + ADAM_EPS);
    }
    zero_gradient(state);
}

static void forward_outputs(const neural_net* brain, const double input[NN_INPUT], double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN], double output[NN_OUTPUT], int n_out, bool linear){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        hidden[0][h] = activation(dot_product(&NN_W_IN(brain, h, 0), input, NN_INPUT, NN_B_H(brain, 0, h)));
    }
    for(int l = 1; l < L; l++){
        for(int h = 0; h < H; h++){
            hidden[l][h] = activation(dot_product(&NN_W_H(brain, l-1, h, 0), hidden[l-1], H, NN_B_H(brain, l, h)));
        }
    }
    for(int o = 0; o < n_out; o++){
        double sum = dot_product(&NN_W_OUT(brain, o, 0), hidden[L-1], H, NN_B_OUT(brain, o));
        output[o] = linear ? sum : activation(sum);
    }
}

void forward_brain_cached(neural_net* brain, double input[NN_INPUT], double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN], double output[NN_OUTPUT]){
    forward_outputs(brain, input, hidden, output, NN_OUTPUT, false);
}

void forward_brain(neural_net* brain, double input[NN_INPUT], double output[NN_OUTPUT]){
    double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    forward_brain_cached(brain, input, hidden, output);
}

static void backprop_outputs(neural_net* brain, grad_buffer* grad, const double input[NN_INPUT], double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN], const double output[NN_OUTPUT], const double d_output[NN_OUTPUT], int n_out, bool linear){
    neural_net* g = (neural_net*)grad->g;
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    double out_delta[NN_OUTPUT];
    double hidden_delta[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    for(int o = 0; o < n_out; o++){
        double g = clamp(d_output[o], -GRAD_CLIP, GRAD_CLIP);
        out_delta[o] = linear ? g : g * (1.0 - output[o] * output[o]);
    }
    for(int h = 0; h < H; h++) hidden_delta[L-1][h] = 0.0;
    for(int o = 0; o < n_out; o++) add_scaled(hidden_delta[L-1], &NN_W_OUT(brain, o, 0), out_delta[o], H);
    for(int h = 0; h < H; h++) hidden_delta[L-1][h] *= 1.0 - hidden[L-1][h] * hidden[L-1][h];
    for(int l = L - 2; l >= 0; l--){
        for(int h = 0; h < H; h++) hidden_delta[l][h] = 0.0;
        for(int next = 0; next < H; next++) add_scaled(hidden_delta[l], &NN_W_H(brain, l, next, 0), hidden_delta[l+1][next], H);
        for(int h = 0; h < H; h++) hidden_delta[l][h] *= 1.0 - hidden[l][h] * hidden[l][h];
    }
    for(int o = 0; o < n_out; o++){
        NN_B_OUT(g, o) += out_delta[o];
        add_scaled(&NN_W_OUT(g, o, 0), hidden[L-1], out_delta[o], H);
    }
    for(int l = L - 1; l >= 1; l--){
        for(int h = 0; h < H; h++){
            NN_B_H(g, l, h) += hidden_delta[l][h];
            add_scaled(&NN_W_H(g, l-1, h, 0), hidden[l-1], hidden_delta[l][h], H);
        }
    }
    for(int h = 0; h < H; h++){
        NN_B_H(g, 0, h) += hidden_delta[0][h];
        add_scaled(&NN_W_IN(g, h, 0), input, hidden_delta[0][h], NN_INPUT);
    }
    grad->count++;
}

void backprop_brain(neural_net* brain, grad_buffer* grad, double input[NN_INPUT], double d_output[NN_OUTPUT]){
    double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    double output[NN_OUTPUT];
    forward_outputs(brain, input, hidden, output, NN_OUTPUT, false);
    backprop_outputs(brain, grad, input, hidden, output, d_output, NN_OUTPUT, false);
}

// Der Critic hat einen linearen Ausgang (kein tanh): Returns sind nach oben nicht begrenzt, ein gesaettigter
// Ausgang lernt nicht mehr. VALUE_CLIP ist nur noch der Massstab des Ausgangs.
double critic_value(neural_net* critic, double input[NN_INPUT]){
    double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    double output[NN_OUTPUT];
    forward_outputs(critic, input, hidden, output, 1, true);
    return output[0] * VALUE_CLIP;
}

double train_critic(neural_net* critic, grad_buffer* grad, double input[NN_INPUT], double target_value, double* value_before){
    double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    double output[NN_OUTPUT];
    double d_output[NN_OUTPUT] = {0.0};
    forward_outputs(critic, input, hidden, output, 1, true);
    double prediction = output[0] * VALUE_CLIP;
    double error = prediction - target_value;
    d_output[0] = error / VALUE_CLIP;
    backprop_outputs(critic, grad, input, hidden, output, d_output, 1, true);
    *value_before = prediction;
    return error * error;
}

double train_actor(neural_net* actor, grad_buffer* grad, double input[NN_INPUT], double mean[NN_OUTPUT], double action[NN_OUTPUT], double advantage){
    double d_output[NN_OUTPUT] = {0.0};
    double adv = clamp(advantage, -VALUE_CLIP, VALUE_CLIP);
    // Policy-Gradient eines Gauss-Aktors, mit std^2 skaliert (natuerlicher Gradient): -A * z * std,
    // z = normierte Exploration. Mit kleiner Exploration werden auch die Schritte kleiner, sonst
    // wuerde das Netz bei kaum noch messbarem Signal nur noch zufaellig driften.
    double step_scale = current_action_std / ACTION_STD;
    for(int o = 0; o < NN_OUTPUT; o++){
        double z = clamp((action[o] - mean[o]) / current_action_std, -ACTION_Z_CLIP, ACTION_Z_CLIP);
        d_output[o] = -adv * z * step_scale;
    }
    // (mean[0], mean[1]) ist die Wunschgeschwindigkeit, alles ueber Laenge 1 wird abgeschnitten. Jenseits davon
    // driftet die Laenge frei in die tanh-Saettigung (dann sind nur noch die vier Diagonalen moeglich), deshalb
    // wird sie dort zurueck zu 1 gezogen. Die Memory-Ausgaenge werden leicht zu 0 gezogen.
    double radius = sqrt(mean[0] * mean[0] + mean[1] * mean[1]);
    if(radius > 1.0){
        d_output[0] += DIRECTION_REG * (radius - 1.0) * mean[0] / radius;
        d_output[1] += DIRECTION_REG * (radius - 1.0) * mean[1] / radius;
    }
    for(int o = 2; o < NN_OUTPUT; o++) d_output[o] += MEMORY_REG * mean[o];
    backprop_brain(actor, grad, input, d_output);
    return fabs(adv);
}
