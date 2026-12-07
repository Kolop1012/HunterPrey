#include <stdlib.h>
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

void randomize_brain(neural_net* brain){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        NN_B_H(brain, 0, h) = rand_range(-0.5, 0.5);
        for(int i = 0; i < NN_INPUT; i++) NN_W_IN(brain, h, i) = rand_range(-1.0, 1.0);
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            NN_B_H(brain, l+1, h) = rand_range(-0.5, 0.5);
            for(int prev = 0; prev < H; prev++) NN_W_H(brain, l, h, prev) = rand_range(-1.0, 1.0);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        NN_B_OUT(brain, o) = rand_range(-0.5, 0.5);
        for(int h = 0; h < H; h++) NN_W_OUT(brain, o, h) = rand_range(-1.0, 1.0);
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
    *dest = *src;
}

void calculate_centroid_brain(neural_net* result, neural_net hof_array[], int count){
    memset(result, 0, sizeof(neural_net));
    if(count <= 0) return;
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    double inv = 1.0 / (double)count;
    for(int w = 0; w < count; w++){
        const neural_net* src = &hof_array[w];
        for(int h = 0; h < H; h++){
            NN_B_H(result, 0, h) += NN_B_H(src, 0, h) * inv;
            for(int i = 0; i < NN_INPUT; i++) NN_W_IN(result, h, i) += NN_W_IN(src, h, i) * inv;
        }
        for(int l = 0; l < L-1; l++){
            for(int h = 0; h < H; h++){
                NN_B_H(result, l+1, h) += NN_B_H(src, l+1, h) * inv;
                for(int prev = 0; prev < H; prev++) NN_W_H(result, l, h, prev) += NN_W_H(src, l, h, prev) * inv;
            }
        }
        for(int o = 0; o < NN_OUTPUT; o++){
            NN_B_OUT(result, o) += NN_B_OUT(src, o) * inv;
            for(int h = 0; h < H; h++) NN_W_OUT(result, o, h) += NN_W_OUT(src, o, h) * inv;
        }
    }
}

void push_away_from_bad_brain(neural_net* target, const neural_net* bad_brain, double alpha){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        NN_B_H(target, 0, h) += alpha * (NN_B_H(target, 0, h) - NN_B_H(bad_brain, 0, h));
        for(int i = 0; i < NN_INPUT; i++)
            NN_W_IN(target, h, i) += alpha * (NN_W_IN(target, h, i) - NN_W_IN(bad_brain, h, i));
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            NN_B_H(target, l+1, h) += alpha * (NN_B_H(target, l+1, h) - NN_B_H(bad_brain, l+1, h));
            for(int prev = 0; prev < H; prev++)
                NN_W_H(target, l, h, prev) += alpha * (NN_W_H(target, l, h, prev) - NN_W_H(bad_brain, l, h, prev));
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        NN_B_OUT(target, o) += alpha * (NN_B_OUT(target, o) - NN_B_OUT(bad_brain, o));
        for(int h = 0; h < H; h++)
            NN_W_OUT(target, o, h) += alpha * (NN_W_OUT(target, o, h) - NN_W_OUT(bad_brain, o, h));
    }
}

void weighted_average_brain(neural_net* dest, const neural_net* a, const neural_net* b, const neural_net* c){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        NN_B_H(dest, 0, h) = 0.5*NN_B_H(a, 0, h) + 0.25*NN_B_H(b, 0, h) + 0.25*NN_B_H(c, 0, h);
        for(int i = 0; i < NN_INPUT; i++)
            NN_W_IN(dest, h, i) = 0.5*NN_W_IN(a, h, i) + 0.25*NN_W_IN(b, h, i) + 0.25*NN_W_IN(c, h, i);
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            NN_B_H(dest, l+1, h) = 0.5*NN_B_H(a, l+1, h) + 0.25*NN_B_H(b, l+1, h) + 0.25*NN_B_H(c, l+1, h);
            for(int prev = 0; prev < H; prev++)
                NN_W_H(dest, l, h, prev) = 0.5*NN_W_H(a, l, h, prev) + 0.25*NN_W_H(b, l, h, prev) + 0.25*NN_W_H(c, l, h, prev);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        NN_B_OUT(dest, o) = 0.5*NN_B_OUT(a, o) + 0.25*NN_B_OUT(b, o) + 0.25*NN_B_OUT(c, o);
        for(int h = 0; h < H; h++)
            NN_W_OUT(dest, o, h) = 0.5*NN_W_OUT(a, o, h) + 0.25*NN_W_OUT(b, o, h) + 0.25*NN_W_OUT(c, o, h);
    }
}

static inline double dot_product(const double* restrict w, const double* restrict x, int n, double sum){
    #pragma omp simd reduction(+:sum)
    for(int i = 0; i < n; i++) sum += w[i] * x[i];
    return sum;
}

static inline void add_scaled(double* restrict dest, const double* restrict x, double factor, int n){
    for(int i = 0; i < n; i++) dest[i] += factor * x[i];
}

static inline void sub_scaled(double* restrict dest, const double* restrict x, double factor, int n){
    for(int i = 0; i < n; i++) dest[i] -= factor * x[i];
}

static void forward_outputs(const neural_net* brain, const double input[NN_INPUT], double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN], double output[NN_OUTPUT], int n_out){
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
        output[o] = activation(dot_product(&NN_W_OUT(brain, o, 0), hidden[L-1], H, NN_B_OUT(brain, o)));
    }
}

void forward_brain_cached(neural_net* brain, double input[NN_INPUT], double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN], double output[NN_OUTPUT]){
    forward_outputs(brain, input, hidden, output, NN_OUTPUT);
}

void forward_brain(neural_net* brain, double input[NN_INPUT], double output[NN_OUTPUT]){
    double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    forward_brain_cached(brain, input, hidden, output);
}

static void backprop_outputs(neural_net* brain, const double input[NN_INPUT], double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN], const double output[NN_OUTPUT], const double d_output[NN_OUTPUT], double lr, int n_out){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    double out_delta[NN_OUTPUT];
    double hidden_delta[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    for(int o = 0; o < n_out; o++){
        double g = clamp(d_output[o], -GRAD_CLIP, GRAD_CLIP);
        out_delta[o] = g * (1.0 - output[o] * output[o]);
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
        NN_B_OUT(brain, o) -= lr * out_delta[o];
        sub_scaled(&NN_W_OUT(brain, o, 0), hidden[L-1], lr * out_delta[o], H);
    }
    for(int l = L - 1; l >= 1; l--){
        for(int h = 0; h < H; h++){
            NN_B_H(brain, l, h) -= lr * hidden_delta[l][h];
            sub_scaled(&NN_W_H(brain, l-1, h, 0), hidden[l-1], lr * hidden_delta[l][h], H);
        }
    }
    for(int h = 0; h < H; h++){
        NN_B_H(brain, 0, h) -= lr * hidden_delta[0][h];
        sub_scaled(&NN_W_IN(brain, h, 0), input, lr * hidden_delta[0][h], NN_INPUT);
    }
}

void backprop_brain(neural_net* brain, double input[NN_INPUT], double d_output[NN_OUTPUT], double lr){
    double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    double output[NN_OUTPUT];
    forward_outputs(brain, input, hidden, output, NN_OUTPUT);
    backprop_outputs(brain, input, hidden, output, d_output, lr, NN_OUTPUT);
}

double critic_value(neural_net* critic, double input[NN_INPUT]){
    double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    double output[NN_OUTPUT];
    forward_outputs(critic, input, hidden, output, 1);
    return output[0] * VALUE_CLIP;
}

double train_critic(neural_net* critic, double input[NN_INPUT], double target_value, double* value_before){
    double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    double output[NN_OUTPUT];
    double d_output[NN_OUTPUT] = {0.0};
    forward_outputs(critic, input, hidden, output, 1);
    double prediction = output[0] * VALUE_CLIP;
    double error = prediction - clamp(target_value, -VALUE_CLIP, VALUE_CLIP);
    d_output[0] = error * VALUE_CLIP;
    backprop_outputs(critic, input, hidden, output, d_output, CRITIC_LR, 1);
    *value_before = prediction;
    return error * error;
}

double train_actor(neural_net* actor, double input[NN_INPUT], double mean[NN_OUTPUT], double action[NN_OUTPUT], double advantage){
    double d_output[NN_OUTPUT] = {0.0};
    double adv = clamp(advantage, -VALUE_CLIP, VALUE_CLIP);
    double inv_var = 1.0 / (current_action_std * current_action_std);
    for(int o = 0; o < NN_OUTPUT; o++) d_output[o] = -adv * (action[o] - mean[o]) * inv_var;
    backprop_brain(actor, input, d_output, ACTOR_LR);
    return fabs(adv);
}
