#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "NeuralLogic.h"

int NN_HIDDEN_RT = NN_HIDDEN;
int NN_LAYERS_RT = NN_LAYERS;
double current_action_std = ACTION_STD;
double last_epoch_actor_loss = 0.0;
double last_epoch_critic_loss = 0.0;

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
        brain->b_h[0][h] = rand_range(-0.5, 0.5);
        for(int i = 0; i < NN_INPUT; i++) brain->w_in[h][i] = rand_range(-1.0, 1.0);
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            brain->b_h[l+1][h] = rand_range(-0.5, 0.5);
            for(int prev = 0; prev < H; prev++) brain->w_h[l][h][prev] = rand_range(-1.0, 1.0);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        brain->b_out[o] = rand_range(-0.5, 0.5);
        for(int h = 0; h < H; h++) brain->w_out[o][h] = rand_range(-1.0, 1.0);
    }
}

void mutate_brain(neural_net* brain, double strength){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        brain->b_h[0][h] += rand_range(-strength, strength);
        for(int i = 0; i < NN_INPUT; i++) brain->w_in[h][i] += rand_range(-strength, strength);
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            brain->b_h[l+1][h] += rand_range(-strength, strength);
            for(int prev = 0; prev < H; prev++) brain->w_h[l][h][prev] += rand_range(-strength, strength);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        brain->b_out[o] += rand_range(-strength, strength);
        for(int h = 0; h < H; h++) brain->w_out[o][h] += rand_range(-strength, strength);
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
            result->b_h[0][h] += src->b_h[0][h] * inv;
            for(int i = 0; i < NN_INPUT; i++) result->w_in[h][i] += src->w_in[h][i] * inv;
        }
        for(int l = 0; l < L-1; l++){
            for(int h = 0; h < H; h++){
                result->b_h[l+1][h] += src->b_h[l+1][h] * inv;
                for(int prev = 0; prev < H; prev++) result->w_h[l][h][prev] += src->w_h[l][h][prev] * inv;
            }
        }
        for(int o = 0; o < NN_OUTPUT; o++){
            result->b_out[o] += src->b_out[o] * inv;
            for(int h = 0; h < H; h++) result->w_out[o][h] += src->w_out[o][h] * inv;
        }
    }
}

void push_away_from_bad_brain(neural_net* target, const neural_net* bad_brain, double alpha){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        target->b_h[0][h] += alpha * (target->b_h[0][h] - bad_brain->b_h[0][h]);
        for(int i = 0; i < NN_INPUT; i++)
            target->w_in[h][i] += alpha * (target->w_in[h][i] - bad_brain->w_in[h][i]);
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            target->b_h[l+1][h] += alpha * (target->b_h[l+1][h] - bad_brain->b_h[l+1][h]);
            for(int prev = 0; prev < H; prev++)
                target->w_h[l][h][prev] += alpha * (target->w_h[l][h][prev] - bad_brain->w_h[l][h][prev]);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        target->b_out[o] += alpha * (target->b_out[o] - bad_brain->b_out[o]);
        for(int h = 0; h < H; h++)
            target->w_out[o][h] += alpha * (target->w_out[o][h] - bad_brain->w_out[o][h]);
    }
}

void weighted_average_brain(neural_net* dest, const neural_net* a, const neural_net* b, const neural_net* c){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        dest->b_h[0][h] = 0.5*a->b_h[0][h] + 0.25*b->b_h[0][h] + 0.25*c->b_h[0][h];
        for(int i = 0; i < NN_INPUT; i++)
            dest->w_in[h][i] = 0.5*a->w_in[h][i] + 0.25*b->w_in[h][i] + 0.25*c->w_in[h][i];
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            dest->b_h[l+1][h] = 0.5*a->b_h[l+1][h] + 0.25*b->b_h[l+1][h] + 0.25*c->b_h[l+1][h];
            for(int prev = 0; prev < H; prev++)
                dest->w_h[l][h][prev] = 0.5*a->w_h[l][h][prev] + 0.25*b->w_h[l][h][prev] + 0.25*c->w_h[l][h][prev];
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        dest->b_out[o] = 0.5*a->b_out[o] + 0.25*b->b_out[o] + 0.25*c->b_out[o];
        for(int h = 0; h < H; h++)
            dest->w_out[o][h] = 0.5*a->w_out[o][h] + 0.25*b->w_out[o][h] + 0.25*c->w_out[o][h];
    }
}

void forward_brain_cached(neural_net* brain, double input[NN_INPUT], double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN], double output[NN_OUTPUT]){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        double sum = brain->b_h[0][h];
        for(int i = 0; i < NN_INPUT; i++) sum += brain->w_in[h][i] * input[i];
        hidden[0][h] = activation(sum);
    }
    for(int l = 1; l < L; l++){
        for(int h = 0; h < H; h++){
            double sum = brain->b_h[l][h];
            for(int prev = 0; prev < H; prev++) sum += brain->w_h[l-1][h][prev] * hidden[l-1][prev];
            hidden[l][h] = activation(sum);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        double sum = brain->b_out[o];
        for(int h = 0; h < H; h++) sum += brain->w_out[o][h] * hidden[L-1][h];
        output[o] = activation(sum);
    }
}

void forward_brain(neural_net* brain, double input[NN_INPUT], double output[NN_OUTPUT]){
    double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    forward_brain_cached(brain, input, hidden, output);
}

void backprop_brain(neural_net* brain, double input[NN_INPUT], double d_output[NN_OUTPUT], double lr){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    double output[NN_OUTPUT];
    double out_delta[NN_OUTPUT];
    double hidden_delta[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    forward_brain_cached(brain, input, hidden, output);
    for(int o = 0; o < NN_OUTPUT; o++){
        double g = clamp(d_output[o], -GRAD_CLIP, GRAD_CLIP);
        out_delta[o] = g * (1.0 - output[o] * output[o]);
    }
    for(int h = 0; h < H; h++){
        double sum = 0.0;
        for(int o = 0; o < NN_OUTPUT; o++) sum += brain->w_out[o][h] * out_delta[o];
        hidden_delta[L-1][h] = sum * (1.0 - hidden[L-1][h] * hidden[L-1][h]);
    }
    for(int l = L - 2; l >= 0; l--){
        for(int h = 0; h < H; h++){
            double sum = 0.0;
            for(int next = 0; next < H; next++) sum += brain->w_h[l][next][h] * hidden_delta[l+1][next];
            hidden_delta[l][h] = sum * (1.0 - hidden[l][h] * hidden[l][h]);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        brain->b_out[o] -= lr * out_delta[o];
        for(int h = 0; h < H; h++) brain->w_out[o][h] -= lr * out_delta[o] * hidden[L-1][h];
    }
    for(int l = L - 1; l >= 1; l--){
        for(int h = 0; h < H; h++){
            brain->b_h[l][h] -= lr * hidden_delta[l][h];
            for(int prev = 0; prev < H; prev++) brain->w_h[l-1][h][prev] -= lr * hidden_delta[l][h] * hidden[l-1][prev];
        }
    }
    for(int h = 0; h < H; h++){
        brain->b_h[0][h] -= lr * hidden_delta[0][h];
        for(int i = 0; i < NN_INPUT; i++) brain->w_in[h][i] -= lr * hidden_delta[0][h] * input[i];
    }
}

double critic_value(neural_net* critic, double input[NN_INPUT]){
    double output[NN_OUTPUT];
    forward_brain(critic, input, output);
    return output[0] * VALUE_CLIP;
}

void train_critic(neural_net* critic, double input[NN_INPUT], double target_value){
    double output[NN_OUTPUT];
    double d_output[NN_OUTPUT] = {0.0};
    forward_brain(critic, input, output);
    double prediction = output[0] * VALUE_CLIP;
    double error = prediction - clamp(target_value, -VALUE_CLIP, VALUE_CLIP);
    d_output[0] = error * VALUE_CLIP;
    backprop_brain(critic, input, d_output, CRITIC_LR);
    last_epoch_critic_loss += error * error;
}

void train_actor(neural_net* actor, double input[NN_INPUT], double mean[NN_OUTPUT], double action[NN_OUTPUT], double advantage){
    double d_output[NN_OUTPUT] = {0.0};
    double adv = clamp(advantage, -VALUE_CLIP, VALUE_CLIP);
    double inv_var = 1.0 / (current_action_std * current_action_std);
    for(int o = 0; o < NN_OUTPUT; o++) d_output[o] = -adv * (action[o] - mean[o]) * inv_var;
    backprop_brain(actor, input, d_output, ACTOR_LR);
    last_epoch_actor_loss += fabs(adv);
}
