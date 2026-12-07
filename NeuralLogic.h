#ifndef NEURAL_LOGIC_H
#define NEURAL_LOGIC_H

#include <stdint.h>
#include "Config.h"

#define NN_MAX_PARAMS (NN_MAX_HIDDEN * NN_INPUT + (NN_MAX_LAYERS - 1) * NN_MAX_HIDDEN * NN_MAX_HIDDEN + NN_MAX_LAYERS * NN_MAX_HIDDEN + NN_OUTPUT * NN_MAX_HIDDEN + NN_OUTPUT)

// Alle Parameter liegen dicht gepackt (passend zu NN_HIDDEN_RT / NN_LAYERS_RT) am Anfang von p:
// w_in | w_h | b_h | w_out | b_out. Nur die ersten nn_param_count Eintraege sind belegt.
typedef struct neural_net{
    double p[NN_MAX_PARAMS];
}neural_net;

extern int NN_HIDDEN_RT;
extern int NN_LAYERS_RT;
extern int nn_off_w_h;
extern int nn_off_b_h;
extern int nn_off_w_out;
extern int nn_off_b_out;
extern int nn_param_count;

#define NN_W_IN(net, h, i)       ((net)->p[(h) * NN_INPUT + (i)])                                    // Gewichte Input -> H1
#define NN_W_H(net, l, h, prev)  ((net)->p[nn_off_w_h + ((l) * NN_HIDDEN_RT + (h)) * NN_HIDDEN_RT + (prev)])  // Gewichte H(l) -> H(l+1)
#define NN_B_H(net, l, h)        ((net)->p[nn_off_b_h + (l) * NN_HIDDEN_RT + (h)])                   // Bias aller Hidden Layer
#define NN_W_OUT(net, o, h)      ((net)->p[nn_off_w_out + (o) * NN_HIDDEN_RT + (h)])                 // Gewichte H_last -> Output
#define NN_B_OUT(net, o)         ((net)->p[nn_off_b_out + (o)])                                      // Bias Output

void nn_update_layout(void);
extern double current_action_std;

double rand01(void);
double rand_range(double min, double max);
double rand_normal(void);
uint64_t rng_seed_from_rand(void);
void rng_normal_fill(uint64_t* state, double* dest, int count, double scale);
double clamp(double value, double min, double max);
double activation(double x);
void normalize2(double v[2]);

void randomize_brain(neural_net* brain);
void mutate_brain(neural_net* brain, double strength);
void copy_brain(neural_net* dest, const neural_net* src);
void calculate_centroid_brain(neural_net* result, neural_net hof_array[], int count);
void push_away_from_bad_brain(neural_net* target, const neural_net* bad_brain, double alpha);
void weighted_average_brain(neural_net* dest, const neural_net* a, const neural_net* b, const neural_net* c);

void forward_brain_cached(neural_net* brain, double input[NN_INPUT], double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN], double output[NN_OUTPUT]);
void forward_brain(neural_net* brain, double input[NN_INPUT], double output[NN_OUTPUT]);
void backprop_brain(neural_net* brain, double input[NN_INPUT], double d_output[NN_OUTPUT], double lr);
double critic_value(neural_net* critic, double input[NN_INPUT]);
double train_critic(neural_net* critic, double input[NN_INPUT], double target_value, double* value_before);
double train_actor(neural_net* actor, double input[NN_INPUT], double mean[NN_OUTPUT], double action[NN_OUTPUT], double advantage);

#endif
