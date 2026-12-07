#ifndef NEURAL_LOGIC_H
#define NEURAL_LOGIC_H

#include "Config.h"

typedef struct neural_net{
    double w_in[NN_MAX_HIDDEN][NN_INPUT];                       // Gewichte Input -> H1
    double w_h[NN_MAX_LAYERS-1][NN_MAX_HIDDEN][NN_MAX_HIDDEN];  // Gewichte H(l) -> H(l+1)
    double b_h[NN_MAX_LAYERS][NN_MAX_HIDDEN];                   // Bias aller Hidden Layer
    double w_out[NN_OUTPUT][NN_MAX_HIDDEN];                     // Gewichte H_last -> Output
    double b_out[NN_OUTPUT];                                    // Bias Output
}neural_net;

extern int NN_HIDDEN_RT;
extern int NN_LAYERS_RT;
extern double current_action_std;
extern double last_epoch_actor_loss;
extern double last_epoch_critic_loss;

double rand01(void);
double rand_range(double min, double max);
double rand_normal(void);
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
void train_critic(neural_net* critic, double input[NN_INPUT], double target_value);
void train_actor(neural_net* actor, double input[NN_INPUT], double mean[NN_OUTPUT], double action[NN_OUTPUT], double advantage);

#endif
