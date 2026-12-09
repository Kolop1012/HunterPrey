#ifndef NEURAL_LOGIC_H
#define NEURAL_LOGIC_H

#include <stdint.h>
#include <stdbool.h>
#include "Config.h"

// Alle Parameter liegen dicht gepackt (passend zu layout->hidden / layout->layers / layout->input) in p:
// w_in | w_h | b_h | w_out | b_out. p wird mit nn_alloc() auf param_count Doubles angelegt und mit
// nn_free() freigegeben — die Input-Dimension ist zur Laufzeit variabel (Everything-Mode).
typedef struct neural_net{
    double* p;
}neural_net;

// Geometrie eines Netzes. input ist variabel: 30 (NN_INPUT, 5-Nachbarn-Modus) oder
// 4*agent_input_cap + NN_INPUT_TAIL im Everything-Mode (cfg_nn_input() in Config.h).
// output ist fest NN_OUTPUT.
typedef struct nn_layout{
    int input, hidden, layers, output;
    int off_w_h, off_b_h, off_w_out, off_b_out, param_count;
}nn_layout;

// Gradienten-Sammler eines Agenten: param_count Eintraege, count = Anzahl aufsummierter Samples.
// Jeder Agent sammelt fuer sich (OpenMP), adam_collect() traegt die Gradienten in das Netz seiner Sippe ein.
typedef struct grad_buffer{
    double* g;
    int count;
}grad_buffer;

// Adam-Momente (m, v) und Mini-Batch-Gradient (g) je Netz, param_count Eintraege; t = Anzahl bisheriger Updates.
typedef struct adam_state{
    double* m;
    double* v;
    double* g;          // aufsummierter Gradient des laufenden Mini-Batches
    int batch_count;    // Samples im laufenden Mini-Batch
    long long t;
}adam_state;

#define NN_W_IN(L, net, h, i)      ((net)->p[(h) * (L)->input + (i)])                              // Gewichte Input -> H1
#define NN_W_H(L, net, l, h, prev) ((net)->p[(L)->off_w_h + ((l) * (L)->hidden + (h)) * (L)->hidden + (prev)]) // H(l) -> H(l+1)
#define NN_B_H(L, net, l, h)       ((net)->p[(L)->off_b_h + (l) * (L)->hidden + (h)])              // Bias aller Hidden Layer
#define NN_W_OUT(L, net, o, h)     ((net)->p[(L)->off_w_out + (o) * (L)->hidden + (h)])            // Gewichte H_last -> Output
#define NN_B_OUT(L, net, o)        ((net)->p[(L)->off_b_out + (o)])                                // Bias Output

void nn_update_layout(nn_layout* layout);
void nn_alloc(const nn_layout* layout, neural_net* net);   // alloziert p auf param_count (altes p wird frei)
void nn_free(neural_net* net);

double rand01(void);
double rand_range(double min, double max);
double rand_normal(void);
uint64_t rng_seed_from_rand(void);
void rng_normal_fill(uint64_t* state, double* dest, int count, double scale);
double clamp(double value, double min, double max);
double activation(double x);
void normalize2(double v[2]);

void randomize_brain(const nn_layout* layout, neural_net* brain, double output_init_scale);
void mutate_brain(const nn_layout* layout, neural_net* brain, double strength);
void copy_brain(const nn_layout* layout, neural_net* dest, const neural_net* src);

void forward_brain_cached(const nn_layout* layout, const neural_net* brain, const double* input, double* hidden, double* output);
void forward_brain(const nn_layout* layout, const neural_net* brain, const double* input, double* output);
void adam_alloc(const nn_layout* layout, adam_state* state);
void adam_reset(const nn_layout* layout, adam_state* state);
void adam_free(adam_state* state);
void adam_flush(const nn_layout* layout, neural_net* brain, adam_state* state, double lr, double beta1, double beta2, double eps);
void adam_copy(const nn_layout* layout, adam_state* dest, const adam_state* src);
void grad_alloc(const nn_layout* layout, grad_buffer* grad);
void grad_free(grad_buffer* grad);
void adam_collect(const nn_layout* layout, adam_state* state, grad_buffer* grad);
void backprop_brain(const nn_layout* layout, const neural_net* brain, grad_buffer* grad, const double* input, const double* d_output, double grad_clip);
double critic_value(const nn_layout* layout, const neural_net* critic, const double* input, double value_clip);
double train_critic(const nn_layout* layout, const neural_net* critic, grad_buffer* grad, const double* input, double target_value, double* value_before, double value_clip, double grad_clip);
double train_actor(const nn_layout* layout, const neural_net* actor, grad_buffer* grad, const double* input, const double* mean, const double* action, double advantage, const sim_config* cfg, double action_std_now);

#endif
