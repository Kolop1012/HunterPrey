#ifndef NEURAL_LOGIC_H
#define NEURAL_LOGIC_H

#include <stdint.h>
#include <stdbool.h>
#include "Config.h"

// Netz = Encoder -> GRU -> Output.
//   Encoder: `layers` tanh-Schichten der Breite `hidden` (erste Schicht liest den Input).
//   GRU:     `memory` Einheiten, Input = letzte Encoder-Schicht, Zustand h wird je Agent von Step zu Step
//            weitergereicht (das Gedaechtnis). z = sig(Wz x + Uz h + bz), r = sig(Wr x + Ur h + br),
//            n = tanh(Wn x + r * (Un h) + bn), h' = (1 - z) * n + z * h.
//   Output:  `output` tanh-Ausgaenge aus h'.
// Alle Parameter liegen dicht gepackt in p (nn_alloc legt param_count Doubles an):
//   w_in | w_h | b_h | gru_w | gru_u | gru_b | w_out | b_out
typedef struct neural_net{
    double* p;
}neural_net;

// Geometrie eines Netzes. input ist variabel: NN_INPUT (5-Nachbarn-Modus) oder
// 4*agent_input_cap + NN_INPUT_TAIL im Everything-Mode (cfg_nn_input() in Config.h).
// hidden und memory koennen waehrend des Trainings wachsen (nn_grow, Net2Net).
typedef struct nn_layout{
    int input, hidden, layers, memory, output;
    int off_w_h, off_b_h, off_gru_w, off_gru_u, off_gru_b, off_w_out, off_b_out, param_count;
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

#define NN_GATE_Z 0
#define NN_GATE_R 1
#define NN_GATE_N 2

#define NN_W_IN(L, net, h, i)      ((net)->p[(h) * (L)->input + (i)])                                       // Input -> Encoder 1
#define NN_W_H(L, net, l, h, prev) ((net)->p[(L)->off_w_h + ((l) * (L)->hidden + (h)) * (L)->hidden + (prev)]) // Encoder l -> l+1
#define NN_B_H(L, net, l, h)       ((net)->p[(L)->off_b_h + (l) * (L)->hidden + (h)])                       // Bias Encoder
#define NN_GRU_W(L, net, g, m, k)  ((net)->p[(L)->off_gru_w + ((g) * (L)->memory + (m)) * (L)->hidden + (k)]) // Encoder -> Gate g
#define NN_GRU_U(L, net, g, m, k)  ((net)->p[(L)->off_gru_u + ((g) * (L)->memory + (m)) * (L)->memory + (k)]) // h -> Gate g
#define NN_GRU_B(L, net, g, m)     ((net)->p[(L)->off_gru_b + (g) * (L)->memory + (m)])                     // Bias Gate g
#define NN_W_OUT(L, net, o, m)     ((net)->p[(L)->off_w_out + (o) * (L)->memory + (m)])                     // GRU -> Output
#define NN_B_OUT(L, net, o)        ((net)->p[(L)->off_b_out + (o)])                                         // Bias Output

void nn_update_layout(nn_layout* layout);
void nn_alloc(const nn_layout* layout, neural_net* net);   // alloziert p auf param_count (altes p wird frei)
void nn_free(neural_net* net);

double rand01(void);
double rand_range(double min, double max);
double rand_normal(void);
uint64_t rng_seed_from_rand(void);
void rng_normal_fill(uint64_t* state, double* dest, int count, double scale);
double clamp(double value, double min, double max);
void normalize2(double v[2]);

void randomize_brain(const nn_layout* layout, neural_net* brain, double output_init_scale);
void mutate_brain(const nn_layout* layout, neural_net* brain, double strength);
void copy_brain(const nn_layout* layout, neural_net* dest, const neural_net* src);

// Ein Step: Input + GRU-Zustand h_prev -> neuer Zustand h_out und Ausgaenge (tanh).
void nn_step(const nn_layout* layout, const neural_net* brain, const double* input, const double* h_prev, double* h_out, double* output);

// Truncated Backpropagation Through Time ueber T Steps: startet mit dem gespeicherten Zustand h0,
// rechnet die Steps mit den aktuellen Gewichten neu und addiert die Gradienten zu grad.
// inputs: T Zeilen der Laenge input. d_output: T Zeilen der Laenge output, Ableitung des Loss nach den
// (tanh-)Ausgaengen; jeder Eintrag wird vorher auf +-grad_clip begrenzt. grad->count waechst um T.
void nn_bptt(const nn_layout* layout, const neural_net* brain, grad_buffer* grad, int T, const double* inputs, const double* h0, const double* d_output, double grad_clip);

// Net2WiderNet: bringt ein Netz von layout `from` auf das breitere `to` (hidden/memory gleich oder groesser,
// input/layers/output gleich). Neue Einheiten sind Kopien zufaelliger alter Einheiten; deren ausgehende Gewichte
// werden zufaellig (aber mit Summe 1) zwischen Original und Kopien aufgeteilt. Das Netz berechnet danach exakt
// dieselbe Funktion, die Kopien bekommen aber verschiedene Gradienten und lernen auseinander.
// adam (darf NULL sein) wird passend mitgezogen: m wie die Gewichte, v mit dem Quadrat des Anteils.
void nn_grow(const nn_layout* from, const nn_layout* to, neural_net* net, adam_state* adam);

void adam_alloc(const nn_layout* layout, adam_state* state);
void adam_reset(const nn_layout* layout, adam_state* state);
void adam_free(adam_state* state);
void adam_flush(const nn_layout* layout, neural_net* brain, adam_state* state, double lr, double beta1, double beta2, double eps);
void adam_copy(const nn_layout* layout, adam_state* dest, const adam_state* src);
void grad_alloc(const nn_layout* layout, grad_buffer* grad);
void grad_free(grad_buffer* grad);
void adam_collect(const nn_layout* layout, adam_state* state, grad_buffer* grad);

#endif
