#ifndef NEURAL_LOGIC_H
#define NEURAL_LOGIC_H

#include <stdint.h>
#include <stdbool.h>
#include "Config.h"

// Netz = residualer Encoder -> GRU -> Output.
//   Encoder: Schicht 0: x0 = tanh(W_in input + b0), Breite `hidden`.
//            Schicht l >= 1 (residual): x_l = x_(l-1) + tanh(W_l x_(l-1) + b_l).
//            Eine neue Schicht mit W = 0, b = 0 ist exakt die Identitaet: so kann das Netz auch tiefer werden,
//            ohne dass sich sein Verhalten im Moment des Wachstums aendert.
//   GRU:     `memory` Einheiten, Input = letzte Encoder-Schicht, Zustand h wird je Agent von Step zu Step
//            weitergereicht (das Gedaechtnis). z = sig(Wz x + Uz h + bz), r = sig(Wr x + Ur h + br),
//            n = tanh(Wn x + r * (Un h) + bn), h' = (1 - z) * n + z * h.
//   Output:  `output` tanh-Ausgaenge aus h'.
// Alle Parameter liegen dicht gepackt in p:  w_in | w_h | b_h | gru_w | gru_u | gru_b | w_out | b_out

// Geometrie eines Netzes. input ist variabel: NN_INPUT (5-Nachbarn-Modus) oder
// 4*agent_input_cap + NN_INPUT_TAIL im Everything-Mode (cfg_nn_input() in Config.h).
typedef struct nn_layout{
    int input, hidden, layers, memory, output;
    int off_w_h, off_b_h, off_gru_w, off_gru_u, off_gru_b, off_w_out, off_b_out, param_count;
}nn_layout;

// Jedes Netz traegt seine eigene Form: Sippen koennen verschieden gross sein (PBT der Netz-Architektur).
typedef struct neural_net{
    double* p;
    nn_layout L;
}neural_net;

// Gradienten-Sammler eines Agenten: size Eintraege, count = Anzahl aufsummierter Samples.
// Jeder Agent sammelt fuer sich (OpenMP), adam_collect() traegt die Gradienten in das Netz seiner Sippe ein.
typedef struct grad_buffer{
    double* g;
    int size;
    int count;
}grad_buffer;

// Adam-Momente (m, v) und Mini-Batch-Gradient (g) je Netz, size Eintraege; t = Anzahl bisheriger Updates.
typedef struct adam_state{
    double* m;
    double* v;
    double* g;          // aufsummierter Gradient des laufenden Mini-Batches
    int size;
    int batch_count;    // Samples im laufenden Mini-Batch
    long long t;
}adam_state;

#define NN_GATE_Z 0
#define NN_GATE_R 1
#define NN_GATE_N 2

#define NN_W_IN(L, net, h, i)      ((net)->p[(h) * (L)->input + (i)])                                       // Input -> Encoder 0
#define NN_W_H(L, net, l, h, prev) ((net)->p[(L)->off_w_h + ((l) * (L)->hidden + (h)) * (L)->hidden + (prev)]) // Encoder l -> l+1 (residual)
#define NN_B_H(L, net, l, h)       ((net)->p[(L)->off_b_h + (l) * (L)->hidden + (h)])                       // Bias Encoder
#define NN_GRU_W(L, net, g, m, k)  ((net)->p[(L)->off_gru_w + ((g) * (L)->memory + (m)) * (L)->hidden + (k)]) // Encoder -> Gate g
#define NN_GRU_U(L, net, g, m, k)  ((net)->p[(L)->off_gru_u + ((g) * (L)->memory + (m)) * (L)->memory + (k)]) // h -> Gate g
#define NN_GRU_B(L, net, g, m)     ((net)->p[(L)->off_gru_b + (g) * (L)->memory + (m)])                     // Bias Gate g
#define NN_W_OUT(L, net, o, m)     ((net)->p[(L)->off_w_out + (o) * (L)->memory + (m)])                     // GRU -> Output
#define NN_B_OUT(L, net, o)        ((net)->p[(L)->off_b_out + (o)])                                         // Bias Output

nn_layout nn_make_layout(int input, int hidden, int layers, int memory);  // output = NN_OUTPUT
void nn_update_layout(nn_layout* layout);
void nn_alloc(neural_net* net, const nn_layout* layout);   // Form setzen, p auf param_count Nullen (altes p wird frei)
void nn_free(neural_net* net);

double rand01(void);
double rand_range(double min, double max);
double rand_normal(void);
uint64_t rng_seed_from_rand(void);
void rng_normal_fill(uint64_t* state, double* dest, int count, double scale);
double clamp(double value, double min, double max);
void normalize2(double v[2]);

void randomize_brain(neural_net* brain, double output_init_scale);
void mutate_brain(neural_net* brain, double strength);
void copy_brain(neural_net* dest, const neural_net* src);  // uebernimmt auch die Form (dest wird ggf. neu angelegt)
bool crossover_brain(neural_net* dest, const neural_net* a, const neural_net* b, double mix);

// Ein Step mit allen Aktivierungen (fuer Hebb-Lernen). act braucht nn_step_stride() Werte, Aufbau:
// Encoder [layers*hidden] | z [M] | r [M] | n [M] | U_n h [M] | h_neu [M] | Ausgaenge [output]
int  nn_step_stride(const nn_layout* L);
void nn_step_activations(const neural_net* brain, const double* input, const double* h_prev, double* act);
// wie nn_step_activations, aber Inputs ausserhalb der Bereiche ranges = {von0, bis0, von1, bis1, ...} sind
// garantiert 0 und werden in der ersten Schicht uebersprungen (Evolutions-Modus: leere Nachbar-Plaetze)
void nn_step_activations_ranges(const neural_net* brain, const double* input, const double* h_prev, double* act,
                                const int* ranges, int nranges);
// Float-Netz fuer den Evolutions-Modus: gleiche Form und Anordnung wie neural_net, aber float. Halbiert den
// Speicherverkehr des Vorwaertsschritts (bei vielen Agenten der Engpass). Gerechnet wird in float, die Summen der
// ersten Schicht in double.
typedef struct neural_net_f{
    float* p;
    nn_layout L;
    int cap;     // reservierte Eintraege von p
}neural_net_f;
void nn_f_from(neural_net_f* dst, const neural_net* src);   // Form + Werte uebernehmen (p waechst bei Bedarf)
void nn_from_f(neural_net* dst, const neural_net_f* src);   // zurueck nach double (z. B. fuer die Anzeige)
void nn_f_free(neural_net_f* net);
// wie nn_step_activations_ranges, in float
void nn_f_step_activations_ranges(const neural_net_f* brain, const float* input, const float* h_prev, float* act,
                                  const int* ranges, int nranges);

// Gewicht (Verbindung) oder Bias? Gewichte: W_in, W_h, GRU W/U, W_out.
static inline bool nn_is_weight(const nn_layout* L, int k){
    return k < L->off_b_h || (k >= L->off_gru_w && k < L->off_gru_b) || (k >= L->off_w_out && k < L->off_b_out);
}

// Ein Step: Input + GRU-Zustand h_prev -> neuer Zustand h_out und Ausgaenge (tanh).
void nn_step(const neural_net* brain, const double* input, const double* h_prev, double* h_out, double* output);

// Truncated Backpropagation Through Time ueber T Steps: startet mit dem gespeicherten Zustand h0,
// rechnet die Steps mit den aktuellen Gewichten neu und addiert die Gradienten zu grad.
// inputs: T Zeilen der Laenge input. d_output: T Zeilen der Laenge output, Ableitung des Loss nach den
// (tanh-)Ausgaengen; jeder Eintrag wird vorher auf +-grad_clip begrenzt. grad->count waechst um T.
// d_output: [T * L.output] Gradienten der Aktions-Ausgaenge (der Eintrag NN_VALUE wird ignoriert);
// value_target: [T] Ziele des Critic-Ausgangs (NULL = kein Critic-Training), value_coef dessen Gewicht.
void nn_bptt(const neural_net* brain, grad_buffer* grad, int T, const double* inputs, const double* h0, const double* d_output,
             const double* value_target, double value_coef, double grad_clip);

// Formaenderung (Net2Net). Wachsen ist exakt funktionserhaltend:
//   breiter: neue Einheiten kopieren zufaellige alte, deren ausgehende Gewichte werden zufaellig (Summe 1)
//            zwischen Original und Kopien aufgeteilt (Net2WiderNet). Die Kopien lernen trotzdem auseinander.
//   tiefer:  neue residuale Schicht am Ende mit W = 0, b = 0 (Identitaet).
// Schrumpfen ist nur naeherungsweise: es fallen die Einheiten mit den kleinsten ausgehenden Gewichten bzw. die
// residuale Schicht mit den kleinsten Gewichten weg. adam (darf NULL sein) wird passend mitgezogen.
void nn_reshape(neural_net* net, adam_state* adam, int hidden, int layers, int memory);

void adam_alloc(adam_state* state, int size);
void adam_reset(adam_state* state);
void adam_free(adam_state* state);
void adam_flush(neural_net* brain, adam_state* state, double lr, double beta1, double beta2, double eps);
void adam_copy(adam_state* dest, const adam_state* src);   // passt die Groesse an
void grad_alloc(grad_buffer* grad, int size);
void grad_free(grad_buffer* grad);
void adam_collect(adam_state* state, grad_buffer* grad);

#endif
