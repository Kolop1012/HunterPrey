// Selbsttest der Netz-Mathematik (kein Fenster):
//   gcc -O2 -fopenmp nn_check.c NeuralLogic.c -o nn_check.exe
// 1. BPTT-Gradienten gegen numerische Ableitungen (zentrale Differenzen).
// 2. Net2Net: nach dem Wachsen (breiter, tiefer, groesseres GRU) muss das Netz fuer dieselbe Input-Folge
//    dieselben Ausgaenge liefern. Schrumpfen ist naeherungsweise, seine Abweichung wird nur angezeigt.
// Lohnt sich nach jeder Aenderung an NeuralLogic.c.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "Model/NeuralLogic.h"

#define T_STEPS 6

// Loss = sum_t (sum_Aktion c[t][o] * out[t][o] + coef/2 * (V_t - Ziel_t)^2).
#define VALUE_COEF 0.7
static double sequence_loss(const neural_net* net, const double* inputs, const double* h0, const double* c, const double* target){
    double h[NN_MAX_MEMORY], h_next[NN_MAX_MEMORY], out[NN_NET_OUTPUT];
    memcpy(h, h0, sizeof(double) * (size_t)net->L.memory);
    double loss = 0.0;
    for(int t = 0; t < T_STEPS; t++){
        nn_step(net, inputs + t * net->L.input, h, h_next, out);
        memcpy(h, h_next, sizeof(double) * (size_t)net->L.memory);
        for(int o = 0; o < net->L.output; o++){
            if(o == NN_VALUE) loss += 0.5 * VALUE_COEF * (out[o] - target[t]) * (out[o] - target[t]);
            else loss += c[t * net->L.output + o] * out[o];
        }
    }
    return loss;
}

static int gradient_check(int layers){
    nn_layout L = nn_make_layout(7, 5, layers, 4);
    L.output = NN_NET_OUTPUT;   // wie ein Critic-Netz: Aktions-Ausgaenge + linearer Wert
    nn_update_layout(&L);
    neural_net net = {0};
    nn_alloc(&net, &L);
    randomize_brain(&net, 1.0);
    // Residuale Schichten starten klein; fuer den Test kraeftiger, damit jeder Pfad zaehlt.
    for(int i = L.off_w_h; i < L.off_b_h; i++) net.p[i] *= 10.0;
    double inputs[T_STEPS * 7], h0[4], c[T_STEPS * NN_NET_OUTPUT], target[T_STEPS];
    for(int i = L.off_w_out; i < L.param_count; i++) net.p[i] = rand_range(-0.5, 0.5);   // Critic nicht bei 0
    for(int t = 0; t < T_STEPS; t++) target[t] = rand_range(-2.0, 2.0);
    for(int i = 0; i < T_STEPS * 7; i++) inputs[i] = rand_range(-1.0, 1.0);
    for(int i = 0; i < 4; i++) h0[i] = rand_range(-0.5, 0.5);
    for(int i = 0; i < T_STEPS * NN_NET_OUTPUT; i++) c[i] = rand_range(-1.0, 1.0);
    for(int i = L.off_b_h; i < L.off_gru_w; i++) net.p[i] = rand_range(-0.5, 0.5);

    grad_buffer grad = {0};
    grad_alloc(&grad, L.param_count);
    nn_bptt(&net, &grad, T_STEPS, inputs, h0, c, target, VALUE_COEF, 1e9);

    double worst = 0.0;
    for(int i = 0; i < L.param_count; i++){
        double keep = net.p[i];
        double eps = 1e-5;
        net.p[i] = keep + eps;
        double up = sequence_loss(&net, inputs, h0, c, target);
        net.p[i] = keep - eps;
        double down = sequence_loss(&net, inputs, h0, c, target);
        net.p[i] = keep;
        double numeric = (up - down) / (2.0 * eps);
        double err = fabs(numeric - grad.g[i]) / fmax(1e-6, fabs(numeric) + fabs(grad.g[i]));
        if(err > worst) worst = err;
    }
    printf("Gradientencheck (%d Encoder-Schichten, %d Parameter): max. relativer Fehler %.2e %s\n",
           layers, L.param_count, worst, worst < 1e-5 ? "OK" : "FEHLER");
    grad_free(&grad);
    nn_free(&net);
    return worst < 1e-5 ? 0 : 1;
}

static void run_sequence(const neural_net* net, const double* inputs, double* outputs){
    double h[NN_MAX_MEMORY] = {0}, h_next[NN_MAX_MEMORY];
    for(int t = 0; t < T_STEPS; t++){
        nn_step(net, inputs + t * net->L.input, h, h_next, outputs + t * NN_NET_OUTPUT);
        memcpy(h, h_next, sizeof(h_next));
    }
}

// exact = true: Wachsen, muss exakt passen. false: Schrumpfen, Abweichung nur anzeigen.
static int reshape_check(int h_from, int l_from, int m_from, int h_to, int l_to, int m_to, bool exact){
    nn_layout from = nn_make_layout(9, h_from, l_from, m_from);
    neural_net net = {0};
    nn_alloc(&net, &from);
    randomize_brain(&net, 1.0);
    for(int i = from.off_w_h; i < from.off_b_h; i++) net.p[i] *= 10.0;
    adam_state adam = {0};
    adam_alloc(&adam, from.param_count);
    for(int i = 0; i < from.param_count; i++){
        adam.m[i] = rand_range(-1.0, 1.0);
        adam.v[i] = rand01();
    }
    double inputs[T_STEPS * 9], before[T_STEPS * NN_NET_OUTPUT] = {0}, after[T_STEPS * NN_NET_OUTPUT] = {0};
    for(int i = 0; i < T_STEPS * 9; i++) inputs[i] = rand_range(-1.0, 1.0);
    run_sequence(&net, inputs, before);
    nn_reshape(&net, &adam, h_to, l_to, m_to);
    run_sequence(&net, inputs, after);
    double worst = 0.0;
    for(int i = 0; i < T_STEPS * NN_NET_OUTPUT; i++) worst = fmax(worst, fabs(before[i] - after[i]));
    bool sizes_ok = net.L.param_count == adam.size && net.L.hidden == h_to && net.L.layers == l_to && net.L.memory == m_to;
    bool ok = sizes_ok && (!exact || worst < 1e-12);
    printf("%s %dx%d GRU %d -> %dx%d GRU %d: max. Abweichung %.2e %s\n", exact ? "Wachsen   " : "Schrumpfen",
           h_from, l_from, m_from, h_to, l_to, m_to, worst, ok ? (exact ? "OK" : "(naeherungsweise, OK)") : "FEHLER");
    adam_free(&adam);
    nn_free(&net);
    return ok ? 0 : 1;
}

// Float-Netz (Evolutions-Modus) gegen das double-Netz: gleiche Aktivierungen bis auf float-Rundung, mit und ohne
// uebersprungene Input-Bereiche, ueber mehrere Steps (GRU-Zustand laeuft mit).
static int float_check(int input, int hidden, int layers, int memory){
    nn_layout L = nn_make_layout(input, hidden, layers, memory);
    neural_net net = {0};
    nn_alloc(&net, &L);
    randomize_brain(&net, 1.0);
    for(int i = 0; i < L.param_count; i++) if(rand01() < 0.3) net.p[i] = 0.0;
    neural_net_f nf = {0};
    nn_f_from(&nf, &net);
    int S = nn_step_stride(&L);
    double* act = calloc((size_t)S, sizeof(double));
    float* actf = calloc((size_t)S, sizeof(float));
    double* in = calloc((size_t)input, sizeof(double));
    float* inf = calloc((size_t)input, sizeof(float));
    double* h = calloc((size_t)memory, sizeof(double));
    float* hf = calloc((size_t)memory, sizeof(float));
    int ranges[4] = {0, input / 3, input / 2, input};   // Inputs dazwischen sind 0
    double worst = 0.0;
    for(int t = 0; t < 20; t++){
        for(int i = 0; i < input; i++){
            bool zero = i >= ranges[1] && i < ranges[2];
            in[i] = zero ? 0.0 : (double)(float)rand_range(-1.0, 1.0);
            inf[i] = (float)in[i];
        }
        nn_step_activations_ranges(&net, in, h, act, t % 2 ? ranges : NULL, t % 2 ? 2 : 0);
        nn_f_step_activations_ranges(&nf, inf, hf, actf, t % 2 ? ranges : NULL, t % 2 ? 2 : 0);
        for(int k = 0; k < S; k++) worst = fmax(worst, fabs(act[k] - (double)actf[k]));
        const double* hn = act + layers * hidden + 4 * memory;
        const float* hnf = actf + layers * hidden + 4 * memory;
        for(int m = 0; m < memory; m++){ h[m] = hn[m]; hf[m] = hnf[m]; }
    }
    neural_net back = {0};
    nn_from_f(&back, &nf);
    double back_err = 0.0;
    for(int i = 0; i < L.param_count; i++) back_err = fmax(back_err, fabs(back.p[i] - net.p[i]));
    bool ok = worst < 1e-4 && back_err < 1e-6;
    printf("Float-Netz %d Inputs, %dx%d, GRU %d: max. Abweichung %.2e, Rueckwandlung %.2e %s\n", input, hidden, layers, memory,
           worst, back_err, ok ? "OK" : "FEHLER");
    free(act); free(actf); free(in); free(inf); free(h); free(hf);
    nn_free(&net); nn_free(&back); nn_f_free(&nf);
    return ok ? 0 : 1;
}

int main(void){
    srand(3);
    int failures = 0;
    failures += gradient_check(1);
    failures += gradient_check(3);
    failures += reshape_check(4, 1, 3, 9, 1, 7, true);
    failures += reshape_check(6, 2, 4, 6, 4, 4, true);
    failures += reshape_check(2, 1, 1, 12, 3, 8, true);
    failures += reshape_check(12, 3, 8, 8, 2, 5, false);
    failures += float_check(267, 8, 2, 8);
    failures += float_check(267, 2, 1, 2);
    failures += float_check(50, 24, 4, 16);
    printf(failures == 0 ? "Alle Checks bestanden\n" : "%d Check(s) fehlgeschlagen\n", failures);
    return failures;
}
