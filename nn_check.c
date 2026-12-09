// Selbsttest der Netz-Mathematik (kein Fenster):
//   gcc -O2 -fopenmp nn_check.c NeuralLogic.c -o nn_check.exe
// 1. BPTT-Gradienten gegen numerische Ableitungen (zentrale Differenzen).
// 2. Net2Net: nach nn_grow muss das Netz fuer dieselbe Input-Folge dieselben Ausgaenge liefern.
// Lohnt sich nach jeder Aenderung an NeuralLogic.c.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "NeuralLogic.h"

#define T_STEPS 6

static void make_layout(nn_layout* L, int input, int hidden, int layers, int memory){
    L->input = input;
    L->hidden = hidden;
    L->layers = layers;
    L->memory = memory;
    L->output = NN_OUTPUT;
    nn_update_layout(L);
}

// Loss = sum_t sum_o c[t][o] * out[t][o]; d Loss / d out = c.
static double sequence_loss(const nn_layout* L, const neural_net* net, const double* inputs, const double* h0, const double* c){
    double h[NN_MAX_MEMORY], h_next[NN_MAX_MEMORY], out[NN_OUTPUT];
    memcpy(h, h0, sizeof(double) * (size_t)L->memory);
    double loss = 0.0;
    for(int t = 0; t < T_STEPS; t++){
        nn_step(L, net, inputs + t * L->input, h, h_next, out);
        memcpy(h, h_next, sizeof(double) * (size_t)L->memory);
        for(int o = 0; o < L->output; o++) loss += c[t * L->output + o] * out[o];
    }
    return loss;
}

static int gradient_check(int layers){
    nn_layout L;
    make_layout(&L, 7, 5, layers, 4);
    neural_net net = {0};
    nn_alloc(&L, &net);
    randomize_brain(&L, &net, 1.0);
    double inputs[T_STEPS * 7], h0[4], c[T_STEPS * NN_OUTPUT];
    for(int i = 0; i < T_STEPS * 7; i++) inputs[i] = rand_range(-1.0, 1.0);
    for(int i = 0; i < 4; i++) h0[i] = rand_range(-0.5, 0.5);
    for(int i = 0; i < T_STEPS * NN_OUTPUT; i++) c[i] = rand_range(-1.0, 1.0);

    grad_buffer grad = {0};
    grad_alloc(&L, &grad);
    nn_bptt(&L, &net, &grad, T_STEPS, inputs, h0, c, 1e9);

    double worst = 0.0;
    for(int i = 0; i < L.param_count; i++){
        double keep = net.p[i];
        double eps = 1e-5;
        net.p[i] = keep + eps;
        double up = sequence_loss(&L, &net, inputs, h0, c);
        net.p[i] = keep - eps;
        double down = sequence_loss(&L, &net, inputs, h0, c);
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

static int growth_check(int layers, int h_from, int h_to, int m_from, int m_to){
    nn_layout from, to;
    make_layout(&from, 9, h_from, layers, m_from);
    make_layout(&to, 9, h_to, layers, m_to);
    neural_net net = {0};
    nn_alloc(&from, &net);
    randomize_brain(&from, &net, 1.0);
    adam_state adam = {0};
    adam_alloc(&from, &adam);
    for(int i = 0; i < from.param_count; i++){
        adam.m[i] = rand_range(-1.0, 1.0);
        adam.v[i] = rand01();
    }
    double inputs[T_STEPS * 9], before[T_STEPS * NN_OUTPUT], after[T_STEPS * NN_OUTPUT];
    for(int i = 0; i < T_STEPS * 9; i++) inputs[i] = rand_range(-1.0, 1.0);
    double h[NN_MAX_MEMORY] = {0}, h_next[NN_MAX_MEMORY];
    for(int t = 0; t < T_STEPS; t++){
        nn_step(&from, &net, inputs + t * 9, h, h_next, before + t * NN_OUTPUT);
        memcpy(h, h_next, sizeof(h_next));
    }
    nn_grow(&from, &to, &net, &adam);
    memset(h, 0, sizeof(h));
    for(int t = 0; t < T_STEPS; t++){
        nn_step(&to, &net, inputs + t * 9, h, h_next, after + t * NN_OUTPUT);
        memcpy(h, h_next, sizeof(h_next));
    }
    double worst = 0.0;
    for(int i = 0; i < T_STEPS * NN_OUTPUT; i++) worst = fmax(worst, fabs(before[i] - after[i]));
    printf("Net2Net %dx%d GRU %d -> %dx%d GRU %d: max. Abweichung der Ausgaenge %.2e %s\n",
           h_from, layers, m_from, h_to, layers, m_to, worst, worst < 1e-12 ? "OK" : "FEHLER");
    adam_free(&adam);
    nn_free(&net);
    return worst < 1e-12 ? 0 : 1;
}

int main(void){
    srand(3);
    int failures = 0;
    failures += gradient_check(1);
    failures += gradient_check(3);
    failures += growth_check(1, 4, 9, 3, 7);
    failures += growth_check(3, 6, 10, 4, 4);
    failures += growth_check(2, 2, 12, 1, 8);
    printf(failures == 0 ? "Alle Checks bestanden\n" : "%d Check(s) fehlgeschlagen\n", failures);
    return failures;
}
