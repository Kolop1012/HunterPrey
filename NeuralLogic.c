#include <stdlib.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "NeuralLogic.h"

void nn_alloc(const nn_layout* layout, neural_net* net){
    free(net->p);
    net->p = calloc((size_t)layout->param_count, sizeof(double));
}

void nn_free(neural_net* net){
    free(net->p);
    net->p = NULL;
}

void nn_update_layout(nn_layout* layout){
    int I = layout->input, H = layout->hidden, L = layout->layers, M = layout->memory, O = layout->output;
    layout->off_w_h = H * I;
    layout->off_b_h = layout->off_w_h + (L - 1) * H * H;
    layout->off_gru_w = layout->off_b_h + L * H;
    layout->off_gru_u = layout->off_gru_w + 3 * M * H;
    layout->off_gru_b = layout->off_gru_u + 3 * M * M;
    layout->off_w_out = layout->off_gru_b + 3 * M;
    layout->off_b_out = layout->off_w_out + O * M;
    layout->param_count = layout->off_b_out + O;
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

static inline double sigmoid(double x){
    return 1.0 / (1.0 + exp(-x));
}

// Encoder: Xavier, damit tanh am Anfang nicht saettigt. GRU: gleichverteilt +-1/sqrt(memory) (wie ueblich),
// Bias 0. Die Ausgabeschicht startet klein, damit die Aktionen anfangs nahe 0 liegen.
void randomize_brain(const nn_layout* layout, neural_net* brain, double output_init_scale){
    int H = layout->hidden, L = layout->layers, M = layout->memory;
    memset(brain->p, 0, sizeof(double) * (size_t)layout->param_count);
    double limit_in = sqrt(6.0 / (double)(layout->input + H));
    double limit_hidden = sqrt(6.0 / (double)(H + H));
    double limit_gru_w = sqrt(6.0 / (double)(H + M));
    double limit_gru_u = 1.0 / sqrt((double)M);
    double limit_out = output_init_scale * sqrt(6.0 / (double)(M + layout->output));
    for(int h = 0; h < H; h++){
        for(int i = 0; i < layout->input; i++) NN_W_IN(layout, brain, h, i) = rand_range(-limit_in, limit_in);
    }
    for(int l = 0; l < L - 1; l++){
        for(int h = 0; h < H; h++){
            for(int prev = 0; prev < H; prev++) NN_W_H(layout, brain, l, h, prev) = rand_range(-limit_hidden, limit_hidden);
        }
    }
    for(int g = 0; g < 3; g++){
        for(int m = 0; m < M; m++){
            for(int k = 0; k < H; k++) NN_GRU_W(layout, brain, g, m, k) = rand_range(-limit_gru_w, limit_gru_w);
            for(int k = 0; k < M; k++) NN_GRU_U(layout, brain, g, m, k) = rand_range(-limit_gru_u, limit_gru_u);
        }
    }
    for(int o = 0; o < layout->output; o++){
        for(int m = 0; m < M; m++) NN_W_OUT(layout, brain, o, m) = rand_range(-limit_out, limit_out);
    }
}

void mutate_brain(const nn_layout* layout, neural_net* brain, double strength){
    for(int i = 0; i < layout->param_count; i++) brain->p[i] += rand_range(-strength, strength);
}

void copy_brain(const nn_layout* layout, neural_net* dest, const neural_net* src){
    memcpy(dest->p, src->p, sizeof(double) * (size_t)layout->param_count);
}

static inline double dot_product(const double* restrict w, const double* restrict x, int n, double sum){
    #pragma omp simd reduction(+:sum)
    for(int i = 0; i < n; i++) sum += w[i] * x[i];
    return sum;
}

static inline void add_scaled(double* restrict dest, const double* restrict x, double factor, int n){
    for(int i = 0; i < n; i++) dest[i] += factor * x[i];
}

static void zero_gradient(const nn_layout* layout, adam_state* state){
    memset(state->g, 0, sizeof(double) * (size_t)layout->param_count);
    state->batch_count = 0;
}

void adam_alloc(const nn_layout* layout, adam_state* state){
    state->m = calloc((size_t)layout->param_count, sizeof(double));
    state->v = calloc((size_t)layout->param_count, sizeof(double));
    state->g = calloc((size_t)layout->param_count, sizeof(double));
    state->t = 0;
    state->batch_count = 0;
}

void adam_free(adam_state* state){
    free(state->m);
    free(state->v);
    free(state->g);
    state->m = state->v = state->g = NULL;
    state->t = 0;
    state->batch_count = 0;
}

void adam_reset(const nn_layout* layout, adam_state* state){
    memset(state->m, 0, sizeof(double) * (size_t)layout->param_count);
    memset(state->v, 0, sizeof(double) * (size_t)layout->param_count);
    state->t = 0;
    zero_gradient(layout, state);
}

void adam_copy(const nn_layout* layout, adam_state* dest, const adam_state* src){
    memcpy(dest->m, src->m, sizeof(double) * (size_t)layout->param_count);
    memcpy(dest->v, src->v, sizeof(double) * (size_t)layout->param_count);
    dest->t = src->t;
    zero_gradient(layout, dest);
}

void grad_alloc(const nn_layout* layout, grad_buffer* grad){
    grad->g = calloc((size_t)layout->param_count, sizeof(double));
    grad->count = 0;
}

void grad_free(grad_buffer* grad){
    free(grad->g);
    grad->g = NULL;
    grad->count = 0;
}

// Uebertraegt die gesammelten Gradienten eines Agenten in den Mini-Batch des Netzes und leert den Sammler.
void adam_collect(const nn_layout* layout, adam_state* state, grad_buffer* grad){
    if(grad->count <= 0) return;
    add_scaled(state->g, grad->g, 1.0, layout->param_count);
    state->batch_count += grad->count;
    memset(grad->g, 0, sizeof(double) * (size_t)layout->param_count);
    grad->count = 0;
}

// Ein Adam-Schritt mit dem Mittel der gesammelten Mini-Batch-Gradienten.
void adam_flush(const nn_layout* layout, neural_net* brain, adam_state* state, double lr, double beta1, double beta2, double eps){
    if(state->batch_count <= 0) return;
    state->t++;
    double correction1 = 1.0 - pow(beta1, (double)state->t);
    double correction2 = 1.0 - pow(beta2, (double)state->t);
    double step = lr * sqrt(correction2) / correction1;
    double inverse_count = 1.0 / (double)state->batch_count;
    double* restrict w = brain->p;
    double* restrict m = state->m;
    double* restrict v = state->v;
    double* restrict g = state->g;
    for(int i = 0; i < layout->param_count; i++){
        double grad = g[i] * inverse_count;
        m[i] += (1.0 - beta1) * (grad - m[i]);
        v[i] += (1.0 - beta2) * (grad * grad - v[i]);
        w[i] -= step * m[i] / (sqrt(v[i]) + eps);
    }
    zero_gradient(layout, state);
}

// Thread-lokaler Scratch (Heap statt Stack: im Everything-Mode ist der Encoder mehrere tausend Neuronen breit).
// Slot 0: Vorwaerts-Aktivierungen, Slot 1: Deltas der Rueckwaertsrechnung. Waechst je OMP-Thread bei Bedarf;
// jeder Slot waechst unabhaengig, ein gemeinsames Realloc wuerde einen noch benutzten Puffer freigeben.
static _Thread_local double* nn_scratch_buf[2] = {NULL, NULL};
static _Thread_local size_t nn_scratch_size[2] = {0, 0};

static double* nn_scratch(int which, size_t count){
    if(nn_scratch_size[which] < count){
        free(nn_scratch_buf[which]);
        nn_scratch_buf[which] = (double*)malloc(count * sizeof(double));
        nn_scratch_size[which] = count;
    }
    return nn_scratch_buf[which];
}

// Aktivierungen eines Steps, wie sie BPTT braucht. Je Step liegen sie hintereinander:
// enc[layers*hidden] | z[M] | r[M] | n[M] | un[M] (= Un h_prev, ohne r) | h[M] | out[output]
static inline int step_stride(const nn_layout* layout){
    return layout->layers * layout->hidden + 5 * layout->memory + layout->output;
}

static void step_forward(const nn_layout* layout, const neural_net* brain, const double* input, const double* h_prev, double* act){
    int H = layout->hidden, L = layout->layers, M = layout->memory;
    double* enc = act;
    double* z = enc + L * H;
    double* r = z + M;
    double* n = r + M;
    double* un = n + M;
    double* h = un + M;
    double* out = h + M;
    for(int k = 0; k < H; k++){
        enc[k] = tanh(dot_product(&NN_W_IN(layout, brain, k, 0), input, layout->input, NN_B_H(layout, brain, 0, k)));
    }
    for(int l = 1; l < L; l++){
        for(int k = 0; k < H; k++){
            enc[l * H + k] = tanh(dot_product(&NN_W_H(layout, brain, l - 1, k, 0), enc + (l - 1) * H, H, NN_B_H(layout, brain, l, k)));
        }
    }
    const double* x = enc + (L - 1) * H;
    for(int m = 0; m < M; m++){
        z[m] = sigmoid(dot_product(&NN_GRU_U(layout, brain, NN_GATE_Z, m, 0), h_prev, M,
                       dot_product(&NN_GRU_W(layout, brain, NN_GATE_Z, m, 0), x, H, NN_GRU_B(layout, brain, NN_GATE_Z, m))));
        r[m] = sigmoid(dot_product(&NN_GRU_U(layout, brain, NN_GATE_R, m, 0), h_prev, M,
                       dot_product(&NN_GRU_W(layout, brain, NN_GATE_R, m, 0), x, H, NN_GRU_B(layout, brain, NN_GATE_R, m))));
        un[m] = dot_product(&NN_GRU_U(layout, brain, NN_GATE_N, m, 0), h_prev, M, 0.0);
    }
    for(int m = 0; m < M; m++){
        n[m] = tanh(dot_product(&NN_GRU_W(layout, brain, NN_GATE_N, m, 0), x, H, NN_GRU_B(layout, brain, NN_GATE_N, m)) + r[m] * un[m]);
        h[m] = (1.0 - z[m]) * n[m] + z[m] * h_prev[m];
    }
    for(int o = 0; o < layout->output; o++){
        out[o] = tanh(dot_product(&NN_W_OUT(layout, brain, o, 0), h, M, NN_B_OUT(layout, brain, o)));
    }
}

void nn_step(const nn_layout* layout, const neural_net* brain, const double* input, const double* h_prev, double* h_out, double* output){
    double* act = nn_scratch(0, (size_t)step_stride(layout));
    step_forward(layout, brain, input, h_prev, act);
    const double* h = act + layout->layers * layout->hidden + 4 * layout->memory;
    memcpy(h_out, h, sizeof(double) * (size_t)layout->memory);
    memcpy(output, h + layout->memory, sizeof(double) * (size_t)layout->output);
}

void nn_bptt(const nn_layout* layout, const neural_net* brain, grad_buffer* grad, int T, const double* inputs, const double* h0, const double* d_output, double grad_clip){
    if(T <= 0) return;
    int I = layout->input, H = layout->hidden, L = layout->layers, M = layout->memory, O = layout->output;
    int stride = step_stride(layout);
    neural_net g_wrap = { .p = grad->g };
    const neural_net* g = &g_wrap;

    // Vorwaerts: alle T Steps mit den aktuellen Gewichten, Start im gespeicherten Zustand h0.
    double* acts = nn_scratch(0, (size_t)T * (size_t)stride);
    for(int t = 0; t < T; t++){
        const double* h_prev = t == 0 ? h0 : acts + (size_t)(t - 1) * (size_t)stride + L * H + 4 * M;
        step_forward(layout, brain, inputs + (size_t)t * (size_t)I, h_prev, acts + (size_t)t * (size_t)stride);
    }

    // Rueckwaerts. Deltas: dh_next[M] | dh[M] | dh_prev[M] | da[3M] | dun[M] | enc_delta[L*H]
    double* work = nn_scratch(1, (size_t)(8 * M + L * H));
    double* dh_next = work;
    double* dh = dh_next + M;
    double* dh_prev = dh + M;
    double* da = dh_prev + M;
    double* dun = da + 3 * M;
    double* enc_delta = dun + M;
    double out_delta[NN_OUTPUT];
    memset(dh_next, 0, sizeof(double) * (size_t)M);

    for(int t = T - 1; t >= 0; t--){
        const double* act = acts + (size_t)t * (size_t)stride;
        const double* enc = act;
        const double* z = enc + L * H;
        const double* r = z + M;
        const double* n = r + M;
        const double* un = n + M;
        const double* h = un + M;
        const double* out = h + M;
        const double* h_prev = t == 0 ? h0 : acts + (size_t)(t - 1) * (size_t)stride + L * H + 4 * M;
        const double* x = enc + (L - 1) * H;
        const double* input = inputs + (size_t)t * (size_t)I;

        // Output
        memcpy(dh, dh_next, sizeof(double) * (size_t)M);
        for(int o = 0; o < O; o++){
            out_delta[o] = clamp(d_output[(size_t)t * (size_t)O + o], -grad_clip, grad_clip) * (1.0 - out[o] * out[o]);
            NN_B_OUT(layout, g, o) += out_delta[o];
            add_scaled(&NN_W_OUT(layout, g, o, 0), h, out_delta[o], M);
            add_scaled(dh, &NN_W_OUT(layout, brain, o, 0), out_delta[o], M);
        }

        // GRU: h = (1 - z) n + z h_prev, n = tanh(Wn x + bn + r * un)
        for(int m = 0; m < M; m++){
            double dn = dh[m] * (1.0 - z[m]);
            double dz = dh[m] * (h_prev[m] - n[m]);
            double dan = dn * (1.0 - n[m] * n[m]);
            double dr = dan * un[m];
            dh_prev[m] = dh[m] * z[m];
            da[NN_GATE_Z * M + m] = dz * z[m] * (1.0 - z[m]);
            da[NN_GATE_R * M + m] = dr * r[m] * (1.0 - r[m]);
            da[NN_GATE_N * M + m] = dan;
            dun[m] = dan * r[m];
        }
        double* dx = enc_delta + (L - 1) * H;
        memset(dx, 0, sizeof(double) * (size_t)H);
        for(int gate = 0; gate < 3; gate++){
            for(int m = 0; m < M; m++){
                double d = da[gate * M + m];
                double du = gate == NN_GATE_N ? dun[m] : d;
                NN_GRU_B(layout, g, gate, m) += d;
                add_scaled(&NN_GRU_W(layout, g, gate, m, 0), x, d, H);
                add_scaled(dx, &NN_GRU_W(layout, brain, gate, m, 0), d, H);
                add_scaled(&NN_GRU_U(layout, g, gate, m, 0), h_prev, du, M);
                add_scaled(dh_prev, &NN_GRU_U(layout, brain, gate, m, 0), du, M);
            }
        }

        // Encoder
        for(int k = 0; k < H; k++) dx[k] *= 1.0 - x[k] * x[k];
        for(int l = L - 1; l >= 1; l--){
            double* delta = enc_delta + l * H;
            double* delta_below = enc_delta + (l - 1) * H;
            memset(delta_below, 0, sizeof(double) * (size_t)H);
            for(int k = 0; k < H; k++){
                NN_B_H(layout, g, l, k) += delta[k];
                add_scaled(&NN_W_H(layout, g, l - 1, k, 0), enc + (l - 1) * H, delta[k], H);
                add_scaled(delta_below, &NN_W_H(layout, brain, l - 1, k, 0), delta[k], H);
            }
            for(int k = 0; k < H; k++) delta_below[k] *= 1.0 - enc[(l - 1) * H + k] * enc[(l - 1) * H + k];
        }
        for(int k = 0; k < H; k++){
            NN_B_H(layout, g, 0, k) += enc_delta[k];
            add_scaled(&NN_W_IN(layout, g, k, 0), input, enc_delta[k], I);
        }
        memcpy(dh_next, dh_prev, sizeof(double) * (size_t)M);
    }
    grad->count += T;
}

// ===== Net2Net =====

// Flache Indizes eines Layouts ohne Netz (fuer die Abbildung neu -> alt in nn_grow).
static inline int ix_w_in(const nn_layout* L, int h, int i){ return h * L->input + i; }
static inline int ix_w_h(const nn_layout* L, int l, int h, int prev){ return L->off_w_h + (l * L->hidden + h) * L->hidden + prev; }
static inline int ix_b_h(const nn_layout* L, int l, int h){ return L->off_b_h + l * L->hidden + h; }
static inline int ix_gru_w(const nn_layout* L, int g, int m, int k){ return L->off_gru_w + (g * L->memory + m) * L->hidden + k; }
static inline int ix_gru_u(const nn_layout* L, int g, int m, int k){ return L->off_gru_u + (g * L->memory + m) * L->memory + k; }
static inline int ix_gru_b(const nn_layout* L, int g, int m){ return L->off_gru_b + g * L->memory + m; }
static inline int ix_w_out(const nn_layout* L, int o, int m){ return L->off_w_out + o * L->memory + m; }
static inline int ix_b_out(const nn_layout* L, int o){ return L->off_b_out + o; }

// Fuer eine Schicht von old_n auf new_n Einheiten: src[u] = alte Einheit, die u nachbildet (u < old_n: sich selbst),
// frac[u] = Anteil an den ausgehenden Gewichten. Die Anteile einer Gruppe (Original + Kopien) summieren zu 1,
// sind aber zufaellig verschieden: so bleibt die Funktion exakt, und die Kopien lernen trotzdem auseinander.
static void widen_units(int old_n, int new_n, int* src, double* frac){
    double* group_sum = calloc((size_t)old_n, sizeof(double));
    int* group_size = calloc((size_t)old_n, sizeof(int));
    for(int u = 0; u < new_n; u++){
        src[u] = u < old_n ? u : rand() % old_n;
        group_size[src[u]]++;
    }
    for(int u = 0; u < new_n; u++){
        frac[u] = group_size[src[u]] > 1 ? rand_range(0.5, 1.5) : 1.0;
        group_sum[src[u]] += frac[u];
    }
    for(int u = 0; u < new_n; u++) frac[u] /= group_sum[src[u]];
    free(group_sum);
    free(group_size);
}

typedef struct grow_target{
    double* p;
    double* m;
    double* v;
    const double* old_p;
    const double* old_m;
    const double* old_v;
} grow_target;

static inline void grow_set(grow_target* t, int dst, int src, double scale){
    t->p[dst] = t->old_p[src] * scale;
    if(t->m != NULL){
        t->m[dst] = t->old_m[src] * scale;
        t->v[dst] = t->old_v[src] * scale * scale;
    }
}

void nn_grow(const nn_layout* from, const nn_layout* to, neural_net* net, adam_state* adam){
    int I = to->input, L = to->layers, O = to->output;
    int H0 = from->hidden, H1 = to->hidden, M0 = from->memory, M1 = to->memory;
    int* src_h = malloc(sizeof(int) * (size_t)(L * H1));
    double* frac_h = malloc(sizeof(double) * (size_t)(L * H1));
    int* src_m = malloc(sizeof(int) * (size_t)M1);
    double* frac_m = malloc(sizeof(double) * (size_t)M1);
    for(int l = 0; l < L; l++) widen_units(H0, H1, src_h + l * H1, frac_h + l * H1);
    widen_units(M0, M1, src_m, frac_m);

    grow_target t = {0};
    t.old_p = net->p;
    t.p = calloc((size_t)to->param_count, sizeof(double));
    if(adam != NULL){
        t.old_m = adam->m;
        t.old_v = adam->v;
        t.m = calloc((size_t)to->param_count, sizeof(double));
        t.v = calloc((size_t)to->param_count, sizeof(double));
    }

    // Eine neue Verbindung (Ziel u <- Quelle s) = alte Verbindung (src(u) <- src(s)) x Anteil der Quelle.
    for(int h = 0; h < H1; h++){
        int sh = src_h[h];
        for(int i = 0; i < I; i++) grow_set(&t, ix_w_in(to, h, i), ix_w_in(from, sh, i), 1.0);
        grow_set(&t, ix_b_h(to, 0, h), ix_b_h(from, 0, sh), 1.0);
    }
    for(int l = 0; l < L - 1; l++){
        const int* src_below = src_h + l * H1;
        const double* frac_below = frac_h + l * H1;
        const int* src_here = src_h + (l + 1) * H1;
        for(int h = 0; h < H1; h++){
            for(int prev = 0; prev < H1; prev++){
                grow_set(&t, ix_w_h(to, l, h, prev), ix_w_h(from, l, src_here[h], src_below[prev]), frac_below[prev]);
            }
            grow_set(&t, ix_b_h(to, l + 1, h), ix_b_h(from, l + 1, src_here[h]), 1.0);
        }
    }
    const int* src_last = src_h + (L - 1) * H1;
    const double* frac_last = frac_h + (L - 1) * H1;
    for(int g = 0; g < 3; g++){
        for(int m = 0; m < M1; m++){
            for(int k = 0; k < H1; k++) grow_set(&t, ix_gru_w(to, g, m, k), ix_gru_w(from, g, src_m[m], src_last[k]), frac_last[k]);
            for(int k = 0; k < M1; k++) grow_set(&t, ix_gru_u(to, g, m, k), ix_gru_u(from, g, src_m[m], src_m[k]), frac_m[k]);
            grow_set(&t, ix_gru_b(to, g, m), ix_gru_b(from, g, src_m[m]), 1.0);
        }
    }
    for(int o = 0; o < O; o++){
        for(int m = 0; m < M1; m++) grow_set(&t, ix_w_out(to, o, m), ix_w_out(from, o, src_m[m]), frac_m[m]);
        grow_set(&t, ix_b_out(to, o), ix_b_out(from, o), 1.0);
    }

    free(net->p);
    net->p = t.p;
    if(adam != NULL){
        free(adam->m);
        free(adam->v);
        free(adam->g);
        adam->m = t.m;
        adam->v = t.v;
        adam->g = calloc((size_t)to->param_count, sizeof(double));
        adam->batch_count = 0;
    }
    free(src_h);
    free(frac_h);
    free(src_m);
    free(frac_m);
}
