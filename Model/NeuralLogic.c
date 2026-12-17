#include <stdlib.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "NeuralLogic.h"

nn_layout nn_make_layout(int input, int hidden, int layers, int memory){
    nn_layout L = {0};
    L.input = input;
    L.hidden = hidden;
    L.layers = layers;
    L.memory = memory;
    L.output = NN_OUTPUT;   // Critic-Netze setzen NN_NET_OUTPUT und rufen nn_update_layout
    nn_update_layout(&L);
    return L;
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

void nn_alloc(neural_net* net, const nn_layout* layout){
    free(net->p);
    net->L = *layout;
    net->p = calloc((size_t)layout->param_count, sizeof(double));
}

void nn_free(neural_net* net){
    free(net->p);
    net->p = NULL;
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

static inline double dot_product(const double* restrict w, const double* restrict x, int n, double sum){
    #pragma omp simd reduction(+:sum)
    for(int i = 0; i < n; i++) sum += w[i] * x[i];
    return sum;
}

static inline void add_scaled(double* restrict dest, const double* restrict x, double factor, int n){
    for(int i = 0; i < n; i++) dest[i] += factor * x[i];
}

// Encoder-Schicht 0: Xavier. Residuale Schichten starten klein (x 0.1), damit jede am Anfang nahe an der
// Identitaet liegt und tiefe Encoder nicht saettigen. GRU: +-1/sqrt(memory). Ausgabeschicht klein, damit die
// Aktionen anfangs nahe 0 liegen. Alle Biases 0.
void randomize_brain(neural_net* brain, double output_init_scale){
    const nn_layout* L = &brain->L;
    int H = L->hidden, M = L->memory;
    memset(brain->p, 0, sizeof(double) * (size_t)L->param_count);
    double limit_in = sqrt(6.0 / (double)(L->input + H));
    double limit_res = 0.1 * sqrt(6.0 / (double)(H + H));
    double limit_gru_w = sqrt(6.0 / (double)(H + M));
    double limit_gru_u = 1.0 / sqrt((double)M);
    double limit_out = output_init_scale * sqrt(6.0 / (double)(M + L->output));
    for(int h = 0; h < H; h++){
        for(int i = 0; i < L->input; i++) NN_W_IN(L, brain, h, i) = rand_range(-limit_in, limit_in);
    }
    for(int l = 0; l < L->layers - 1; l++){
        for(int h = 0; h < H; h++){
            for(int prev = 0; prev < H; prev++) NN_W_H(L, brain, l, h, prev) = rand_range(-limit_res, limit_res);
        }
    }
    for(int g = 0; g < 3; g++){
        for(int m = 0; m < M; m++){
            for(int k = 0; k < H; k++) NN_GRU_W(L, brain, g, m, k) = rand_range(-limit_gru_w, limit_gru_w);
            for(int k = 0; k < M; k++) NN_GRU_U(L, brain, g, m, k) = rand_range(-limit_gru_u, limit_gru_u);
        }
    }
    for(int o = 0; o < L->output; o++){
        // Der Critic startet bei 0 (er lernt erst, was ein Zustand wert ist).
        for(int m = 0; m < M; m++) NN_W_OUT(L, brain, o, m) = o == NN_VALUE ? 0.0 : rand_range(-limit_out, limit_out);
        NN_B_OUT(L, brain, o) = 0.0;
    }
}

void mutate_brain(neural_net* brain, double strength){
    for(int i = 0; i < brain->L.param_count; i++) brain->p[i] += rand_range(-strength, strength);
}

void copy_brain(neural_net* dest, const neural_net* src){
    if(dest->p == NULL || dest->L.param_count != src->L.param_count){
        free(dest->p);
        dest->p = malloc(sizeof(double) * (size_t)src->L.param_count);
    }
    dest->L = src->L;
    memcpy(dest->p, src->p, sizeof(double) * (size_t)src->L.param_count);
}

// Sexuelle Fortpflanzung: Kind = Mischung zweier Eltern, Gewicht fuer Gewicht alpha * a + (1 - alpha) * b mit
// alpha in 0.5 +- mix. Haben die Eltern verschiedene Netzformen, gibt es keine sinnvolle Zuordnung der
// Gewichte: dann wird das Kind eine Kopie von a. Gibt zurueck, ob gemischt wurde.
bool crossover_brain(neural_net* dest, const neural_net* a, const neural_net* b, double mix){
    copy_brain(dest, a);
    if(dest->p == NULL || b->p == NULL) return false;
    if(a->L.param_count != b->L.param_count || a->L.input != b->L.input || a->L.hidden != b->L.hidden
       || a->L.layers != b->L.layers || a->L.memory != b->L.memory) return false;
    double alpha = 0.5 + rand_range(-mix, mix);
    for(int i = 0; i < dest->L.param_count; i++) dest->p[i] = alpha * a->p[i] + (1.0 - alpha) * b->p[i];
    return true;
}

// ===== Adam / Gradienten =====

static void zero_gradient(adam_state* state){
    memset(state->g, 0, sizeof(double) * (size_t)state->size);
    state->batch_count = 0;
}

void adam_alloc(adam_state* state, int size){
    state->m = calloc((size_t)size, sizeof(double));
    state->v = calloc((size_t)size, sizeof(double));
    state->g = calloc((size_t)size, sizeof(double));
    state->size = size;
    state->t = 0;
    state->batch_count = 0;
}

void adam_free(adam_state* state){
    free(state->m);
    free(state->v);
    free(state->g);
    state->m = state->v = state->g = NULL;
    state->size = 0;
    state->t = 0;
    state->batch_count = 0;
}

void adam_reset(adam_state* state){
    memset(state->m, 0, sizeof(double) * (size_t)state->size);
    memset(state->v, 0, sizeof(double) * (size_t)state->size);
    state->t = 0;
    zero_gradient(state);
}

void adam_copy(adam_state* dest, const adam_state* src){
    if(dest->size != src->size || dest->m == NULL){
        adam_free(dest);
        adam_alloc(dest, src->size);
    }
    memcpy(dest->m, src->m, sizeof(double) * (size_t)src->size);
    memcpy(dest->v, src->v, sizeof(double) * (size_t)src->size);
    dest->t = src->t;
    zero_gradient(dest);
}

void grad_alloc(grad_buffer* grad, int size){
    grad->g = calloc((size_t)size, sizeof(double));
    grad->size = size;
    grad->count = 0;
}

void grad_free(grad_buffer* grad){
    free(grad->g);
    grad->g = NULL;
    grad->size = 0;
    grad->count = 0;
}

// Uebertraegt die gesammelten Gradienten eines Agenten in den Mini-Batch des Netzes und leert den Sammler.
// Passt die Groesse nicht (Netz hat zwischendurch die Form gewechselt), werden die Gradienten verworfen.
void adam_collect(adam_state* state, grad_buffer* grad){
    if(grad->count <= 0) return;
    if(grad->size == state->size){
        add_scaled(state->g, grad->g, 1.0, state->size);
        state->batch_count += grad->count;
    }
    memset(grad->g, 0, sizeof(double) * (size_t)grad->size);
    grad->count = 0;
}

// Ein Adam-Schritt mit dem Mittel der gesammelten Mini-Batch-Gradienten.
void adam_flush(neural_net* brain, adam_state* state, double lr, double beta1, double beta2, double eps){
    if(state->batch_count <= 0 || state->size != brain->L.param_count) return;
    state->t++;
    double correction1 = 1.0 - pow(beta1, (double)state->t);
    double correction2 = 1.0 - pow(beta2, (double)state->t);
    double step = lr * sqrt(correction2) / correction1;
    double inverse_count = 1.0 / (double)state->batch_count;
    double* restrict w = brain->p;
    double* restrict m = state->m;
    double* restrict v = state->v;
    double* restrict g = state->g;
    for(int i = 0; i < state->size; i++){
        double grad = g[i] * inverse_count;
        m[i] += (1.0 - beta1) * (grad - m[i]);
        v[i] += (1.0 - beta2) * (grad * grad - v[i]);
        w[i] -= step * m[i] / (sqrt(v[i]) + eps);
    }
    zero_gradient(state);
}

// ===== Vorwaerts / BPTT =====

// Thread-lokaler Scratch (Heap statt Stack: im Everything-Mode ist der Encoder mehrere hundert Neuronen breit).
// Slot 0: Vorwaerts-Aktivierungen, Slot 1: Deltas der Rueckwaertsrechnung. Jeder Slot waechst unabhaengig.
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

// Aktivierungen eines Steps: enc[layers*hidden] (x_l) | z[M] | r[M] | n[M] | un[M] (= Un h_prev) | h[M] | out[output]
static inline int step_stride(const nn_layout* L){
    return L->layers * L->hidden + 5 * L->memory + L->output;
}

// ranges (optional): Paare [von, bis) der Inputs, die nicht 0 sein koennen; alle anderen Inputs sind genau 0 und
// werden in der ersten Schicht uebersprungen (gleiches Ergebnis bis auf die Rundung der Summen-Reihenfolge).
static void step_forward_ranges(const neural_net* brain, const double* input, const double* h_prev, double* act,
                                const int* ranges, int nranges){
    const nn_layout* L = &brain->L;
    int H = L->hidden, M = L->memory;
    double* enc = act;
    double* z = enc + L->layers * H;
    double* r = z + M;
    double* n = r + M;
    double* un = n + M;
    double* h = un + M;
    double* out = h + M;
    for(int k = 0; k < H; k++){
        if(ranges == NULL){
            enc[k] = tanh(dot_product(&NN_W_IN(L, brain, k, 0), input, L->input, NN_B_H(L, brain, 0, k)));
        } else {
            const double* row = &NN_W_IN(L, brain, k, 0);
            double s = NN_B_H(L, brain, 0, k);
            for(int q = 0; q < nranges; q++) s = dot_product(row + ranges[2 * q], input + ranges[2 * q], ranges[2 * q + 1] - ranges[2 * q], s);
            enc[k] = tanh(s);
        }
    }
    for(int l = 1; l < L->layers; l++){
        const double* below = enc + (l - 1) * H;
        for(int k = 0; k < H; k++){
            enc[l * H + k] = below[k] + tanh(dot_product(&NN_W_H(L, brain, l - 1, k, 0), below, H, NN_B_H(L, brain, l, k)));
        }
    }
    const double* x = enc + (L->layers - 1) * H;
    for(int m = 0; m < M; m++){
        z[m] = sigmoid(dot_product(&NN_GRU_U(L, brain, NN_GATE_Z, m, 0), h_prev, M,
                       dot_product(&NN_GRU_W(L, brain, NN_GATE_Z, m, 0), x, H, NN_GRU_B(L, brain, NN_GATE_Z, m))));
        r[m] = sigmoid(dot_product(&NN_GRU_U(L, brain, NN_GATE_R, m, 0), h_prev, M,
                       dot_product(&NN_GRU_W(L, brain, NN_GATE_R, m, 0), x, H, NN_GRU_B(L, brain, NN_GATE_R, m))));
        un[m] = dot_product(&NN_GRU_U(L, brain, NN_GATE_N, m, 0), h_prev, M, 0.0);
    }
    for(int m = 0; m < M; m++){
        n[m] = tanh(dot_product(&NN_GRU_W(L, brain, NN_GATE_N, m, 0), x, H, NN_GRU_B(L, brain, NN_GATE_N, m)) + r[m] * un[m]);
        h[m] = (1.0 - z[m]) * n[m] + z[m] * h_prev[m];
    }
    for(int o = 0; o < L->output; o++){
        double v = dot_product(&NN_W_OUT(L, brain, o, 0), h, M, NN_B_OUT(L, brain, o));
        out[o] = o == NN_VALUE ? v : tanh(v);   // Aktion begrenzt, Wert-Schaetzung linear
    }
}

static void step_forward(const neural_net* brain, const double* input, const double* h_prev, double* act){
    step_forward_ranges(brain, input, h_prev, act, NULL, 0);
}

int nn_step_stride(const nn_layout* L){ return step_stride(L); }

void nn_step_activations_ranges(const neural_net* brain, const double* input, const double* h_prev, double* act,
                                const int* ranges, int nranges){
    step_forward_ranges(brain, input, h_prev, act, ranges, nranges);
}

void nn_step_activations(const neural_net* brain, const double* input, const double* h_prev, double* act){
    step_forward(brain, input, h_prev, act);
}

// ===== Float-Netz (Evolutions-Modus) =====

void nn_f_from(neural_net_f* dst, const neural_net* src){
    int n = src->L.param_count;
    if(dst->cap < n || dst->p == NULL){
        free(dst->p);
        dst->p = malloc(sizeof(float) * (size_t)(n > 0 ? n : 1));
        dst->cap = n;
    }
    dst->L = src->L;
    for(int k = 0; k < n; k++) dst->p[k] = (float)src->p[k];
}

void nn_from_f(neural_net* dst, const neural_net_f* src){
    nn_alloc(dst, &src->L);
    for(int k = 0; k < src->L.param_count; k++) dst->p[k] = src->p[k];
}

void nn_f_free(neural_net_f* net){
    free(net->p);
    net->p = NULL;
    net->cap = 0;
}

static inline float dot_f(const float* restrict w, const float* restrict x, int n, float sum){
    #pragma omp simd reduction(+:sum)
    for(int i = 0; i < n; i++) sum += w[i] * x[i];
    return sum;
}
static inline float sigmoid_f(float x){ return 1.0f / (1.0f + expf(-x)); }

void nn_f_step_activations_ranges(const neural_net_f* brain, const float* input, const float* h_prev, float* act,
                                  const int* ranges, int nranges){
    const nn_layout* L = &brain->L;
    const float* p = brain->p;
    int H = L->hidden, M = L->memory, I = L->input;
    float* enc = act;
    float* z = enc + L->layers * H;
    float* r = z + M;
    float* n = r + M;
    float* un = n + M;
    float* h = un + M;
    float* out = h + M;
    for(int k = 0; k < H; k++){
        const float* row = p + (size_t)k * I;
        float s = p[L->off_b_h + k];
        if(ranges == NULL) s = dot_f(row, input, I, s);
        else for(int q = 0; q < nranges; q++) s = dot_f(row + ranges[2 * q], input + ranges[2 * q], ranges[2 * q + 1] - ranges[2 * q], s);
        enc[k] = tanhf(s);
    }
    for(int l = 1; l < L->layers; l++){
        const float* below = enc + (l - 1) * H;
        for(int k = 0; k < H; k++){
            const float* row = p + L->off_w_h + ((size_t)(l - 1) * H + k) * H;
            enc[l * H + k] = below[k] + tanhf(dot_f(row, below, H, p[L->off_b_h + l * H + k]));
        }
    }
    const float* x = enc + (L->layers - 1) * H;
    #define GW(g, m) (p + L->off_gru_w + ((size_t)(g) * M + (m)) * H)
    #define GU(g, m) (p + L->off_gru_u + ((size_t)(g) * M + (m)) * M)
    #define GB(g, m) (p[L->off_gru_b + (g) * M + (m)])
    for(int m = 0; m < M; m++){
        z[m] = sigmoid_f(dot_f(GU(NN_GATE_Z, m), h_prev, M, dot_f(GW(NN_GATE_Z, m), x, H, GB(NN_GATE_Z, m))));
        r[m] = sigmoid_f(dot_f(GU(NN_GATE_R, m), h_prev, M, dot_f(GW(NN_GATE_R, m), x, H, GB(NN_GATE_R, m))));
        un[m] = dot_f(GU(NN_GATE_N, m), h_prev, M, 0.0f);
    }
    for(int m = 0; m < M; m++){
        n[m] = tanhf(dot_f(GW(NN_GATE_N, m), x, H, GB(NN_GATE_N, m)) + r[m] * un[m]);
        h[m] = (1.0f - z[m]) * n[m] + z[m] * h_prev[m];
    }
    #undef GW
    #undef GU
    #undef GB
    for(int o = 0; o < L->output; o++){
        float v = dot_f(p + L->off_w_out + (size_t)o * M, h, M, p[L->off_b_out + o]);
        out[o] = o == NN_VALUE ? v : tanhf(v);
    }
}

void nn_step(const neural_net* brain, const double* input, const double* h_prev, double* h_out, double* output){
    const nn_layout* L = &brain->L;
    double* act = nn_scratch(0, (size_t)step_stride(L));
    step_forward(brain, input, h_prev, act);
    const double* h = act + L->layers * L->hidden + 4 * L->memory;
    memcpy(h_out, h, sizeof(double) * (size_t)L->memory);
    memcpy(output, h + L->memory, sizeof(double) * (size_t)L->output);
}

void nn_bptt(const neural_net* brain, grad_buffer* grad, int T, const double* inputs, const double* h0, const double* d_output,
             const double* value_target, double value_coef, double grad_clip){
    if(T <= 0) return;
    const nn_layout* L = &brain->L;
    int I = L->input, H = L->hidden, LY = L->layers, M = L->memory, O = L->output;
    int stride = step_stride(L);
    neural_net g_wrap = { .p = grad->g, .L = *L };
    const neural_net* g = &g_wrap;

    double* acts = nn_scratch(0, (size_t)T * (size_t)stride);
    for(int t = 0; t < T; t++){
        const double* h_prev = t == 0 ? h0 : acts + (size_t)(t - 1) * (size_t)stride + LY * H + 4 * M;
        step_forward(brain, inputs + (size_t)t * (size_t)I, h_prev, acts + (size_t)t * (size_t)stride);
    }

    // Deltas: dh_next[M] | dh[M] | dh_prev[M] | da[3M] | dun[M] | enc_delta[LY*H] | pre[H]
    double* work = nn_scratch(1, (size_t)(8 * M + LY * H + H));
    double* dh_next = work;
    double* dh = dh_next + M;
    double* dh_prev = dh + M;
    double* da = dh_prev + M;
    double* dun = da + 3 * M;
    double* enc_delta = dun + M;
    double* pre = enc_delta + LY * H;
    double out_delta[NN_NET_OUTPUT];
    memset(dh_next, 0, sizeof(double) * (size_t)M);

    for(int t = T - 1; t >= 0; t--){
        const double* act = acts + (size_t)t * (size_t)stride;
        const double* enc = act;
        const double* z = enc + LY * H;
        const double* r = z + M;
        const double* n = r + M;
        const double* un = n + M;
        const double* h = un + M;
        const double* out = h + M;
        const double* h_prev = t == 0 ? h0 : acts + (size_t)(t - 1) * (size_t)stride + LY * H + 4 * M;
        const double* x = enc + (LY - 1) * H;
        const double* input = inputs + (size_t)t * (size_t)I;

        memcpy(dh, dh_next, sizeof(double) * (size_t)M);
        for(int o = 0; o < O; o++){
            if(o == NN_VALUE){
                // Critic: Regression auf das Ziel (Loss value_coef/2 * (V - Ziel)^2), mit dem aktuellen V.
                out_delta[o] = value_target != NULL ? clamp(value_coef * (out[o] - value_target[t]), -grad_clip, grad_clip) : 0.0;
            } else {
                out_delta[o] = clamp(d_output[(size_t)t * (size_t)O + o], -grad_clip, grad_clip) * (1.0 - out[o] * out[o]);
            }
            NN_B_OUT(L, g, o) += out_delta[o];
            add_scaled(&NN_W_OUT(L, g, o, 0), h, out_delta[o], M);
            add_scaled(dh, &NN_W_OUT(L, brain, o, 0), out_delta[o], M);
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
        double* dx = enc_delta + (LY - 1) * H;
        memset(dx, 0, sizeof(double) * (size_t)H);
        for(int gate = 0; gate < 3; gate++){
            for(int m = 0; m < M; m++){
                double d = da[gate * M + m];
                double du = gate == NN_GATE_N ? dun[m] : d;
                NN_GRU_B(L, g, gate, m) += d;
                add_scaled(&NN_GRU_W(L, g, gate, m, 0), x, d, H);
                add_scaled(dx, &NN_GRU_W(L, brain, gate, m, 0), d, H);
                add_scaled(&NN_GRU_U(L, g, gate, m, 0), h_prev, du, M);
                add_scaled(dh_prev, &NN_GRU_U(L, brain, gate, m, 0), du, M);
            }
        }

        // Residualer Encoder: x_l = x_(l-1) + a_l, a_l = tanh(W x_(l-1) + b) = x_l - x_(l-1).
        for(int l = LY - 1; l >= 1; l--){
            const double* below = enc + (l - 1) * H;
            const double* here = enc + l * H;
            double* delta = enc_delta + l * H;
            double* delta_below = enc_delta + (l - 1) * H;
            memcpy(delta_below, delta, sizeof(double) * (size_t)H);   // Identitaets-Pfad
            for(int k = 0; k < H; k++){
                double a = here[k] - below[k];
                pre[k] = delta[k] * (1.0 - a * a);
            }
            for(int k = 0; k < H; k++){
                NN_B_H(L, g, l, k) += pre[k];
                add_scaled(&NN_W_H(L, g, l - 1, k, 0), below, pre[k], H);
                add_scaled(delta_below, &NN_W_H(L, brain, l - 1, k, 0), pre[k], H);
            }
        }
        for(int k = 0; k < H; k++){
            double d = enc_delta[k] * (1.0 - enc[k] * enc[k]);
            NN_B_H(L, g, 0, k) += d;
            add_scaled(&NN_W_IN(L, g, k, 0), input, d, I);
        }
        memcpy(dh_next, dh_prev, sizeof(double) * (size_t)M);
    }
    grad->count += T;
}

// ===== Formaenderung (Net2Net) =====

// Flache Indizes eines Layouts ohne Netz (fuer die Abbildung neu -> alt).
static inline int ix_w_in(const nn_layout* L, int h, int i){ return h * L->input + i; }
static inline int ix_w_h(const nn_layout* L, int l, int h, int prev){ return L->off_w_h + (l * L->hidden + h) * L->hidden + prev; }
static inline int ix_b_h(const nn_layout* L, int l, int h){ return L->off_b_h + l * L->hidden + h; }
static inline int ix_gru_w(const nn_layout* L, int g, int m, int k){ return L->off_gru_w + (g * L->memory + m) * L->hidden + k; }
static inline int ix_gru_u(const nn_layout* L, int g, int m, int k){ return L->off_gru_u + (g * L->memory + m) * L->memory + k; }
static inline int ix_gru_b(const nn_layout* L, int g, int m){ return L->off_gru_b + g * L->memory + m; }
static inline int ix_w_out(const nn_layout* L, int o, int m){ return L->off_w_out + o * L->memory + m; }
static inline int ix_b_out(const nn_layout* L, int o){ return L->off_b_out + o; }

// Einheiten-Abbildung neu -> alt. Wachsen: src[u] = sich selbst bzw. zufaellige alte Einheit; die ausgehenden
// Anteile (frac) einer Gruppe aus Original + Kopien summieren zu 1, sind aber zufaellig verschieden.
// Schrumpfen: es bleiben die new_n Einheiten mit der groessten importance (Reihenfolge bleibt), frac = 1.
static void map_units(int old_n, int new_n, const double* importance, int* src, double* frac){
    if(new_n < old_n){
        bool* drop = calloc((size_t)old_n, sizeof(bool));
        for(int k = 0; k < old_n - new_n; k++){
            int weakest = -1;
            for(int u = 0; u < old_n; u++){
                if(!drop[u] && (weakest < 0 || importance[u] < importance[weakest])) weakest = u;
            }
            drop[weakest] = true;
        }
        int next = 0;
        for(int u = 0; u < old_n; u++){
            if(drop[u]) continue;
            src[next] = u;
            frac[next] = 1.0;
            next++;
        }
        free(drop);
        return;
    }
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

typedef struct reshape_target{
    double* p;
    double* m;
    double* v;
    const double* old_p;
    const double* old_m;
    const double* old_v;
} reshape_target;

static inline void reshape_set(reshape_target* t, int dst, int src, double scale){
    t->p[dst] = t->old_p[src] * scale;
    if(t->m != NULL){
        t->m[dst] = t->old_m[src] * scale;
        t->v[dst] = t->old_v[src] * scale * scale;
    }
}

void nn_reshape(neural_net* net, adam_state* adam, int hidden, int layers, int memory){
    const nn_layout from = net->L;
    nn_layout to = nn_make_layout(from.input, hidden, layers, memory);
    to.output = from.output;
    nn_update_layout(&to);
    int H0 = from.hidden, H1 = to.hidden, L0 = from.layers, L1 = to.layers, M0 = from.memory, M1 = to.memory;
    if(H1 == H0 && L1 == L0 && M1 == M0) return;
    const double* p = net->p;

    // Wichtigkeit = Summe der Betraege der ausgehenden Gewichte (fuer das Schrumpfen).
    double* imp_h = calloc((size_t)H0, sizeof(double));
    double* imp_m = calloc((size_t)M0, sizeof(double));
    double* imp_l = calloc((size_t)L0, sizeof(double));
    for(int l = 0; l < L0 - 1; l++){
        for(int k = 0; k < H0; k++){
            for(int prev = 0; prev < H0; prev++){
                double w = fabs(p[ix_w_h(&from, l, k, prev)]);
                imp_h[prev] += w;
                imp_l[l + 1] += w;
            }
            imp_l[l + 1] += fabs(p[ix_b_h(&from, l + 1, k)]);
        }
    }
    for(int g = 0; g < 3; g++){
        for(int m = 0; m < M0; m++){
            for(int k = 0; k < H0; k++) imp_h[k] += fabs(p[ix_gru_w(&from, g, m, k)]);
            for(int k = 0; k < M0; k++) imp_m[k] += fabs(p[ix_gru_u(&from, g, m, k)]);
        }
    }
    for(int o = 0; o < from.output; o++){
        for(int m = 0; m < M0; m++) imp_m[m] += fabs(p[ix_w_out(&from, o, m)]);
    }

    int* src_h = malloc(sizeof(int) * (size_t)H1);
    double* frac_h = malloc(sizeof(double) * (size_t)H1);
    int* src_m = malloc(sizeof(int) * (size_t)M1);
    double* frac_m = malloc(sizeof(double) * (size_t)M1);
    int* src_l = malloc(sizeof(int) * (size_t)L1);
    // Eine Abbildung fuer alle Encoder-Schichten: durch die Residual-Pfade ist Einheit k in jeder Schicht
    // dieselbe "Spur", Kopien muessen in allen Schichten dieselbe Quelle haben.
    map_units(H0, H1, imp_h, src_h, frac_h);
    map_units(M0, M1, imp_m, src_m, frac_m);
    // Schichten: 0 bleibt immer. Tiefer: neue Identitaets-Schichten (-1) hinten. Flacher: die residualen
    // Schichten mit den kleinsten Gewichten fallen weg.
    src_l[0] = 0;
    if(L1 >= L0){
        for(int l = 1; l < L1; l++) src_l[l] = l < L0 ? l : -1;
    } else {
        bool* drop = calloc((size_t)L0, sizeof(bool));
        for(int k = 0; k < L0 - L1; k++){
            int weakest = -1;
            for(int l = 1; l < L0; l++){
                if(!drop[l] && (weakest < 0 || imp_l[l] < imp_l[weakest])) weakest = l;
            }
            drop[weakest] = true;
        }
        int next = 1;
        for(int l = 1; l < L0; l++){
            if(!drop[l]) src_l[next++] = l;
        }
        free(drop);
    }

    reshape_target t = {0};
    t.old_p = net->p;
    t.p = calloc((size_t)to.param_count, sizeof(double));
    if(adam != NULL && adam->m != NULL && adam->size == from.param_count){
        t.old_m = adam->m;
        t.old_v = adam->v;
        t.m = calloc((size_t)to.param_count, sizeof(double));
        t.v = calloc((size_t)to.param_count, sizeof(double));
    }

    // Neue Verbindung (Ziel u <- Quelle s) = alte Verbindung (src(u) <- src(s)) x Anteil der Quelle.
    for(int h = 0; h < H1; h++){
        for(int i = 0; i < to.input; i++) reshape_set(&t, ix_w_in(&to, h, i), ix_w_in(&from, src_h[h], i), 1.0);
        reshape_set(&t, ix_b_h(&to, 0, h), ix_b_h(&from, 0, src_h[h]), 1.0);
    }
    for(int l = 1; l < L1; l++){
        int ol = src_l[l];
        if(ol < 0) continue;   // neue Identitaets-Schicht: W = 0, b = 0
        for(int h = 0; h < H1; h++){
            for(int prev = 0; prev < H1; prev++){
                reshape_set(&t, ix_w_h(&to, l - 1, h, prev), ix_w_h(&from, ol - 1, src_h[h], src_h[prev]), frac_h[prev]);
            }
            reshape_set(&t, ix_b_h(&to, l, h), ix_b_h(&from, ol, src_h[h]), 1.0);
        }
    }
    for(int g = 0; g < 3; g++){
        for(int m = 0; m < M1; m++){
            for(int k = 0; k < H1; k++) reshape_set(&t, ix_gru_w(&to, g, m, k), ix_gru_w(&from, g, src_m[m], src_h[k]), frac_h[k]);
            for(int k = 0; k < M1; k++) reshape_set(&t, ix_gru_u(&to, g, m, k), ix_gru_u(&from, g, src_m[m], src_m[k]), frac_m[k]);
            reshape_set(&t, ix_gru_b(&to, g, m), ix_gru_b(&from, g, src_m[m]), 1.0);
        }
    }
    for(int o = 0; o < to.output; o++){
        for(int m = 0; m < M1; m++) reshape_set(&t, ix_w_out(&to, o, m), ix_w_out(&from, o, src_m[m]), frac_m[m]);
        reshape_set(&t, ix_b_out(&to, o), ix_b_out(&from, o), 1.0);
    }

    free(net->p);
    net->p = t.p;
    net->L = to;
    if(adam != NULL){
        long long steps = adam->t;
        free(adam->m);
        free(adam->v);
        free(adam->g);
        adam->m = t.m != NULL ? t.m : calloc((size_t)to.param_count, sizeof(double));
        adam->v = t.v != NULL ? t.v : calloc((size_t)to.param_count, sizeof(double));
        adam->g = calloc((size_t)to.param_count, sizeof(double));
        adam->size = to.param_count;
        adam->batch_count = 0;
        adam->t = t.m != NULL ? steps : 0;
    }
    free(imp_h);
    free(imp_m);
    free(imp_l);
    free(src_h);
    free(frac_h);
    free(src_m);
    free(frac_m);
    free(src_l);
}
