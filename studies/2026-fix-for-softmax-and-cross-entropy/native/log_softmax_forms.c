/*
 * Four ways to write log-softmax of one row in C, for experiment E14.
 *
 * The program computes, for the rows of the margin sweep of E02, (g/2, -g/2, -g/2) with
 * g = 1, 1.5, ..., 100, the entry of the largest logit with each form, and prints one line per
 * form:
 *
 *     <form> <bits of row 0> <bits of row 1> ...
 *
 * with the float32 bit patterns in hexadecimal. It is compiled several times with different
 * options by the experiment; the source is the same every time.
 *
 * The loops have the shape of a kernel: the row comes from a pointer the compiler cannot see
 * through, the result is written for every entry, and the terms that do not depend on the entry
 * are computed before the loop.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CLASSES 3
#define ROWS 199

static float row_max(const float* x, int n, int* at) {
    float m = x[0];
    *at = 0;
    for (int i = 1; i < n; ++i) if (x[i] > m) { m = x[i]; *at = i; }
    return m;
}

/* x - (max + log(sum of all)): the largest logit is added to the logarithm first. */
__attribute__((noinline))
static void standard_add_first(const float* x, float* out, int n) {
    int at;
    const float m = row_max(x, n, &at);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += expf(x[i] - m);
    const float lse = logf(sum) + m;
    for (int i = 0; i < n; ++i) out[i] = x[i] - lse;
}

/* (x - max) - log(sum of all): the standard form of the paper. */
__attribute__((noinline))
static void standard_shift_first(const float* x, float* out, int n) {
    int at;
    const float m = row_max(x, n, &at);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += expf(x[i] - m);
    const float log_sum = logf(sum);
    for (int i = 0; i < n; ++i) out[i] = (x[i] - m) - log_sum;
}

/* (x - max) - log1p(sum of the others): the fixed form, written as the formula reads. */
__attribute__((noinline))
static void fixed(const float* x, float* out, int n) {
    int at;
    const float m = row_max(x, n, &at);
    float others = 0.0f;
    for (int i = 0; i < n; ++i) if (i != at) others += expf(x[i] - m);
    const float l1p = log1pf(others);
    for (int i = 0; i < n; ++i) out[i] = (x[i] - m) - l1p;
}

/* The fixed form with the largest entry stored by itself, as the kernel of SKaiNET does. */
__attribute__((noinline))
static void fixed_largest_stored(const float* x, float* out, int n) {
    int at;
    const float m = row_max(x, n, &at);
    float others = 0.0f;
    for (int i = 0; i < n; ++i) if (i != at) others += expf(x[i] - m);
    const float l1p = log1pf(others);
    for (int i = 0; i < n; ++i) out[i] = (x[i] - m) - l1p;
    out[at] = -l1p;
}

typedef void (*form_fn)(const float*, float*, int);

int main(void) {
    static const struct { const char* name; form_fn fn; } forms[] = {
        {"standard_add_first", standard_add_first},
        {"standard_shift_first", standard_shift_first},
        {"fixed", fixed},
        {"fixed_largest_stored", fixed_largest_stored},
    };
    /* volatile: the rows are data at run time, not constants the compiler can fold. */
    static volatile float rows[ROWS][CLASSES];
    for (int r = 0; r < ROWS; ++r) {
        const float half = (1.0f + 0.5f * (float) r) / 2.0f;
        rows[r][0] = half; rows[r][1] = -half; rows[r][2] = -half;
    }
    for (size_t f = 0; f < sizeof forms / sizeof forms[0]; ++f) {
        printf("%s", forms[f].name);
        for (int r = 0; r < ROWS; ++r) {
            float x[CLASSES], out[CLASSES];
            for (int k = 0; k < CLASSES; ++k) x[k] = rows[r][k];
            forms[f].fn(x, out, CLASSES);
            uint32_t bits;
            memcpy(&bits, &out[0], sizeof bits);
            printf(" %08x", bits);
        }
        printf("\n");
    }
    return 0;
}
