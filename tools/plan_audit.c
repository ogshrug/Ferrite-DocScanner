/*
 * tools/plan_audit.c — what the memory planner plans, and what a run then touches.
 *
 *   plan_audit <model.onnx> <report.json> [placement.txt [io_prefix]]
 *
 * Loads a model as the runtime does (importer, load-time fusion, shape inference),
 * plans it with fe_plan_memory, and writes to report.json:
 *
 *   steps, tensors   the executed graph, so lifetimes and sizes can be recomputed
 *                    independently of the planner
 *   sets.excluded    the plan the runtime uses: the graph input stays in the caller's
 *                    buffer and has no lifetime
 *   sets.included    the same planner on the same graph with an INPUT node in front, which
 *                    gives the graph input a lifetime. Every step moves up by one. Only
 *                    planned, never run: the runtime has no such mode
 *   runs             one entry per placement executed; empty without placement.txt
 *
 * With placement.txt ("total", then one offset per sets.excluded buffer, as tflm_plan
 * prints) it runs the model at the planner's offsets and then at those, each time in a
 * buffer of exactly the size the placement needs. io_prefix also saves the input and the
 * output of the last run, as raw float32, in <io_prefix>.in.f32 and <io_prefix>.out.f32.
 *
 * What a run reports, and what each number is worth:
 *
 *   arena_peak       the arena's high-water mark. fe_plan_apply reserves the whole planned
 *                    region before the first kernel runs, so this equals the plan by
 *                    construction. It is not evidence that the plan was needed or obeyed
 *   data_written     distinct bytes of the planned region the kernels stored to, found by
 *                    running over two different fill patterns: a stored byte can equal at
 *                    most one of them
 *   highest_written  one past the last such byte
 *   reads            reads of planned activations, counting the final copy of the output.
 *                    The caller's input and the weights live elsewhere and are not checked
 *   reads_reused     reads whose storage another tensor's output had been given, before the
 *                    step or by the step itself. Depends only on the addresses the runtime
 *                    bound, not on the data, so no lucky value can hide it
 *   reads_changed    reads whose bytes differ, before or after the step, from when the
 *                    tensor was produced (by hash). Catches stray writes too, but misses a
 *                    reuse that stores the same bytes, e.g. Relu over values already >= 0
 *   output_identical the output matches an ordinary run bit for bit. The weakest of the
 *                    three: an elementwise kernel can overwrite its own input harmlessly
 *   guard_ok         nothing was stored in the 4 KiB after the buffer
 *   heap_calls       malloc/calloc/realloc calls during the run, counted by wrapping the
 *                    allocator at link time (-Wl,--wrap). Stack use is not measured
 *
 * One thread. Drives tools/plan_compare.py; results in docs/memory-planning.md.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/tensor.h"
#include "../core/allocator.h"
#include "../graph/graph.h"
#include "../planner/memory_planner.h"
#include "../runtime/engine.h"
#include "../importer/onnx.h"
#include "../ops/ops.h"
#include "../simd/backend.h"

#define WEIGHT_BUF_SIZE ((size_t)160 << 20)
#define GUARD_BYTES     4096
#define GUARD_FILL      0xC3

/* ---- heap calls during a run ---- */

void *__real_malloc(size_t n);
void *__real_calloc(size_t n, size_t size);
void *__real_realloc(void *p, size_t n);

static int    g_track;
static size_t g_calls;

void *__wrap_malloc(size_t n) { g_calls += (size_t)g_track; return __real_malloc(n); }
void *__wrap_calloc(size_t n, size_t size) {
    g_calls += (size_t)g_track;
    return __real_calloc(n, size);
}
void *__wrap_realloc(void *p, size_t n) {
    g_calls += (size_t)g_track;
    return __real_realloc(p, n);
}

/* ---- helpers ---- */

static void die(const char *what) {
    fprintf(stderr, "plan_audit: %s\n", what);
    exit(1);
}

/* Never freed: the tool allocates a handful of buffers and exits. */
static unsigned char *alloc64(size_t n) {
    unsigned char *p = malloc(n + 64);
    if (!p) die("out of memory");
    return (unsigned char *)(((uintptr_t)p + 63) & ~(uintptr_t)63);
}

static void json_string(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', f);
        fputc((unsigned char)*s < 0x20 ? ' ' : *s, f);
    }
    fputc('"', f);
}

static void json_ints(FILE *f, const char *key, const int *v, int n) {
    fprintf(f, "\"%s\": [", key);
    for (int i = 0; i < n; i++) fprintf(f, "%s%d", i ? ", " : "", v[i]);
    fprintf(f, "]");
}

static void json_graph(FILE *f, const FeGraph *g) {
    fprintf(f, " \"tensors\": [\n");
    for (int i = 0; i < g->n_tensors; i++) {
        const FeTensorEntry *e = &g->tensors[i];
        fprintf(f, "  {\"name\": ");
        json_string(f, e->name);
        fprintf(f, ", \"weight\": %s, \"float32\": %s, \"elem_bytes\": %zu, ",
                e->is_weight ? "true" : "false",
                e->dtype == DTYPE_FLOAT32 ? "true" : "false", fe_dtype_size(e->dtype));
        json_ints(f, "shape", e->shape, e->ndim);
        fprintf(f, "}%s\n", i + 1 < g->n_tensors ? "," : "");
    }
    fprintf(f, " ],\n \"steps\": [\n");
    for (int s = 0; s < g->n_nodes; s++) {
        const FeNode *n = &g->nodes[g->topo_order[s]];
        fprintf(f, "  {\"node\": ");
        json_string(f, n->name);
        fprintf(f, ", ");
        json_ints(f, "in", n->inputs, n->n_inputs);
        fprintf(f, ", ");
        json_ints(f, "out", n->outputs, n->n_outputs);
        fprintf(f, "}%s\n", s + 1 < g->n_nodes ? "," : "");
    }
    fprintf(f, " ],\n");
}

static void json_plan(FILE *f, const char *key, const FePlan *p, const char *end) {
    fprintf(f, "  \"%s\": {\"total\": %zu, \"buffers\": [\n", key, p->total_activation_bytes);
    for (int i = 0; i < p->n_lifetimes; i++) {
        const FeTensorLifetime *l = &p->lifetimes[i];
        fprintf(f, "   {\"tensor\": %d, \"bytes\": %d, \"first\": %d, \"last\": %d, "
                   "\"offset\": %zu}%s\n", l->tensor_idx, l->size_bytes, l->first_use,
                l->last_use, p->offsets[l->tensor_idx], i + 1 < p->n_lifetimes ? "," : "");
    }
    fprintf(f, "  ]}%s\n", end);
}

/* Plans a copy of the graph that starts with an INPUT node producing the graph input. The
 * order is edited directly rather than re-sorted, so every other node keeps its place. */
static void plan_with_input(const FeGraph *g, int in_tidx, FePlan *plan) {
    if (g->n_nodes >= FE_MAX_NODES) die("no room for an INPUT node");
    FeGraph *c = malloc(sizeof *c);
    if (!c) die("out of memory");
    memcpy(c, g, sizeof *c);
    FeNode *n = &c->nodes[c->n_nodes];
    memset(n, 0, sizeof *n);
    n->op = FE_OP_INPUT;
    n->outputs[0] = in_tidx;
    n->n_outputs = 1;
    memmove(c->topo_order + 1, c->topo_order, sizeof(int) * (size_t)c->n_nodes);
    c->topo_order[0] = c->n_nodes++;
    if (fe_plan_memory(c, plan) != FE_OK) die("planning with the input failed");
    free(c);
}

static uint64_t tensor_hash(const FeTensor *t) {
    const unsigned char *p = (const unsigned char *)t->data;
    uint64_t h = 1469598103934665603u, w;
    size_t i = 0;
    for (; i + 8 <= t->nbytes; i += 8) {
        memcpy(&w, p + i, 8);
        h = (h ^ w) * 1099511628211u;
        h ^= h >> 32;
    }
    for (; i < t->nbytes; i++) h = (h ^ p[i]) * 1099511628211u;
    return h;
}

typedef struct { size_t total, reused, changed; } ReadCheck;

/* Which tensor's output was last given each 64-byte granule of the data region. */
static int   *g_owner;
static size_t g_base;

static void claim(const FeTensor *t, int tidx) {
    size_t a = ((size_t)t->data - g_base) / FERRITE_PLANNER_ALIGN;
    size_t n = (t->nbytes + FERRITE_PLANNER_ALIGN - 1) / FERRITE_PLANNER_ALIGN;
    for (size_t i = 0; i < n; i++) g_owner[a + i] = tidx;
}

static int owns(const FeTensor *t, int tidx) {
    size_t a = ((size_t)t->data - g_base) / FERRITE_PLANNER_ALIGN;
    size_t n = (t->nbytes + FERRITE_PLANNER_ALIGN - 1) / FERRITE_PLANNER_ALIGN;
    for (size_t i = 0; i < n; i++)
        if (g_owner[a + i] != tidx) return 0;
    return 1;
}

/* Walks the resolved steps once more at the offsets fe_runtime_run has just bound, checking
 * that every activation survives until its last reader has finished. */
static ReadCheck check_reads(FeRuntime *rt, int out_tidx) {
    static uint64_t hash[FE_MAX_TENSORS];
    static char produced[FE_MAX_TENSORS];
    FeGraph *g = rt->graph;
    const FePlan *p = &rt->exec.plan;
    ReadCheck c = { 0, 0, 0 };
    memset(produced, 0, sizeof produced);
    g_base = (size_t)rt->activation_arena.base;
    g_owner = malloc((p->total_activation_bytes / FERRITE_PLANNER_ALIGN + 1) * sizeof(int));
    if (!g_owner) die("out of memory");
    memset(g_owner, 0xFF, (p->total_activation_bytes / FERRITE_PLANNER_ALIGN + 1) * sizeof(int));
    for (int i = 0; i < p->n_lifetimes; i++) {
        int t = p->lifetimes[i].tensor_idx;
        if ((size_t)g->tensors[t].tensor->data != g_base + p->offsets[t])
            die("the runtime did not bind the placement's offsets");
    }
    for (int s = 0; s < rt->exec.n_steps; s++) {
        FeNode *n = &g->nodes[rt->exec.steps[s].node_index];
        int changed[FE_MAX_NODE_INPUTS] = { 0 }, reused[FE_MAX_NODE_INPUTS] = { 0 };
        for (int i = 0; i < n->n_inputs; i++) {
            int t = n->inputs[i];
            if (!produced[t]) continue;
            changed[i] = tensor_hash(g->tensors[t].tensor) != hash[t];
            reused[i] = !owns(g->tensors[t].tensor, t);
        }
        if (rt->exec.steps[s].fn(rt, n) != FE_OK) die("a step failed");
        for (int o = 0; o < n->n_outputs; o++)
            claim(g->tensors[n->outputs[o]].tensor, n->outputs[o]);
        for (int i = 0; i < n->n_inputs; i++) {
            int t = n->inputs[i];
            if (!produced[t]) continue;             /* a weight or the caller's input */
            c.total++;
            c.changed += changed[i] || tensor_hash(g->tensors[t].tensor) != hash[t];
            c.reused += reused[i] || !owns(g->tensors[t].tensor, t);
        }
        for (int o = 0; o < n->n_outputs; o++) {
            hash[n->outputs[o]] = tensor_hash(g->tensors[n->outputs[o]].tensor);
            produced[n->outputs[o]] = 1;
        }
    }
    c.total++;                                      /* the copy to the caller */
    c.changed += tensor_hash(g->tensors[out_tidx].tensor) != hash[out_tidx];
    c.reused += !owns(g->tensors[out_tidx].tensor, out_tidx);
    free(g_owner);
    return c;
}

/* Runs the model twice at rt->exec.plan's offsets, over two fill patterns. */
static void run_placement(FILE *f, const char *name, FeRuntime *rt, const FeTensor *input,
                          FeTensor *output, const FeTensor *reference, int out_tidx,
                          const char *end) {
    static const unsigned char fill[2] = { 0xA5, 0x5A };
    size_t data = rt->exec.plan.total_activation_bytes;
    size_t headers = (size_t)rt->exec.plan.n_lifetimes * sizeof(FeTensor);
    size_t size = data + headers;       /* exact: the base is aligned, data is a multiple of 64 */
    unsigned char *act = alloc64(size + GUARD_BYTES);
    unsigned char *written = calloc(data, 1);
    if (!written) die("out of memory");

    size_t peak[2], calls[2];
    int guard_ok = 1, same = 1;
    uint64_t builds = rt->exec.n_plan_builds;
    for (int r = 0; r < 2; r++) {
        memset(act, fill[r], size);
        memset(act + size, GUARD_FILL, GUARD_BYTES);
        memset(output->data, fill[r], output->nbytes);
        fe_arena_init(&rt->activation_arena, act, size);
        g_calls = 0;
        g_track = 1;
        FeStatus s = fe_runtime_run(rt, input, output);
        g_track = 0;
        if (s != FE_OK) die("inference failed");
        peak[r] = fe_arena_peak(&rt->activation_arena);
        calls[r] = g_calls;
        for (size_t i = 0; i < data; i++) written[i] |= act[i] != fill[r];
        for (size_t i = 0; i < GUARD_BYTES; i++) guard_ok &= act[size + i] == GUARD_FILL;
        same &= memcmp(output->data, reference->data, output->nbytes) == 0;
    }
    ReadCheck c = check_reads(rt, out_tidx);
    if (rt->exec.n_plan_builds != builds) die("the runtime re-planned; offsets not used");

    size_t count = 0, highest = 0;
    for (size_t i = 0; i < data; i++)
        if (written[i]) { count++; highest = i + 1; }
    fprintf(f, "  {\"placement\": \"%s\", \"data_reserved\": %zu, \"headers\": %zu, "
               "\"arena_peak\": [%zu, %zu], \"data_written\": %zu, \"highest_written\": %zu, "
               "\"heap_calls\": [%zu, %zu], \"reads\": %zu, \"reads_reused\": %zu, "
               "\"reads_changed\": %zu, \"guard_ok\": %s, \"output_identical\": %s}%s\n",
            name, data, headers, peak[0], peak[1], count, highest, calls[0], calls[1],
            c.total, c.reused, c.changed, guard_ok ? "true" : "false", same ? "true" : "false", end);
    free(written);
}

static void save_f32(const char *prefix, const char *suffix, const FeTensor *t) {
    char path[1024];
    if ((size_t)snprintf(path, sizeof path, "%s%s", prefix, suffix) >= sizeof path)
        die("path too long");
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(t->data, 1, t->nbytes, f) != t->nbytes || fclose(f) != 0)
        die("cannot save a tensor");
}

static void load_placement(const char *path, FePlan *p) {
    FILE *f = fopen(path, "r");
    if (!f) die("cannot read the placement");
    size_t total, off;
    if (fscanf(f, "%zu", &total) != 1) die("bad placement");
    for (int i = 0; i < p->n_lifetimes; i++) {
        const FeTensorLifetime *l = &p->lifetimes[i];
        if (fscanf(f, "%zu", &off) != 1) die("placement has too few offsets");
        if (off % FERRITE_PLANNER_ALIGN || off > total || total - off < (size_t)l->size_bytes)
            die("placement offset misaligned or out of range");
        p->offsets[l->tensor_idx] = off;
    }
    if (fscanf(f, "%zu", &off) == 1) die("placement has too many offsets");
    fclose(f);
    p->total_activation_bytes = total;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "usage: plan_audit <model.onnx> <report.json> "
                        "[placement.txt [io_prefix]]\n");
        return 2;
    }
    static const char *const backends[] = { "scalar", "avx2", "neon" };
    fe_set_num_threads(1);

    unsigned char *wbuf = alloc64(WEIGHT_BUF_SIZE);
    static unsigned char unused[64];
    FeGraph *g = malloc(sizeof *g);
    FeRuntime *rt = malloc(sizeof *rt);
    FePlan *with_input = malloc(sizeof *with_input);
    if (!g || !rt || !with_input) die("out of memory");
    FeArena weights;
    fe_arena_init(&weights, wbuf, WEIGHT_BUF_SIZE);
    if (fe_onnx_load(g, &weights, argv[1]) != FE_OK) die("cannot load the model");
    size_t used = weights.offset;
    if (fe_runtime_init(rt, g, wbuf + used, WEIGHT_BUF_SIZE - used, unused, sizeof unused) != FE_OK)
        die("runtime init failed");

    int in_tidx = fe_graph_find_input(g), out_tidx = fe_graph_find_output(g);
    if (in_tidx < 0 || out_tidx < 0) die("no graph input or output");
    FeTensorEntry *ie = &g->tensors[in_tidx];
    if (ie->ndim < 1 || ie->shape[0] < 1) die("the model's input shape must be static");
    FeTensor *input = fe_tensor_alloc(DTYPE_FLOAT32, ie->ndim, ie->shape);
    if (!input) die("out of memory");
    uint32_t seed = 12345u;
    for (int i = 0; i < fe_tensor_numel(input); i++) {      /* fixed noise in [0, 1) */
        seed = seed * 1664525u + 1013904223u;
        ((float *)input->data)[i] = (float)(seed >> 8) / 16777216.0f;
    }

    size_t required = 0;
    if (fe_runtime_required_bytes(rt, input, &required) != FE_OK) die("planning failed");
    plan_with_input(g, in_tidx, with_input);
    FeTensorEntry *oe = &g->tensors[out_tidx];
    FeTensor *output = fe_tensor_alloc(oe->dtype, oe->ndim, oe->shape);
    FeTensor *reference = fe_tensor_alloc(oe->dtype, oe->ndim, oe->shape);
    if (!output || !reference) die("out of memory");

    FILE *f = fopen(argv[2], "w");
    if (!f) die("cannot write the report");
    fprintf(f, "{\n \"align\": %d, \"simd\": \"%s\", \"threads\": %d,\n", FERRITE_PLANNER_ALIGN,
            backends[fe_simd_backend()], fe_get_num_threads());
    fprintf(f, " \"input\": %d, \"output\": %d, \"input_bytes\": %zu, \"output_bytes\": %zu,\n"
               " \"required_bytes\": %zu,\n", in_tidx, out_tidx, input->nbytes, output->nbytes,
            required);
    json_graph(f, g);
    fprintf(f, " \"sets\": {\n");
    json_plan(f, "excluded", &rt->exec.plan, ",");
    json_plan(f, "included", with_input, "");
    fprintf(f, " },\n \"runs\": [\n");

    if (argc > 3) {
        /* An ordinary run first: it caches the plan, so the later runs reuse its offsets. */
        fe_arena_init(&rt->activation_arena, alloc64(required), required);
        if (fe_runtime_run(rt, input, reference) != FE_OK) die("inference failed");
        run_placement(f, "ferrite", rt, input, output, reference, out_tidx, ",");
        load_placement(argv[3], &rt->exec.plan);
        run_placement(f, "given", rt, input, output, reference, out_tidx, "");
    }
    if (argc > 4) {
        save_f32(argv[4], ".in.f32", input);
        save_f32(argv[4], ".out.f32", output);      /* from the run at the given offsets */
    }
    fprintf(f, " ]\n}\n");
    if (fclose(f) != 0) die("cannot write the report");
    return 0;
}
