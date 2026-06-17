/**
 * test_int8_compare.c — 对比 float32 vs INT8（roundtrip）模型输出
 *
 * 流程：
 *   1. 生成 float32 .ln + INT8（roundtrip） .ln
 *   2. 分别加载推理
 *   3. 对比输出差异
 *
 * 编译：
 *   gcc -std=c99 -Wall -Iinclude -Ikernels/cpu \
 *       test/test_int8_compare.c src/ln_runtime.c src/ln_memory.c \
 *       kernels/cpu/*.c -o build/test_int8_compare.exe -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ln_types.h"
#include "ln_runtime.h"
#include "ln_kernels.h"

static uint8_t* read_file(const char* path, size_t* out_size) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t* buf = (uint8_t*)malloc(sz);
    if (!buf || fread(buf, 1, sz, f) != sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_size = sz;
    return buf;
}

static int run_inference(const char* model_path, float* output, int out_nelem) {
    size_t sz;
    uint8_t* data = read_file(model_path, &sz);
    if (!data) return -1;

    ln_engine_t* eng = (ln_engine_t*)calloc(1, sizeof(ln_engine_t));
    if (!eng) { free(data); return -1; }

    ln_tensor_runtime_t* runtime_buf = (ln_tensor_runtime_t*)calloc(64, sizeof(ln_tensor_runtime_t));
    if (!runtime_buf) { free(eng); free(data); return -1; }

    ln_status_t st = ln_engine_init(eng, data, (uint32_t)sz);
    if (st != LN_OK) { free(runtime_buf); free(eng); free(data); return st; }

    eng->runtime = runtime_buf;

    ln_register_all_cpu_kernels(eng);

    #define INFER_ARENA (1024*1024)
    uint8_t* arena = (uint8_t*)calloc(1, INFER_ARENA);
    if (!arena) { free(runtime_buf); free(eng); free(data); return -1; }
    ln_engine_set_arena(eng, 0, DEVICE_CPU, arena, INFER_ARENA);

    st = ln_engine_prepare(eng);
    if (st != LN_OK) { free(arena); free(runtime_buf); free(eng); free(data); return st; }

    float* input = (float*)ln_get_input(eng, 0);
    if (input) {
        int n = eng->tensor_descs[eng->input_ids[0]].shape[0]
              * eng->tensor_descs[eng->input_ids[0]].shape[1]
              * eng->tensor_descs[eng->input_ids[0]].shape[2]
              * eng->tensor_descs[eng->input_ids[0]].shape[3];
        for (int i = 0; i < n; i++) input[i] = (float)((i % 256) - 128) / 128.0f;
    }

    st = ln_engine_run(eng);
    if (st != LN_OK) { free(arena); free(runtime_buf); free(eng); free(data); return st; }

    float* out = (float*)ln_get_output(eng, 0);
    if (out) {
        int n = eng->tensor_descs[eng->output_ids[0]].shape[0]
              * eng->tensor_descs[eng->output_ids[0]].shape[1];
        if (n > out_nelem) n = out_nelem;
        memcpy(output, out, n * sizeof(float));
    }

    ln_engine_done(eng);
    free(arena);
    free(runtime_buf);
    free(eng);
    free(data);
    return LN_OK;
}

int main(int argc, char** argv) {
    const char* float_model = (argc > 1) ? argv[1] : "build/demo_model.ln";
    const char* int8_model  = (argc > 2) ? argv[2] : "build/demo_model_int8.ln";

    printf("=== INT8 Quantization Comparison ===\n\n");

    /* Run float32 model */
    float float_out[16], int8_out[16];
    memset(float_out, 0, sizeof(float_out));
    memset(int8_out, 0, sizeof(int8_out));

    printf("[1] Running float32 model: %s\n", float_model);
    int ret = run_inference(float_model, float_out, 16);
    if (ret != LN_OK) { printf("  FAIL: err=%d\n", ret); return 1; }
    printf("  OK\n");

    /* Run INT8 (roundtrip) model */
    printf("[2] Running INT8 model: %s\n", int8_model);
    ret = run_inference(int8_model, int8_out, 16);
    if (ret != LN_OK) { printf("  FAIL: err=%d\n", ret); return 1; }
    printf("  OK\n");

    /* Compare */
    printf("\n[3] Comparison:\n");
    printf("  %-8s %12s %12s %12s %12s\n", "Class", "Float32", "INT8(rtt)", "Diff", "RelErr%");
    float max_err = 0, max_rel = 0;
    for (int i = 0; i < 5; i++) {
        float diff = fabsf(float_out[i] - int8_out[i]);
        float rel = float_out[i] != 0 ? diff / fabsf(float_out[i]) * 100 : 0;
        if (diff > max_err) max_err = diff;
        if (rel > max_rel) max_rel = rel;
        printf("  %-8d %12.6f %12.6f %12.6f %11.2f%%\n",
               i, float_out[i], int8_out[i], diff, rel);
    }
    printf("\n  Max absolute error: %.6f\n", max_err);
    printf("  Max relative error: %.2f%%\n", max_rel);

    /* Cosine similarity */
    float dot = 0, norm_a = 0, norm_b = 0;
    for (int i = 0; i < 5; i++) {
        dot += float_out[i] * int8_out[i];
        norm_a += float_out[i] * float_out[i];
        norm_b += int8_out[i] * int8_out[i];
    }
    float cos_sim = dot / (sqrtf(norm_a) * sqrtf(norm_b) + 1e-8f);
    printf("  Cosine similarity: %.6f\n", cos_sim);

    int exact = (cos_sim > 0.999f);
    printf("\n=== %s ===\n", exact ? "PASS (cos_sim > 0.999)" : "WARN (cos_sim <= 0.999)");
    return exact ? 0 : 1;
}
