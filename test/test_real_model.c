/**
 * test_real_model.c — LightNet 端到端真实模型推理测试
 *
 * 模型：test_model.ln（Conv+ReLU+MaxPool+Reshape+Gemm+Softmax）
 * 输入：[1,3,32,32] float32
 * 输出：[1,10] float32
 *
 * 编译（PC）：
 *   gcc -std=c99 -Wall -Iinclude -Ikernels/cpu \
 *       test/test_real_model.c src/ln_runtime.c src/ln_memory.c \
 *       kernels/cpu/*.c -o build/test_real_model.exe -lm
 *
 * 运行：
 *   cd build && ./test_real_model.exe test_model.ln
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ln_types.h"
#include "ln_runtime.h"
#include "ln_kernels.h"

/* 从文件读取全部内容 */
static uint8_t* read_file(const char* path, size_t* out_size) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t* buf = (uint8_t*)malloc(sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, sz, f) != sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_size = sz;
    return buf;
}

int main(int argc, char** argv) {
    const char* model_path = (argc > 1) ? argv[1] : "build/test_model.ln";
    int verbose = (argc > 2);

    /* 1. 加载模型 */
    printf("=== LightNet Real Model Test ===\n\n");
    printf("[1] Loading model: %s\n", model_path);

    size_t model_size = 0;
    uint8_t* model_data = read_file(model_path, &model_size);
    if (!model_data) {
        printf("FAIL: cannot read model file\n");
        return 1;
    }
    printf("    model size: %zu bytes\n", model_size);

    /* 2. 初始化引擎 */
    printf("[2] Initializing engine...\n");
    ln_engine_t eng;
    ln_status_t st = ln_engine_init(&eng, model_data, model_size);
    if (st != LN_OK) {
        printf("FAIL: ln_engine_init returned %d\n", st);
        free(model_data);
        return 1;
    }
    printf("    steps=%d  tensors=%d  inputs=%d  outputs=%d\n",
           eng.num_steps, eng.num_tensors,
           eng.num_inputs, eng.num_outputs);

    /* 3. 注册 kernel */
    printf("[3] Registering kernels...\n");
    ln_register_all_cpu_kernels(&eng);

    /* 3.5. 分配 runtime 结构体（prepare 需要） */
    ln_tensor_runtime_t* runtime_arr = (ln_tensor_runtime_t*)calloc(
        eng.num_tensors, sizeof(ln_tensor_runtime_t));
    if (!runtime_arr) { printf("FAIL: cannot alloc runtime\n"); free(model_data); return 1; }
    eng.runtime = runtime_arr;
    printf("    runtime: %zu bytes\n", eng.num_tensors * sizeof(ln_tensor_runtime_t));

    /* 4. 分配 arena（1MB，足够覆盖最坏情况） */
    #define ARENA_SIZE (1024 * 1024)
    uint8_t* arena = (uint8_t*)calloc(1, ARENA_SIZE);
    printf("[4] Allocating arena: %d bytes\n", ARENA_SIZE);
    if (!arena) { printf("FAIL: cannot allocate arena\n"); free(model_data); return 1; }

    /* 5. 绑定 arena（void 函数） */
    ln_engine_set_arena(&eng, 0, DEVICE_CPU, arena, ARENA_SIZE);
    printf("[5] Arena bound: %d bytes at %p\n", ARENA_SIZE, (void*)arena);

    /* 6. 准备引擎 */
    printf("[6] Preparing engine...\n");
    st = ln_engine_prepare(&eng);
    if (st != LN_OK) {
        printf("FAIL: ln_engine_prepare returned %d\n", st);
        free(arena); free(model_data);
        return 1;
    }
    printf("    plan OK\n");

    /* 7. 打印张量分配 */
    if (verbose) {
        printf("\n  --- Tensor layout ---\n");
        for (int i = 0; i < eng.num_tensors; i++) {
            const ln_tensor_desc_t* d = &eng.tensor_descs[i];
            void* ptr = ln_get_tensor(&eng, i);
            printf("  tensor[%2d]: shape=[%d,%d,%d,%d]  bytes=%5u  ptr=%p  const=%d\n",
                   i, d->shape[0], d->shape[1], d->shape[2], d->shape[3],
                   d->required_bytes, ptr, d->is_constant);
        }
    }

    /* 8. 准备输入数据 */
    printf("[7] Feeding input...\n");
    float* input = (float*)ln_get_input(&eng, 0);
    if (!input) { printf("FAIL: cannot get input ptr\n"); free(arena); free(model_data); return 1; }

    const ln_tensor_desc_t* in_desc = &eng.tensor_descs[eng.input_ids[0]];
    int32_t in_shape[4];
    memcpy(in_shape, in_desc->shape, sizeof(in_shape));
    int in_nelem = in_shape[0] * in_shape[1] * in_shape[2] * in_shape[3];
    printf("    input shape: [%d,%d,%d,%d] = %d elements\n",
           in_shape[0], in_shape[1], in_shape[2], in_shape[3], in_nelem);

    /* 填递增数据便于验证 */
    for (int i = 0; i < in_nelem; i++) {
        input[i] = 0.5f;  /* 统一输入，观察输出分布 */
    }

    /* 9. 推理 */
    printf("[7] Running inference...\n");
    st = ln_engine_run(&eng);
    if (st != LN_OK) {
        printf("FAIL: ln_engine_run returned %d\n", st);
        free(arena); free(model_data);
        return 1;
    }
    printf("    inference OK\n");

    /* 10. 读取输出 */
    printf("[8] Reading output...\n");
    float* output = (float*)ln_get_output(&eng, 0);
    if (!output) { printf("FAIL: cannot get output ptr\n"); free(arena); free(model_data); return 1; }

    const ln_tensor_desc_t* out_desc = &eng.tensor_descs[eng.output_ids[0]];
    int32_t out_shape[4];
    memcpy(out_shape, out_desc->shape, sizeof(out_shape));
    int out_nelem = out_shape[0] * out_shape[1];
    printf("    output shape: [%d,%d] = %d classes\n",
           out_shape[0], out_shape[1], out_nelem);

    /* 找 top class */
    int top_class = 0;
    float top_score = output[0];
    float sum_exp = 0.0f;
    for (int i = 0; i < out_nelem; i++) {
        if (output[i] > top_score) { top_score = output[i]; top_class = i; }
        sum_exp += expf(output[i]);
    }

    printf("\n=== Results ===\n");
    for (int i = 0; i < out_nelem; i++) {
        float prob = expf(output[i]) / sum_exp;
        printf("  class %d: logit=%.4f  prob=%.4f%s\n",
               i, output[i], prob,
               (i == top_class) ? " ★" : "");
    }
    printf("  → Predicted class: %d (prob=%.4f)\n", top_class,
           expf(output[top_class]) / sum_exp);

    /* 11. 清理 */
    printf("\n[9] Cleanup...\n");
    ln_engine_done(&eng);
    free(runtime_arr);
    free(arena);
    free(model_data);

    printf("\n=== Test PASSED ===\n");
    return 0;
}
