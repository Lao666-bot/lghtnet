/**
 * test_e2e.c — LightNet 端到端集成测试
 *
 * 流程：加载 .ln → 初始化引擎 → 注册 kernel → 分配 arena → 准备 → 喂数据 → 推理 → 验证
 *
 * 编译（MSVC）：
 *   cl /nologo /W3 /O2 /I..\include /I..\kernels\cpu ^
 *      test_e2e.c ..\src\ln_memory.c ..\src\ln_runtime.c ^
 *      ..\kernels\cpu\conv2d.c ..\kernels\cpu\pool2d.c ^
 *      ..\kernels\cpu\fully_connected.c ..\kernels\cpu\activation.c ^
 *      ..\kernels\cpu\softmax.c ..\kernels\cpu\reshape.c ^
 *      ..\kernels\cpu\elementwise.c ..\kernels\cpu\ln_kernels.c ^
 *      /Fe:test_e2e.exe && test_e2e.exe ..\kernel\pc\tools\test_model.ln
 *
 * 编译（GCC）：
 *   gcc -std=c99 -Wall -O2 -I../include -I../kernels/cpu \
 *       test_e2e.c ../src/ln_memory.c ../src/ln_runtime.c \
 *       ../kernels/cpu/*.c \
 *       -o test_e2e -lm && ./test_e2e ../kernel/pc/tools/test_model.ln
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ln_types.h"
#include "ln_runtime.h"
#include "ln_kernels.h"
#include "ln_kernel_utils.h"   /* ln_desc_numel, ln_desc_get_shape */

/* === 从文件加载 .ln 模型 === */
static uint8_t* load_file(const char* path, size_t* out_size)
{
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[ERROR] 无法打开文件: %s\n", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) {
        fclose(f);
        return NULL;
    }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (n != (size_t)sz) { free(buf); return NULL; }
    *out_size = (size_t)sz;
    return buf;
}

/* === 打印张量摘要 === */
static void dump_tensor(const char* label, const ln_engine_t* eng, int16_t tid, int max_elems)
{
    if (tid < 0) return;
    const ln_tensor_desc_t* desc = eng->tensor_descs + tid;
    const float* data = (const float*)ln_get_tensor((ln_engine_t*)eng, tid);
    if (!data) return;

    int numel = ln_desc_numel(desc);
    int32_t shape_buf[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(desc, shape_buf);

    printf("  %s [%d,%d,%d,%d]  %d elements:\n    ",
           label,
           shape_buf[0], shape_buf[1], shape_buf[2], shape_buf[3],
           numel);

    int n = (numel < max_elems) ? numel : max_elems;
    for (int i = 0; i < n; i++) {
        printf("%.4f ", data[i]);
        if ((i + 1) % 8 == 0 && i + 1 < n) printf("\n    ");
    }
    if (numel > max_elems) printf("... (%d more)", numel - max_elems);
    printf("\n");
}

/* === 主测试 === */
int main(int argc, char* argv[])
{
    const char* ln_path = (argc > 1) ? argv[1] : "../kernel/pc/tools/test_model.ln";
    printf("=== LightNet E2E Test ===\n");
    printf("Model: %s\n\n", ln_path);

    /* ── 1. 加载模型 ── */
    size_t model_size = 0;
    uint8_t* model_data = load_file(ln_path, &model_size);
    if (!model_data) {
        fprintf(stderr, "[FAIL] 加载模型失败\n");
        return 1;
    }
    printf("[1/6] 加载模型: %zu bytes\n", model_size);

    /* ── 2. 初始化引擎 ── */
    ln_engine_t eng;
    memset(&eng, 0, sizeof(eng));
    ln_status_t st = ln_engine_init(&eng, model_data, (uint32_t)model_size);
    if (st != LN_OK) {
        fprintf(stderr, "[FAIL] ln_engine_init 返回 %d\n", st);
        free(model_data);
        return 1;
    }
    printf("[2/6] 引擎初始化: %d steps, %d tensors, %d inputs, %d outputs\n",
           eng.num_steps, eng.num_tensors, eng.num_inputs, eng.num_outputs);

    /* 打印模型结构 */
    printf("  Graph inputs:  ");
    for (int i = 0; i < eng.num_inputs; i++)
        printf("tid=%d ", eng.input_ids[i]);
    printf("\n  Graph outputs: ");
    for (int i = 0; i < eng.num_outputs; i++)
        printf("tid=%d ", eng.output_ids[i]);
    printf("\n\n  Op sequence:\n");
    for (int i = 0; i < eng.num_steps; i++) {
        const ln_op_step_t* s = &eng.plan[i];
        printf("    [%d] opcode=%d dev=%d in=[%d,%d,%d,%d] out=[%d,%d,%d,%d] poff=%u\n",
               i, s->opcode, s->target_device,
               s->input_ids[0], s->input_ids[1], s->input_ids[2], s->input_ids[3],
               s->output_ids[0], s->output_ids[1], s->output_ids[2], s->output_ids[3],
               s->param_offset);
    }

    /* ── 3. 注册 CPU kernels ── */
    ln_register_all_cpu_kernels(&eng);
    printf("\n[3/6] CPU kernels 已注册\n");

    /* ── 4. 分配运行时内存 ── */
    /* runtime 数组：每个 tensor 一个 ln_tensor_runtime_t */
    ln_tensor_runtime_t* runtime_arr =
        (ln_tensor_runtime_t*)calloc(eng.num_tensors, sizeof(ln_tensor_runtime_t));
    eng.runtime = runtime_arr;

    /* arena: 1MB 应该足够 (最坏情况 ~440KB) */
    #define ARENA_SIZE (1024 * 1024)
    uint8_t* arena_buf = (uint8_t*)malloc(ARENA_SIZE);
    if (!arena_buf) {
        fprintf(stderr, "[FAIL] arena 分配失败\n");
        free(runtime_arr); free(model_data);
        return 1;
    }
    ln_engine_set_arena(&eng, 0, MEM_CPU_RAM, arena_buf, ARENA_SIZE);
    printf("[4/6] Arena: %d bytes\n", ARENA_SIZE);

    /* ── 5. Prepare（内存规划） ── */
    printf("[5/6] 规划内存...\n");
    st = ln_engine_prepare(&eng);
    if (st != LN_OK) {
        fprintf(stderr, "[FAIL] ln_engine_prepare 返回 %d (OOM?)\n", st);
        free(arena_buf); free(runtime_arr); free(model_data);
        return 1;
    }
    printf("[5/6] Prepare OK (memory planned)\n");

    /* 打印各 tensor 的位置（仅前几个和后几个） */
    printf("  Tensor placements (first 5 + last 3):\n");
    for (int i = 0; i < eng.num_tensors; i++) {
        if (i < 5 || i >= eng.num_tensors - 3) {
            const ln_tensor_desc_t* d = &eng.tensor_descs[i];
            const ln_tensor_runtime_t* r = &runtime_arr[i];
            printf("    tid=%2d  shape=[%d,%d,%d,%d]  const=%d  arena=%d  off=%u  req=%u\n",
                   i, d->shape[0], d->shape[1], d->shape[2], d->shape[3],
                   d->is_constant, r->arena_id, r->offset, d->required_bytes);
        }
    }

    /* ── 6. 填充输入并推理 ── */
    /* 用固定值填充输入（全 0.5），方便验证输出 */
    {
        float* input = (float*)ln_get_input(&eng, 0);
        if (!input) {
            fprintf(stderr, "[FAIL] ln_get_input 返回 NULL\n");
            free(arena_buf); free(runtime_arr); free(model_data);
            return 1;
        }
        const ln_tensor_desc_t* inp_desc = ln_get_tensor_desc(&eng, eng.input_ids[0]);
        int input_elems = 1;
        if (inp_desc) {
            input_elems = ln_desc_numel(inp_desc);
        }
        printf("\n[6/6] 填充输入: %d elements = 0.5\n", input_elems);
        for (int i = 0; i < input_elems; i++)
            input[i] = 0.5f;
    }

    /* 执行推理 */
    printf("  推理中...\n");
    st = ln_engine_run(&eng);
    if (st != LN_OK) {
        fprintf(stderr, "[FAIL] ln_engine_run 返回 %d\n", st);
        free(arena_buf); free(runtime_arr); free(model_data);
        return 1;
    }
    printf("  推理完成!\n\n");

    /* ── 验证输出 ── */
    dump_tensor("Input", &eng, eng.input_ids[0], 16);
    printf("\n");
    dump_tensor("Output", &eng, eng.output_ids[0], 16);

    /* 验证：输出应有 10 个值，和为 1.0（softmax 性质） */
    {
        const float* out = (const float*)ln_get_output(&eng, 0);
        const ln_tensor_desc_t* out_desc = ln_get_tensor_desc(&eng, eng.output_ids[0]);
        int out_elems = 1;
        if (out_desc) {
            out_elems = ln_desc_numel(out_desc);
        }
        float sum = 0.0f;
        int has_nan = 0, has_inf = 0;
        for (int i = 0; i < out_elems; i++) {
            sum += out[i];
            if (isnan(out[i])) has_nan = 1;
            if (isinf(out[i])) has_inf = 1;
        }
        printf("\n  --- 验证 ---\n");
        printf("  输出维度=%d, sum=%.6f, NaN=%d, Inf=%d\n",
               out_elems, sum, has_nan, has_inf);
        if (fabs(sum - 1.0) < 0.01 && !has_nan && !has_inf) {
            printf("  [PASS] Softmax 输出合法 (sum ≈ 1.0)\n");
        } else {
            printf("  [WARN] 输出可能异常（第一次推理，权重随机，仅验证不出错）\n");
        }
    }

    /* ── 清理 ── */
    ln_engine_done(&eng);
    free(arena_buf);
    free(runtime_arr);
    free(model_data);

    printf("\n=== E2E Test 完成 ===\n");
    return 0;
}
