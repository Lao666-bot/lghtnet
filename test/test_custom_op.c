/**
 * test_custom_op.c — 自定义算子注册与执行集成测试
 *
 * 测试内容：
 *   1. 自定义 kernel 注册表初始化
 *   2. 注册多个自定义 kernel
 *   3. 重复注册防护（不应崩溃）
 *   4. kernel 查找（按名称）
 *   5. 自定义 kernel 的实际执行（通过 OP_CUSTOM 步骤）
 *
 * 编译（GCC）：
 *   gcc -std=c99 -Wall -Iinclude -Ikernels/cpu \
 *       test/test_custom_op.c \
 *       src/ln_runtime.c src/ln_memory.c \
 *       kernels/cpu/activation.c kernels/cpu/elementwise.c \
 *       kernels/cpu/softmax.c kernels/cpu/reshape.c \
 *       -o build/test_custom_op.exe -lm
 *
 * 运行：
 *   build/test_custom_op.exe
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ln_types.h"
#include "ln_runtime.h"
#include "ln_kernels.h"

/* =========================================================
 * 自定义 kernel：把输入的每个元素乘以 3.0
 * ========================================================= */
static void my_triple_kernel(const ln_engine_t*   ctx,
                              const ln_op_step_t*   step,
                              void* const*          inputs,
                              void* const*          outputs,
                              const void*           params)
{
    (void)ctx; (void)step; (void)params;

    const float* in  = (const float*)inputs[0];
    float*       out = (float*)outputs[0];
    if (!in || !out) return;

    /* 输出形状 = 输入形状，简化：固定 16 个元素 */
    for (int i = 0; i < 16; i++) {
        out[i] = in[i] * 3.0f;
    }
}

/* =========================================================
 * 自定义 kernel：把输入的每个元素加 5.0
 * ========================================================= */
static void my_add5_kernel(const ln_engine_t*   ctx,
                            const ln_op_step_t*   step,
                            void* const*          inputs,
                            void* const*          outputs,
                            const void*           params)
{
    (void)ctx; (void)step; (void)params;

    const float* in  = (const float*)inputs[0];
    float*       out = (float*)outputs[0];
    if (!in || !out) return;

    for (int i = 0; i < 16; i++) {
        out[i] = in[i] + 5.0f;
    }
}

/* =========================================================
 * 辅助：验证浮点数组
 * ========================================================= */
static int check_floats(const char* label, const float* data,
                         int count, float expected)
{
    int ok = 1;
    for (int i = 0; i < count; i++) {
        if (fabsf(data[i] - expected) > 0.001f) {
            printf("    [FAIL] %s[%d] = %.4f, 期望 %.4f\n",
                   label, i, data[i], expected);
            ok = 0;
            break;
        }
    }
    if (ok) {
        printf("    [PASS] %s: 全部 %d 个元素 = %.1f\n", label, count, expected);
    }
    return ok;
}

/* =========================================================
 * 辅助：手动注册标准 kernel（ln_register_all_cpu_kernels 的替代）
 * ========================================================= */
static void register_std_kernel(ln_engine_t* eng, ln_opcode_t op, ln_kernel_func_t func)
{
    if (op < LN_MAX_OPCODES) {
        eng->kernel_table[op] = func;
    }
}

/* =========================================================
 * 主测试
 * ========================================================= */
int main(void)
{
    int total_fail = 0;

    printf("=== LightNet Custom Op Integration Test ===\n\n");

    /* =====================================================
     * Test 1: 自定义 kernel 注册表 API
     * ===================================================== */
    printf("[Test 1] 自定义 kernel 注册表 API\n");

    ln_engine_t eng;
    memset(&eng, 0, sizeof(eng));

    /* 1a. 未设置注册表时注册 — 应该安全返回 */
    printf("  1a. 未设置注册表时注册...\n");
    ln_register_custom_kernel(&eng, "TestOp", my_triple_kernel);
    /* 不应崩溃 */
    printf("      无崩溃 [PASS]\n");

    /* 1b. 分配注册表缓冲区 */
    #define MAX_CUSTOM 8
    ln_custom_kernel_t custom_buf[MAX_CUSTOM];
    memset(custom_buf, 0, sizeof(custom_buf));

    ln_engine_set_custom_kernels(&eng, custom_buf, MAX_CUSTOM);
    printf("  1b. 设置注册表: max=%d\n", MAX_CUSTOM);

    /* 1c. 注册自定义 kernel */
    ln_register_custom_kernel(&eng, "TripleOp", my_triple_kernel);
    ln_register_custom_kernel(&eng, "AddFiveOp", my_add5_kernel);
    printf("  1c. 注册 2 个自定义 kernel\n");

    /* 1d. 重复注册 — 不应崩溃，应覆盖或忽略 */
    ln_register_custom_kernel(&eng, "TripleOp", my_add5_kernel);
    printf("  1d. 重复注册同名 kernel: 无崩溃 [PASS]\n");

    /* 1e. 超出容量注册 — 应安全拒绝 */
    for (int i = 0; i < MAX_CUSTOM + 2; i++) {
        char name[32];
        snprintf(name, sizeof(name), "Overflow%d", i);
        ln_register_custom_kernel(&eng, name, my_triple_kernel);
    }
    printf("  1e. 超出容量注册 %d 次: 无崩溃 [PASS]\n", MAX_CUSTOM + 2);

    printf("  Test 1: ALL PASS\n\n");

    /* =====================================================
     * Test 2: 自定义 kernel 实际执行（通过手动构造引擎）
     * ===================================================== */
    printf("[Test 2] 自定义 kernel 执行验证\n");

    /* 重新初始化引擎 */
    memset(&eng, 0, sizeof(eng));

    /* ---- 构造最小的 .ln 数据 ---- */
    /* 布局: header(80) + padding(48) -> 128
     *       steps(48*2=96) -> 224
     *       padding(32) -> 256
     *       tensors(40*3=120) -> 376
     *       padding(8) -> 384
     *       params(0) -> 384
     *       padding(0) -> 384
     *       names("TripleOp\0", 9) -> 393
     *       padding(55) -> 448
     *       consts(0) -> 448
     */

    #define MODEL_TOTAL 1024
    uint8_t* model = (uint8_t*)calloc(MODEL_TOTAL, 1);
    if (!model) { printf("  OOM\n"); return 1; }

    ln_model_header_t* hdr = (ln_model_header_t*)model;
    hdr->magic       = LN_MAGIC;
    hdr->version     = 2;
    hdr->num_steps   = 2;
    hdr->num_tensors = 3;
    hdr->params_size = 0;
    hdr->consts_size = 0;
    hdr->num_inputs  = 1;
    hdr->num_outputs = 1;
    hdr->custom_names_size = 9;  /* "TripleOp\0" */
    hdr->flags       = 1;        /* has_custom */

    hdr->input_ids[0]  = 0;   /* input tensor */
    hdr->input_ids[1]  = -1;
    hdr->input_ids[2]  = -1;
    hdr->input_ids[3]  = -1;
    hdr->output_ids[0] = 2;   /* output tensor */
    hdr->output_ids[1] = -1;
    hdr->output_ids[2] = -1;
    hdr->output_ids[3] = -1;

    /* 段偏移量 */
    hdr->steps_offset        = 128;
    hdr->tensors_offset      = 256;
    hdr->params_offset       = 384;
    hdr->custom_names_offset = 384;
    hdr->const_offset        = 448;

    /* ---- Steps ---- */
    ln_op_step_t* steps = (ln_op_step_t*)(model + 128);

    /* Step 0: 自定义 TripleOp (OP_CUSTOM)
     *   input=tid0 (input), output=tid1 (intermediate) */
    steps[0].opcode        = OP_CUSTOM;
    steps[0].target_device = DEVICE_CPU;
    steps[0].memcopy_flags = 0;
    steps[0].num_inputs    = 1;
    steps[0].input_ids[0]  = 0;
    steps[0].input_ids[1]  = -1;
    steps[0].output_ids[0] = 1;
    steps[0].output_ids[1] = -1;
    steps[0].param_offset  = 0;
    steps[0].param_size    = 0;
    steps[0].custom_name_offset = 0;  /* "TripleOp" */
    steps[0].custom_name_len    = 9;

    /* Step 1: ReLU (标准 kernel)
     *   input=tid1 (intermediate), output=tid2 (final) */
    steps[1].opcode        = OP_RELU;
    steps[1].target_device = DEVICE_CPU;
    steps[1].num_inputs    = 1;
    steps[1].input_ids[0]  = 1;
    steps[1].input_ids[1]  = -1;
    steps[1].output_ids[0] = 2;
    steps[1].output_ids[1] = -1;

    /* ---- Tensor Descs ---- */
    ln_tensor_desc_t* descs = (ln_tensor_desc_t*)(model + 256);

    /* tid=0: input [1, 16] */
    descs[0].shape[0] = 1;
    descs[0].shape[1] = 16;
    descs[0].shape[2] = -1;
    descs[0].shape[3] = -1;
    descs[0].dtype    = LN_DTYPE_FLOAT32;
    descs[0].required_bytes = 16 * 4;

    /* tid=1: intermediate [1, 16] */
    descs[1].shape[0] = 1;
    descs[1].shape[1] = 16;
    descs[1].shape[2] = -1;
    descs[1].shape[3] = -1;
    descs[1].dtype    = LN_DTYPE_FLOAT32;
    descs[1].required_bytes = 16 * 4;

    /* tid=2: output [1, 16] */
    descs[2].shape[0] = 1;
    descs[2].shape[1] = 16;
    descs[2].shape[2] = -1;
    descs[2].shape[3] = -1;
    descs[2].dtype    = LN_DTYPE_FLOAT32;
    descs[2].required_bytes = 16 * 4;

    /* ---- Custom Names: "TripleOp\0" ---- */
    memcpy(model + 384, "TripleOp", 9);

    /* ---- 初始化引擎 ---- */
    ln_status_t st = ln_engine_init(&eng, model, MODEL_TOTAL);
    if (st != LN_OK) {
        printf("  [FAIL] ln_engine_init 返回 %d\n", st);
        free(model);
        return 1;
    }
    printf("  引擎初始化: %d steps, %d tensors\n", eng.num_steps, eng.num_tensors);

    /* ---- 设置自定义 kernel 注册表 ---- */
    memset(custom_buf, 0, sizeof(custom_buf));
    ln_engine_set_custom_kernels(&eng, custom_buf, MAX_CUSTOM);
    ln_register_custom_kernel(&eng, "TripleOp", my_triple_kernel);

    /* ---- 注册标准 kernel（ReLU）---- */
    register_std_kernel(&eng, OP_RELU, ln_kernel_relu);

    printf("  自定义 kernel 已注册: TripleOp\n");

    /* ---- 分配运行时内存 ---- */
    ln_tensor_runtime_t* rt = (ln_tensor_runtime_t*)calloc(eng.num_tensors,
                                                            sizeof(ln_tensor_runtime_t));
    eng.runtime = rt;

    uint8_t* arena = (uint8_t*)malloc(4096);
    ln_engine_set_arena(&eng, 0, MEM_CPU_RAM, arena, 4096);

    /* ---- Prepare ---- */
    st = ln_engine_prepare(&eng);
    if (st != LN_OK) {
        printf("  [FAIL] ln_engine_prepare 返回 %d\n", st);
        free(arena); free(rt); free(model);
        return 1;
    }
    printf("  Prepare OK\n");

    /* ---- 填充输入：全 2.0 ---- */
    float* input = (float*)ln_get_input(&eng, 0);
    if (!input) {
        printf("  [FAIL] ln_get_input 返回 NULL\n");
        free(arena); free(rt); free(model);
        return 1;
    }
    for (int i = 0; i < 16; i++) input[i] = 2.0f;
    printf("  输入: 16 个 2.0\n");

    /* ---- 推理 ---- */
    st = ln_engine_run(&eng);
    if (st != LN_OK) {
        printf("  [FAIL] ln_engine_run 返回 %d\n", st);
        free(arena); free(rt); free(model);
        return 1;
    }
    printf("  推理完成\n");

    /* ---- 验证：中间结果 = 2.0 * 3 = 6.0; ReLU 后仍为 6.0 ---- */
    const float* inter = (const float*)ln_get_tensor(&eng, 1);  /* tid=1 */
    const float* out   = (const float*)ln_get_output(&eng, 0);  /* tid=2 */

    if (inter) {
        if (!check_floats("中间结果(TripleOp)", inter, 16, 6.0f))
            total_fail++;
    } else {
        printf("    [FAIL] 中间张量为 NULL\n");
        total_fail++;
    }

    if (out) {
        if (!check_floats("最终输出(ReLU)", out, 16, 6.0f))
            total_fail++;
    } else {
        printf("    [FAIL] 输出张量为 NULL\n");
        total_fail++;
    }

    /* ---- 清理 ---- */
    ln_engine_done(&eng);
    free(arena);
    free(rt);
    free(model);

    printf("  Test 2: %s\n\n", total_fail ? "FAIL" : "ALL PASS");

    /* =====================================================
     * 总结
     * ===================================================== */
    printf("==============================================================\n");
    if (total_fail == 0) {
        printf("  测试结果: ALL PASS\n");
        printf("  - 注册表 API (5 个子测试): OK\n");
        printf("  - 自定义 kernel 执行 (TripleOp): OK\n");
        printf("  - 自定义 kernel + 标准 kernel 流水线: OK\n");
        printf("==============================================================\n");
    } else {
        printf("  测试结果: %d FAIL\n", total_fail);
        printf("==============================================================\n");
    }

    return total_fail ? 1 : 0;
}
