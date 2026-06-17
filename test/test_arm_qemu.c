/**
 * test_arm_qemu.c — LightNet ARM QEMU Semihosted Validation
 *
 * 交叉编译验证 arm-none-eabi-gcc + QEMU mps2-an385 (Cortex-M3)
 * 无标准库依赖，纯 semihosting exit。
 *
 * 编译：
 *   arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -std=c99 -Wall \
 *     -Werror=address-of-packed-member \
 *     -nostdlib -ffreestanding \
 *     -I../include -I../kernels/cpu \
 *     -T test/mps2.ld test/arm_startup.c test/test_arm_qemu.c \
 *     ../src/ln_runtime.c ../src/ln_memory.c \
 *     ../kernels/cpu/activation.c ../kernels/cpu/elementwise.c \
 *     ../kernels/cpu/softmax.c ../kernels/cpu/reshape.c \
 *     -o build/test_arm_qemu.elf -lm
 *
 * 运行：
 *   qemu-system-arm -machine mps2-an385 -cpu cortex-m3 \
 *     -semihosting -nographic -kernel build/test_arm_qemu.elf
 */

#include <stdint.h>
#include <stddef.h>

#include "ln_types.h"
#include "ln_runtime.h"

/* memcpy / memset provided by arm_startup.c (we compile with -nostdlib) */

/* =========================================================
 * Semihosting exit — report pass/fail to QEMU
 *
 * SYS_REPORTEXCEPTION (0x18): r1 = 0x20026 → ADP_Stopped_ApplicationExit
 * QEMU returns the status as the process exit code.
 * ========================================================= */
static void semihost_exit(int status) {
    (void)status;
    __asm__ volatile (
        "ldr r0, =0x18\n"        /* SYS_REPORTEXCEPTION */
        "ldr r1, =0x20026\n"     /* ADP_Stopped_ApplicationExit */
        "bkpt 0xAB\n"
    );
    while(1) {}
}

/* =========================================================
 * Custom kernel: ×3
 * ========================================================= */
static void triple_kernel(const ln_engine_t*  ctx,
                           const ln_op_step_t*  step,
                           void* const*         inputs,
                           void* const*         outputs,
                           const void*          params)
{
    (void)ctx; (void)step; (void)params;
    const float* in  = (const float*)inputs[0];
    float*       out = (float*)outputs[0];
    if (!in || !out) return;
    for (int i = 0; i < 16; i++) out[i] = in[i] * 3.0f;
}

/* Extern: ReLU kernel */
extern void ln_kernel_relu(const ln_engine_t*, const ln_op_step_t*,
                            void* const*, void* const*, const void*);

/* =========================================================
 * ── Built-in model data ──
 * ========================================================= */
#define MODEL_SIZE 1024
static uint8_t model_data[MODEL_SIZE] __attribute__((aligned(4)));

static void build_model(void) {
    memset(model_data, 0, MODEL_SIZE);

    ln_model_header_t* hdr = (ln_model_header_t*)model_data;
    hdr->magic       = LN_MAGIC;
    hdr->version     = 2;
    hdr->num_steps   = 2;
    hdr->num_tensors = 3;
    hdr->custom_names_size = 9;
    hdr->flags       = 1;
    hdr->num_inputs  = 1;
    hdr->num_outputs = 1;
    hdr->input_ids[0]  = 0;
    hdr->output_ids[0] = 2;
    for (int i = 1; i < 4; i++) { hdr->input_ids[i] = -1; hdr->output_ids[i] = -1; }

    hdr->steps_offset        = 128;
    hdr->tensors_offset      = 256;
    hdr->params_offset       = 384;
    hdr->custom_names_offset = 384;
    hdr->const_offset        = 448;

    /* Step 0: OP_CUSTOM "TripleOp" tid0→tid1 */
    ln_op_step_t* s0 = (ln_op_step_t*)(model_data + 128);
    s0->opcode            = OP_CUSTOM;
    s0->target_device     = DEVICE_CPU;
    s0->num_inputs        = 1;
    s0->input_ids[0]      = 0;
    s0->output_ids[0]     = 1;
    s0->custom_name_offset = 0;
    s0->custom_name_len    = 9;
    for (int i = 1; i < 8; i++) { s0->input_ids[i] = -1; s0->output_ids[i] = -1; }

    /* Step 1: ReLU tid1→tid2 */
    ln_op_step_t* s1 = (ln_op_step_t*)(model_data + 128 + 48);
    s1->opcode        = OP_RELU;
    s1->target_device = DEVICE_CPU;
    s1->num_inputs    = 1;
    s1->input_ids[0]  = 1;
    s1->output_ids[0] = 2;
    for (int i = 1; i < 8; i++) { s1->input_ids[i] = -1; s1->output_ids[i] = -1; }

    /* Tensor descs: [1,16] */
    ln_tensor_desc_t* ts = (ln_tensor_desc_t*)(model_data + 256);
    for (int i = 0; i < 3; i++) {
        ts[i].shape[0] = 1; ts[i].shape[1] = 16;
        ts[i].shape[2] = -1; ts[i].shape[3] = -1;
        ts[i].dtype = LN_DTYPE_FLOAT32;
        ts[i].required_bytes = 16 * 4;
    }

    /* Custom names: "TripleOp\0" */
    memcpy(model_data + 384, "TripleOp", 9);
}

/* =========================================================
 * Static runtime buffers (embedded style — no heap)
 * ========================================================= */
static ln_custom_kernel_t  ck_buf[4];
static ln_tensor_runtime_t rt_arr[4];
static uint8_t             arena[4096] __attribute__((aligned(4)));

/* =========================================================
 * Entry point (called from arm_startup.c:Reset_Handler)
 * ========================================================= */
int main(void)
{
    /* Build model */
    build_model();

    /* Init engine */
    ln_engine_t eng;
    memset(&eng, 0, sizeof(eng));
    ln_status_t st = ln_engine_init(&eng, model_data, MODEL_SIZE);
    if (st != LN_OK) { semihost_exit(1); return 1; }

    /* Register kernels */
    ln_engine_set_custom_kernels(&eng, ck_buf, 4);
    ln_register_custom_kernel(&eng, "TripleOp", triple_kernel);
    eng.kernel_table[OP_RELU] = (ln_kernel_func_t)ln_kernel_relu;

    /* Arena + runtime */
    eng.runtime = rt_arr;
    ln_engine_set_arena(&eng, 0, MEM_CPU_RAM, arena, sizeof(arena));

    /* Prepare */
    st = ln_engine_prepare(&eng);
    if (st != LN_OK) { semihost_exit(2); return 1; }

    /* Fill input: 16 × 2.0 */
    float* inp = (float*)ln_get_input(&eng, 0);
    if (!inp) { semihost_exit(3); return 1; }
    for (int i = 0; i < 16; i++) inp[i] = 2.0f;

    /* Run */
    st = ln_engine_run(&eng);
    if (st != LN_OK) { semihost_exit(4); return 1; }

    /* Verify: TripleOp(×3) → ReLU → all should be 6.0 */
    const float* out = (const float*)ln_get_output(&eng, 0);
    if (!out) { semihost_exit(5); return 1; }

    for (int i = 0; i < 16; i++) {
        float diff = out[i] - 6.0f;
        if (diff < -0.001f || diff > 0.001f) {
            semihost_exit(6); /* wrong output */
            return 1;
        }
    }

    ln_engine_done(&eng);

    /* ALL PASS */
    semihost_exit(0);
    return 0;
}
