/**
 * test_arm_real_model.c — ARM Cortex-M3 QEMU 真实模型推理 (使用嵌入 .ln)
 *
 * 编译：
 *   arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -std=c99 \
 *     -Wall -Werror -Wno-unused-parameter \
 *     -nostdlib -ffreestanding -fno-builtin \
 *     -ffunction-sections -fdata-sections -Wl,--gc-sections \
 *     -Iinclude -Ikernels/cpu -T test/mps2.ld \
 *     test/arm_startup.c test/test_arm_real_model.c \
 *     src/ln_runtime.c src/ln_memory.c \
 *     kernels/cpu/*.c -lgcc -o build/test_arm_real.elf
 */

#include <stdint.h>
#include "ln_types.h"
#include "ln_runtime.h"
#include "ln_kernels.h"

/* 嵌入的 .ln 模型 */
#include "test_model_ln.h"

/* ---- sqrtf stub (nostdlib 无 libm) ---- */
float sqrtf(float x) {
    /* Newton-Raphson: y = (y + x/y) / 2 */
    if (x <= 0.0f) return 0.0f;
    float y = x;
    float y2 = y * y;
    for (int i = 0; i < 10 && y2 - x > 0.001f * x; i++) {
        y = (y + x / y) * 0.5f;
        y2 = y * y;
    }
    return y;
}

/* ---- Semihosting I/O（无 libc）---- */
static void sh_write0(const char* s) {
    __asm volatile(
        "mov r0, #0x04\n"    /* SYS_WRITE0 */
        "mov r1, %0\n"
        "bkpt #0xAB\n"
        : : "r"(s) : "r0", "r1"
    );
}
static void sh_writec(char c) {
    char buf[2] = {c, 0};
    sh_write0(buf);
}
static void sh_print(const char* s)  { sh_write0(s); }
static void sh_println(const char* s){ sh_write0(s); sh_writec('\n'); }
static void sh_print_u32(uint32_t v) {
    if (v >= 10) sh_print_u32(v / 10);
    sh_writec('0' + (v % 10));
}
static void sh_print_int32(int32_t v) {
    if (v < 0) { sh_writec('-'); sh_print_u32((uint32_t)(-v)); }
    else sh_print_u32((uint32_t)v);
}

/* ---- 大 arena（BSS）---- */
#define ARENA_SIZE (128 * 1024)
static uint8_t arena_buf[ARENA_SIZE] __attribute__((aligned(8)));
static ln_tensor_runtime_t runtime_buf[64];

/* ======== main ======== */
void main(void) {
    sh_println("=== LightNet ARM Real Model ===");

    /* 1. Init */
    sh_print("[1] init... ");
    ln_engine_t eng;
    memset(&eng, 0, sizeof(eng));
    /* runtime must be set BEFORE prepare, AFTER init */
    eng.runtime = runtime_buf;

    ln_status_t st = ln_engine_init(&eng, test_model_ln_data, TEST_MODEL_LN_SIZE);
    if (st != LN_OK) {
        sh_print("FAIL err="); sh_print_int32(st); sh_println("");
        return;
    }

    /* Re-set runtime in case init cleared it */
    eng.runtime = runtime_buf;
    sh_print("OK steps="); sh_print_u32(eng.num_steps);
    sh_print(" tensors="); sh_print_u32(eng.num_tensors); sh_println("");

    /* 2. Kernels */
    sh_print("[2] kernels... ");
    ln_register_all_cpu_kernels(&eng);
    sh_println("OK");

    /* 3. Arena */
    sh_print("[3] arena... ");
    ln_engine_set_arena(&eng, 0, DEVICE_CPU, arena_buf, ARENA_SIZE);
    sh_println("OK");

    /* 4. Prepare */
    sh_print("[4] prepare... ");
    st = ln_engine_prepare(&eng);
    if (st != LN_OK) {
        sh_print("FAIL err="); sh_print_int32(st); sh_println("");
        return;
    }
    sh_println("OK");

    /* 5. Input */
    sh_print("[5] input... ");
    float* input = (float*)ln_get_input(&eng, 0);
    if (!input) { sh_println("NULL!"); return; }
    int in_nelem = eng.tensor_descs[eng.input_ids[0]].shape[0]
                 * eng.tensor_descs[eng.input_ids[0]].shape[1]
                 * eng.tensor_descs[eng.input_ids[0]].shape[2]
                 * eng.tensor_descs[eng.input_ids[0]].shape[3];
    for (int i = 0; i < in_nelem; i++) input[i] = 0.5f;
    sh_print_u32(in_nelem); sh_println(" elems");

    /* 6. Run */
    sh_print("[6] run... ");
    st = ln_engine_run(&eng);
    if (st != LN_OK) {
        sh_print("FAIL err="); sh_print_int32(st); sh_println("");
        return;
    }
    sh_println("OK");

    /* 7. Output */
    sh_println("[7] output:");
    float* output = (float*)ln_get_output(&eng, 0);
    if (!output) { sh_println("NULL!"); return; }
    int out_nelem = eng.tensor_descs[eng.output_ids[0]].shape[0]
                  * eng.tensor_descs[eng.output_ids[0]].shape[1];
    int top = 0;
    float top_val = output[0];
    for (int i = 0; i < out_nelem; i++) {
        sh_print("  class "); sh_print_u32(i);
        sh_print(": "); sh_print_int32((int32_t)(output[i] * 10000.0f));
        sh_println("");
        if (output[i] > top_val) { top_val = output[i]; top = i; }
    }
    sh_print("  top="); sh_print_u32(top); sh_println("");

    /* Done */
    ln_engine_done(&eng);
    sh_println("=== PASS ===");
}
