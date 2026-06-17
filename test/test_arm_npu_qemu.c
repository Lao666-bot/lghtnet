/**
 * test_arm_npu_qemu.c — 虚拟 NPU + MemCopy 端到端验证 (ARM QEMU)
 *
 * 测试多设备内存规划 + DMA 搬运：
 *   - 两块静态内存模拟 CPU SRAM 和 NPU SRAM
 *   - Conv2D→NPU, ReLU→CPU（跨设备需要 OP_MEMCOPY）
 *   - memcpy 模拟 DMA 搬运
 *
 * 编译：
 *   arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -std=c99 -Wall \
 *     -Werror=address-of-packed-member \
 *     -nostdlib -ffreestanding -fno-builtin \
 *     -ffunction-sections -fdata-sections -Wl,--gc-sections \
 *     -Iinclude -Ikernels/cpu -T test/mps2.ld \
 *     test/arm_startup.c test/test_arm_npu_qemu.c \
 *     src/ln_runtime.c src/ln_memory.c \
 *     kernels/cpu/activation.c kernels/cpu/conv2d.c kernels/cpu/memcopy.c \
 *     kernels/cpu/reshape.c -lgcc -o build/test_arm_npu.elf
 *
 * 运行：
 *   qemu-system-arm -machine mps2-an385 -cpu cortex-m3 \
 *     -semihosting -nographic -kernel build/test_arm_npu.elf
 */

#include <stdint.h>
#include <stddef.h>

#include "ln_types.h"
#include "ln_runtime.h"

/* memcpy / memset provided by arm_startup.c */

/* Semihosting exit */
static void semihost_exit(int status) {
    (void)status;
    __asm__ volatile (
        "ldr r0, =0x18\n"
        "ldr r1, =0x20026\n"
        "bkpt 0xAB\n"
    );
    while(1) {}
}

/* Extern kernel declarations */
extern void ln_kernel_relu(const ln_engine_t*, const ln_op_step_t*,
                            void* const*, void* const*, const void*);
extern void ln_kernel_conv2d(const ln_engine_t*, const ln_op_step_t*,
                              void* const*, void* const*, const void*);
extern void ln_kernel_memcopy(const ln_engine_t*, const ln_op_step_t*,
                               void* const*, void* const*, const void*);

/* =========================================================
 * ── 内置模型：Conv2D(→NPU) → MemCopy(→CPU) → ReLU(→CPU) ──
 *
 * Conv2D: 1×1×4×4 input, 1×1×3×3 kernel, pad=0 → 1×1×2×2 output
 * Weight = all 1.0 → output = sum of 3×3 = 9.0
 * MemCopy: NPU→CPU (memcpy)
 * ReLU: 9.0 → 9.0
 *
 * Tensor layout:
 *   tid=0: input [1,1,4,4]  MEM_CPU_RAM
 *   tid=1: weight [1,1,3,3] CONST (in const_blob)
 *   tid=2: bias [1] CONST
 *   tid=3: conv_out [1,1,2,2] MEM_NPU_RAM (NPU produces this)
 *   tid=4: mc_out [1,1,2,2] MEM_CPU_RAM (MemCopy target)
 *   tid=5: final [1,1,2,2] MEM_CPU_RAM (ReLU output)
 *
 * Steps:
 *   [0] Conv2D: in=0,1,2 → out=3  (NPU)
 *   [1] MemCopy: in=3 → out=4  (CPU, DMA)
 *   [2] ReLU: in=4 → out=5  (CPU)
 * ========================================================= */
#define MODEL_SIZE 2048
static uint8_t model_data[MODEL_SIZE] __attribute__((aligned(4)));

static void build_model(void) {
    memset(model_data, 0, MODEL_SIZE);

    ln_model_header_t* hdr = (ln_model_header_t*)model_data;
    hdr->magic = LN_MAGIC; hdr->version = 2;
    hdr->num_steps = 3; hdr->num_tensors = 6;
    hdr->num_inputs = 1; hdr->num_outputs = 1;
    hdr->input_ids[0] = 0; hdr->output_ids[0] = 5;
    for (int i = 1; i < 4; i++) { hdr->input_ids[i] = -1; hdr->output_ids[i] = -1; }

    hdr->steps_offset   = 128;
    hdr->tensors_offset  = 384;
    hdr->params_offset   = 640;
    hdr->custom_names_offset = 640;
    hdr->const_offset    = 704;

    /* Step 0: Conv2D (NPU) */
    ln_op_step_t* s0 = (ln_op_step_t*)(model_data + 128);
    s0->opcode = OP_CONV2D; s0->target_device = DEVICE_NPU; s0->num_inputs = 3;
    s0->input_ids[0] = 0; s0->input_ids[1] = 1; s0->input_ids[2] = 2;
    s0->output_ids[0] = 3; s0->param_offset = 0; s0->param_size = 32;
    for (int i = 1; i < 8; i++) { s0->input_ids[i] = -1; s0->output_ids[i] = -1; }

    /* Step 1: MemCopy NPU→CPU */
    ln_op_step_t* s1 = (ln_op_step_t*)(model_data + 128 + 48);
    s1->opcode = OP_MEMCOPY; s1->target_device = DEVICE_CPU; s1->num_inputs = 1;
    s1->input_ids[0] = 3; s1->output_ids[0] = 4;
    s1->memcopy_flags = LN_MC_MAKE(MEM_NPU_RAM, MEM_CPU_RAM);  /* NPU→CPU */
    for (int i = 1; i < 8; i++) { s1->input_ids[i] = -1; s1->output_ids[i] = -1; }

    /* Step 2: ReLU (CPU) */
    ln_op_step_t* s2 = (ln_op_step_t*)(model_data + 128 + 96);
    s2->opcode = OP_RELU; s2->target_device = DEVICE_CPU; s2->num_inputs = 1;
    s2->input_ids[0] = 4; s2->output_ids[0] = 5;
    for (int i = 1; i < 8; i++) { s2->input_ids[i] = -1; s2->output_ids[i] = -1; }

    /* Tensor descs */
    ln_tensor_desc_t* ts = (ln_tensor_desc_t*)(model_data + 384);
    /* tid=0: input [1,1,4,4] CPU */
    ts[0].shape[0]=1; ts[0].shape[1]=1; ts[0].shape[2]=4; ts[0].shape[3]=4;
    ts[0].dtype=LN_DTYPE_FLOAT32; ts[0].mem_space=MEM_CPU_RAM; ts[0].required_bytes=64;
    /* tid=1: weight [1,1,3,3] CONST */
    ts[1].shape[0]=1; ts[1].shape[1]=1; ts[1].shape[2]=3; ts[1].shape[3]=3;
    ts[1].dtype=LN_DTYPE_FLOAT32; ts[1].is_constant=1; ts[1].const_offset=0; ts[1].const_size=36;
    /* tid=2: bias [1] CONST */
    ts[2].shape[0]=1; ts[2].shape[1]=1; ts[2].shape[2]=1; ts[2].shape[3]=1;
    ts[2].dtype=LN_DTYPE_FLOAT32; ts[2].is_constant=1; ts[2].const_offset=36; ts[2].const_size=4;
    /* tid=3: conv_out [1,1,2,2] NPU */
    ts[3].shape[0]=1; ts[3].shape[1]=1; ts[3].shape[2]=2; ts[3].shape[3]=2;
    ts[3].dtype=LN_DTYPE_FLOAT32; ts[3].mem_space=MEM_NPU_RAM; ts[3].required_bytes=16;
    /* tid=4: mc_out [1,1,2,2] CPU (MemCopy dest) */
    ts[4].shape[0]=1; ts[4].shape[1]=1; ts[4].shape[2]=2; ts[4].shape[3]=2;
    ts[4].dtype=LN_DTYPE_FLOAT32; ts[4].mem_space=MEM_CPU_RAM; ts[4].required_bytes=16;
    /* tid=5: final [1,1,2,2] CPU */
    ts[5].shape[0]=1; ts[5].shape[1]=1; ts[5].shape[2]=2; ts[5].shape[3]=2;
    ts[5].dtype=LN_DTYPE_FLOAT32; ts[5].mem_space=MEM_CPU_RAM; ts[5].required_bytes=16;
    hdr->num_outputs = 1; hdr->output_ids[0] = 5;

    /* Conv params: kh=3,kw=3,sh=1,sw=1,ph=0,pw=0,groups=1,out_ch=1 (8×4=32B) */
    int32_t* params = (int32_t*)(model_data + 640);
    params[0]=3; params[1]=3; params[2]=1; params[3]=1; params[4]=0; params[5]=0; params[6]=1; params[7]=1;
    hdr->params_size = 32;

    /* Const blob: weight[0..8]=1.0, bias[0]=0.0 */
    float* cblob = (float*)(model_data + 704);
    for (int i = 0; i < 9; i++) cblob[i] = 1.0f;
    cblob[9] = 0.0f;
    hdr->consts_size = 40;
}

/* Virtual NPU: two static memory pools */
#define CPU_SRAM_SIZE (32 * 1024)
#define NPU_SRAM_SIZE (64 * 1024)
static uint8_t cpu_sram[CPU_SRAM_SIZE] __attribute__((aligned(64)));
static uint8_t npu_sram[NPU_SRAM_SIZE] __attribute__((aligned(64)));
static ln_tensor_runtime_t rt_arr[8];

int main(void)
{
    build_model();

    ln_engine_t eng;
    memset(&eng, 0, sizeof(eng));
    ln_status_t st = ln_engine_init(&eng, model_data, MODEL_SIZE);
    if (st != LN_OK) { semihost_exit(1); return 1; }

    /* Register kernels */
    eng.kernel_table[OP_CONV2D]  = (ln_kernel_func_t)ln_kernel_conv2d;
    eng.kernel_table[OP_RELU]    = (ln_kernel_func_t)ln_kernel_relu;
    eng.kernel_table[OP_MEMCOPY] = (ln_kernel_func_t)ln_kernel_memcopy;

    /* Dual arenas: CPU(0) + NPU(1) — virtual NPU */
    eng.runtime = rt_arr;
    ln_engine_set_arena(&eng, 0, MEM_CPU_RAM, cpu_sram, CPU_SRAM_SIZE);
    ln_engine_set_arena(&eng, 1, MEM_NPU_RAM, npu_sram, NPU_SRAM_SIZE);

    st = ln_engine_prepare(&eng);
    if (st != LN_OK) { semihost_exit(2); return 1; }

    /* Fill input: all 1.0 */
    float* inp = (float*)ln_get_input(&eng, 0);
    if (!inp) { semihost_exit(3); return 1; }
    for (int i = 0; i < 16; i++) inp[i] = 1.0f;

    st = ln_engine_run(&eng);
    if (st != LN_OK) { semihost_exit(4); return 1; }

    /* Verify: Conv(all-1-weight, all-1-input, 3×3) → 9.0 → ReLU → 9.0 */
    const float* out = (const float*)ln_get_output(&eng, 0);
    if (!out) { semihost_exit(5); return 1; }
    for (int i = 0; i < 4; i++) {
        float diff = out[i] - 9.0f;
        if (diff < -0.01f || diff > 0.01f) { semihost_exit(6); return 1; }
    }

    ln_engine_done(&eng);
    semihost_exit(0);
    return 0;
}
