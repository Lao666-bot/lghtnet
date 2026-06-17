/**
 * memcopy.c — OP_MEMCOPY kernel（模拟 DMA 的 memcpy 实现）
 *
 * 在嵌入式端，OP_MEMCOPY 通过 DMA 外设搬运数据。
 * PC 端和 QEMU 模拟环境直接使用 memcpy。
 *
 * memcopy_flags (bitfield):
 *   [7:4] = 源 mem_space
 *   [3:0] = 目标 mem_space
 *   例: LN_MC_MAKE(MEM_CPU_RAM, MEM_NPU_RAM) = 0x01  (CPU→NPU)
 *       LN_MC_MAKE(MEM_NPU_RAM, MEM_CPU_RAM) = 0x10  (NPU→CPU)
 *       LN_MC_MAKE(MEM_NPU_RAM, MEM_DDR)     = 0x12  (NPU→DDR)
 *
 * 旧值兼容: 1=CPU→NPU 在新编码下仍为 1（src=0, dst=1）。
 * 旧值 2(NPU→CPU) 不再有效，已改为 0x10。
 */

#include "ln_kernel_utils.h"
#include <string.h>

void ln_kernel_memcopy(const ln_engine_t*   ctx,
                        const ln_op_step_t*   step,
                        void* const*          inputs,
                        void* const*          outputs,
                        const void*           params)
{
    (void)ctx;
    (void)step;
    (void)params;

    const float* src = (const float*)inputs[0];
    float*       dst = (float*)outputs[0];
    if (!src || !dst) return;

    /* 从输入 tensor 描述获取大小 */
    int in_tid  = step->input_ids[0];
    int out_tid = step->output_ids[0];
    if (in_tid < 0 || out_tid < 0) return;

    const ln_tensor_desc_t* desc = &ctx->tensor_descs[in_tid];
    uint32_t bytes = ln_desc_required_bytes(desc);
    if (bytes == 0) return;

    /* ★ memcpy 模拟 DMA（真实硬件替换为 DMA 配置） */
    memcpy(dst, src, (size_t)bytes);
}
