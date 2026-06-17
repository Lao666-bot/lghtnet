/**
 * reshape.c — LightNet Reshape kernel
 *
 * Reshape 不移动数据，只改变形状元数据。在 LightNet v2 的模型中，
 * .ln 文件只存 required_bytes，运行时 planner 已分配 arena 空间。
 * kernel 只需将输入数据复制（或 memmove）到输出位置。
 *
 * 简化实现：直接 memcpy（因为输入/输出是不同 tensor，不同 arena offset）。
 */

#include "ln_kernel_utils.h"
#include <string.h>

void ln_kernel_reshape(const ln_engine_t*   ctx,
                       const ln_op_step_t*   step,
                       void* const*          inputs,
                       void* const*          outputs,
                       const void*           params)
{
    (void)params;

    const void* __restrict in  = inputs[0];
    void* __restrict out = outputs[0];
    if (!in || !out || !ctx) return;

    const ln_tensor_desc_t* desc = &ctx->tensor_descs[step->output_ids[0]];
    uint32_t req = ln_desc_required_bytes(desc);
    int bytes = (int)req;
    if (bytes <= 0) return;

    memcpy(out, in, (size_t)bytes);
}
