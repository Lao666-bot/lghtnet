/**
 * squeeze.c — LightNet Squeeze kernel (float32)
 *
 * 移除 shape 中值为 1 的维度（axes 指定，-1=全部为1的维）。
 * 实际上只是 memcpy（数据布局不变），由 converter 确保输出 shape 正确。
 */

#include "ln_kernel_utils.h"

void ln_kernel_squeeze(const ln_engine_t*   ctx,
                       const ln_op_step_t*   step,
                       void* const*          inputs,
                       void* const*          outputs,
                       const void*           params)
{
    (void)params;

    const float* __restrict in  = (const float*)inputs[0];
    float* __restrict out = (float*)outputs[0];
    if (!in || !out || !ctx) return;

    const ln_tensor_desc_t* desc_in  = &ctx->tensor_descs[step->input_ids[0]];
    const ln_tensor_desc_t* desc_out = &ctx->tensor_descs[step->output_ids[0]];

    int in_bytes  = (int)ln_desc_required_bytes(desc_in);
    int out_bytes = (int)ln_desc_required_bytes(desc_out);
    int bytes = in_bytes < out_bytes ? in_bytes : out_bytes;

    if (bytes > 0)
        memcpy(out, in, (size_t)bytes);
}
