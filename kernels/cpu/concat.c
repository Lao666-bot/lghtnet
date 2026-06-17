/**
 * concat.c — LightNet Concat kernel (float32)
 *
 * 沿 axis 拼接多个输入张量。所有输入在非 axis 维度上必须形状一致。
 * 最多支持 8 个输入（LN_MAX_IO_SLOTS）。
 */

#include "ln_kernel_utils.h"

void ln_kernel_concat(const ln_engine_t*   ctx,
                      const ln_op_step_t*   step,
                      void* const*          inputs,
                      void* const*          outputs,
                      const void*           params)
{
    const ln_concat_params_t* p = (const ln_concat_params_t*)params;

    float* __restrict out = (float*)outputs[0];
    if (!out || !ctx) return;

    int axis = p ? p->axis : 1;
    if (axis < 0) {
        /* 负数轴：从输出 ndim 反推 */
        const ln_tensor_desc_t* desc0 = &ctx->tensor_descs[step->output_ids[0]];
        int ndim = ln_desc_ndim(desc0);
        axis = ndim + axis;
    }

    const ln_tensor_desc_t* desc_out = &ctx->tensor_descs[step->output_ids[0]];

    /* 安全复制 shape 到局部对齐数组（避免 packed 结构体未对齐访问） */
    int32_t out_shape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(desc_out, out_shape);

    int out_outer = 1;
    int out_inner = 1;
    for (int d = 0; d < axis; d++)
        if (out_shape[d] > 0) out_outer *= out_shape[d];
    int axis_dim = out_shape[axis];
    int ndim = ln_desc_ndim(desc_out);
    for (int d = axis + 1; d < ndim; d++)
        if (out_shape[d] > 0) out_inner *= out_shape[d];

    /* 逐输入拼接 */
    int out_offset = 0;
    for (int s = 0; s < 4; s++) {
        int16_t tid = step->input_ids[s];
        if (tid < 0) break;

        const float* __restrict in = (const float*)inputs[s];
        if (!in) continue;

        const ln_tensor_desc_t* desc_in = &ctx->tensor_descs[tid];
        int32_t in_shape[LN_MAX_TENSOR_DIM];
        ln_desc_get_shape(desc_in, in_shape);
        int in_axis = in_shape[axis];
        int in_block = in_axis * out_inner;

        for (int o = 0; o < out_outer; o++) {
            for (int a = 0; a < in_axis; a++) {
                for (int i = 0; i < out_inner; i++) {
                    int src = o * in_block + a * out_inner + i;
                    int dst = o * axis_dim * out_inner + (out_offset + a) * out_inner + i;
                    out[dst] = in[src];
                }
            }
        }
        out_offset += in_axis;
    }
}
