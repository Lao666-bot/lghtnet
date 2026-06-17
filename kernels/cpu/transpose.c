/**
 * transpose.c — LightNet Transpose kernel (float32)
 *
 * 按 perm[] 重排维度。perm[i] 表示输出第 i 维来自输入的第 perm[i] 维。
 * 支持任意 1~4 维排列。
 */

#include "ln_kernel_utils.h"

void ln_kernel_transpose(const ln_engine_t*   ctx,
                         const ln_op_step_t*   step,
                         void* const*          inputs,
                         void* const*          outputs,
                         const void*           params)
{
    const ln_transpose_params_t* p = (const ln_transpose_params_t*)params;

    const float* __restrict in  = (const float*)inputs[0];
    float* __restrict out = (float*)outputs[0];
    if (!in || !out || !ctx) return;

    const ln_tensor_desc_t* desc_in  = &ctx->tensor_descs[step->input_ids[0]];
    const ln_tensor_desc_t* desc_out = &ctx->tensor_descs[step->output_ids[0]];

    int ndim = ln_desc_ndim(desc_in);
    int perm[4];
    if (p) {
        for (int i = 0; i < 4; i++) perm[i] = p->perm[i];
    } else {
        /* 默认：反转所有维度 */
        for (int i = 0; i < 4; i++) perm[i] = ndim - 1 - i;
    }

    /* 扩展未指定 perm 为 identity */
    for (int i = ndim; i < 4; i++) perm[i] = i;
    for (int i = 0; i < 4; i++) {
        if (perm[i] < 0) perm[i] = i;
    }

    /* 安全复制 shape 到局部对齐数组（避免 packed 结构体未对齐访问） */
    int32_t shape[4]  = {1,1,1,1};
    int32_t oshape[4] = {1,1,1,1};
    {
        int32_t ishape_buf[LN_MAX_TENSOR_DIM];
        int32_t oshape_buf[LN_MAX_TENSOR_DIM];
        ln_desc_get_shape(desc_in, ishape_buf);
        ln_desc_get_shape(desc_out, oshape_buf);
        for (int i = 0; i < 4; i++) {
            shape[i]  = ishape_buf[i]  > 0 ? ishape_buf[i]  : 1;
            oshape[i] = oshape_buf[i] > 0 ? oshape_buf[i] : 1;
        }
    }

    int total = ln_desc_numel(desc_in);

    /* 通用转置：遍历输出位置，反算输入位置 */
    for (int o3 = 0; o3 < oshape[3]; o3++) {
        for (int o2 = 0; o2 < oshape[2]; o2++) {
            for (int o1 = 0; o1 < oshape[1]; o1++) {
                for (int o0 = 0; o0 < oshape[0]; o0++) {
                    int out_idx[4] = {o0, o1, o2, o3};
                    int in_idx[4]  = {0, 0, 0, 0};

                    /* out_dim[i] 来自 in_dim[perm[i]] */
                    for (int d = 0; d < 4; d++) {
                        int src = perm[d];
                        if (src >= 0 && src < 4) in_idx[src] = out_idx[d];
                    }

                    int ii = ((in_idx[0] * shape[1] + in_idx[1]) * shape[2] + in_idx[2]) * shape[3] + in_idx[3];
                    int oi = ((o0 * oshape[1] + o1) * oshape[2] + o2) * oshape[3] + o3;

                    if (ii < total && oi < total)
                        out[oi] = in[ii];
                }
            }
        }
    }
}
