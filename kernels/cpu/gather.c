/**
 * gather.c — LightNet Gather kernel（float32）
 *
 * 沿指定轴按索引收集元素。inputs[0] 为数据，inputs[1] 为索引（int32）。
 * 参数：axis（默认 0）。
 */

#include "ln_kernel_utils.h"

void ln_kernel_gather(const ln_engine_t*   ctx,
                      const ln_op_step_t*   step,
                      void* const*          inputs,
                      void* const*          outputs,
                      const void*           params)
{
    const ln_gather_params_t* p = (const ln_gather_params_t*)params;

    const float*  __restrict data   = (const float*)inputs[0];
    const int32_t* __restrict indices_ = (const int32_t*)inputs[1];
    float* __restrict out = (float*)outputs[0];
    if (!data || !indices_ || !out || !ctx) return;

    int axis = p ? p->axis : 0;

    /* 形状 */
    int32_t ishape[LN_MAX_TENSOR_DIM], oshape[LN_MAX_TENSOR_DIM], idx_shape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(&ctx->tensor_descs[step->input_ids[0]], ishape);
    ln_desc_get_shape(&ctx->tensor_descs[step->output_ids[0]], oshape);
    ln_desc_get_shape(&ctx->tensor_descs[step->input_ids[1]], idx_shape);

    int N_in = ishape[0] > 0 ? ishape[0] : 1; (void)N_in;
    int C_in = ishape[1] > 0 ? ishape[1] : 1;
    int H_in = ishape[2] > 0 ? ishape[2] : 1;
    int W_in = ishape[3] > 0 ? ishape[3] : 1;

    int N_out = oshape[0] > 0 ? oshape[0] : 1;
    int C_out = oshape[1] > 0 ? oshape[1] : 1;
    int H_out = oshape[2] > 0 ? oshape[2] : 1;
    int W_out = oshape[3] > 0 ? oshape[3] : 1;

    int n_indices = ln_desc_numel(&ctx->tensor_descs[step->input_ids[1]]);

    /* 输入侧 stride */
    int stride_n = C_in * H_in * W_in;
    int stride_c = H_in * W_in;
    int stride_h = W_in;
    int stride_w = 1;

    /* 对于 gather 在 axis 轴：
     * 输入索引 = 对应的元素序号 × stride[axis]
     * 非 axis 轴的元素按原始顺序复制 */
    for (int n = 0; n < N_out; n++) {
        int ni_g = (axis == 0) ? 0 : n;  /* 非 axis 轴的输入索引 */
        for (int c = 0; c < C_out; c++) {
            int ci_g = (axis == 1) ? 0 : c;
            for (int h = 0; h < H_out; h++) {
                int hi_g = (axis == 2) ? 0 : h;
                for (int w = 0; w < W_out; w++) {
                    int wi_g = (axis == 3) ? 0 : w;

                    int idx_gather;
                    if (axis == 0) idx_gather = n;
                    else if (axis == 1) idx_gather = c;
                    else if (axis == 2) idx_gather = h;
                    else idx_gather = w;

                    int gather_index = (idx_gather < n_indices) ? indices_[idx_gather] : 0;
                    if (gather_index < 0) gather_index = 0;

                    int in_idx;
                    int in_coords[4];
                    if (axis == 0) { in_coords[0] = gather_index; in_coords[1] = ci_g; in_coords[2] = hi_g; in_coords[3] = wi_g; }
                    else if (axis == 1) { in_coords[0] = ni_g; in_coords[1] = gather_index; in_coords[2] = hi_g; in_coords[3] = wi_g; }
                    else if (axis == 2) { in_coords[0] = ni_g; in_coords[1] = ci_g; in_coords[2] = gather_index; in_coords[3] = wi_g; }
                    else { in_coords[0] = ni_g; in_coords[1] = ci_g; in_coords[2] = hi_g; in_coords[3] = gather_index; }

                    in_idx = in_coords[0] * stride_n
                           + in_coords[1] * stride_c
                           + in_coords[2] * stride_h
                           + in_coords[3] * stride_w;

                    int out_idx = ((n * C_out + c) * H_out + h) * W_out + w;
                    out[out_idx] = data[in_idx];
                }
            }
        }
    }
}
