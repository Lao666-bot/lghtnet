/**
 * split.c — LightNet Split kernel（float32）
 *
 * 沿指定轴将输入张量均分为多份输出。
 * 参数：axis（默认 0），num_outputs（输出份数）。
 */

#include "ln_kernel_utils.h"
#include <string.h>

void ln_kernel_split(const ln_engine_t*   ctx,
                     const ln_op_step_t*   step,
                     void* const*          inputs,
                     void* const*          outputs,
                     const void*           params)
{
    const ln_split_params_t* p = (const ln_split_params_t*)params;

    const float* __restrict in = (const float*)inputs[0];
    if (!in || !ctx) return;

    int axis = p ? p->axis : 0;
    int num  = p ? p->num_outputs : 1;
    if (axis < 0) axis = 0;
    if (num < 1) num = 1;

    /* 输入形状 */
    int32_t ishape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(&ctx->tensor_descs[step->input_ids[0]], ishape);

    int N = ishape[0] > 0 ? ishape[0] : 1;
    int C = ishape[1] > 0 ? ishape[1] : 1;
    int H = ishape[2] > 0 ? ishape[2] : 1;
    int W = ishape[3] > 0 ? ishape[3] : 1;

    int nchw[4] = { N, C, H, W };
    int dim_size = nchw[axis];   /* 该维度的总长度 */
    int chunk    = dim_size / num; /* 每份大小 */

    /* 逐输出 */
    for (int k = 0; k < num; k++) {
        float* out = (float*)outputs[k];
        if (!out) continue;

        /* 输出形状 */
        int32_t oshape[LN_MAX_TENSOR_DIM];
        ln_desc_get_shape(&ctx->tensor_descs[step->output_ids[k]], oshape);
        int No = oshape[0] > 0 ? oshape[0] : N;
        int Co = oshape[1] > 0 ? oshape[1] : C;
        int Ho = oshape[2] > 0 ? oshape[2] : H;
        int Wo = oshape[3] > 0 ? oshape[3] : W;

        int start_offset = k * chunk;

        /* 沿指定轴复制 chunk 大小 */
        if (axis == 1) {
            /* Channel split: [N, C/k, H, W] */
            for (int n = 0; n < No; n++) {
                for (int c = 0; c < Co; c++) {
                    int src_c = start_offset + c;
                    for (int h = 0; h < Ho; h++) {
                        int o_base = ((n * Co + c) * Ho + h) * Wo;
                        int i_base = ((n * C  + src_c) * H + h) * W;
                        memcpy(out + o_base, in + i_base, Wo * sizeof(float));
                    }
                }
            }
        } else if (axis == 0) {
            /* Batch split */
            for (int n = 0; n < No; n++) {
                int src_n = start_offset + n;
                int i_base = ((src_n * C + 0) * H + 0) * W;
                int o_base = ((n * Co + 0) * Ho + 0) * Wo;
                memcpy(out + o_base, in + i_base, Co * Ho * Wo * sizeof(float));
            }
        } else if (axis == 2) {
            /* Height split */
            for (int n = 0; n < No; n++) {
                for (int c = 0; c < Co; c++) {
                    int o_base_row = ((n * Co + c) * Ho) * Wo;
                    int i_base_row = ((n * C + c) * H + start_offset) * W;
                    memcpy(out + o_base_row, in + i_base_row, Ho * Wo * sizeof(float));
                }
            }
        } else if (axis == 3) {
            /* Width split: row by row */
            for (int n = 0; n < No; n++) {
                for (int c = 0; c < Co; c++) {
                    for (int h = 0; h < Ho; h++) {
                        int o_base = ((n * Co + c) * Ho + h) * Wo;
                        int i_base = ((n * C + c) * H + h) * W + start_offset;
                        memcpy(out + o_base, in + i_base, Wo * sizeof(float));
                    }
                }
            }
        }
    }
}
