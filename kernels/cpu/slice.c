/**
 * slice.c — LightNet Slice kernel（float32）
 *
 * 从输入张量中提取子张量。支持 starts/ends/steps/axes 参数。
 * shape_infer 已计算正确的输出形状，kernel 负责数据复制。
 */

#include "ln_kernel_utils.h"

void ln_kernel_slice(const ln_engine_t*   ctx,
                     const ln_op_step_t*   step,
                     void* const*          inputs,
                     void* const*          outputs,
                     const void*           params)
{
    const ln_slice_params_t* p = (const ln_slice_params_t*)params;

    const float* __restrict in  = (const float*)inputs[0];
    float* __restrict out = (float*)outputs[0];
    if (!in || !out || !ctx) return;

    /* 形状 */
    int32_t ishape[LN_MAX_TENSOR_DIM], oshape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(&ctx->tensor_descs[step->input_ids[0]], ishape);
    ln_desc_get_shape(&ctx->tensor_descs[step->output_ids[0]], oshape);

    int ndim_in = ln_shape_ndim(ishape);
    if (ndim_in <= 0) ndim_in = 4;
    for (int d = ndim_in; d < 4; d++) ishape[d] = 1;
    for (int d = 0; d < 4; d++) if (ishape[d] <= 0) ishape[d] = 1;

    int N_in = ishape[0], C_in = ishape[1], H_in = ishape[2], W_in = ishape[3];
    int N_out = oshape[0] > 0 ? oshape[0] : 1;
    int C_out = oshape[1] > 0 ? oshape[1] : 1;
    int H_out = oshape[2] > 0 ? oshape[2] : 1;
    int W_out = oshape[3] > 0 ? oshape[3] : 1;

    /* 解析参数 */
    int starts[4] = {0, 0, 0, 0};
    int steps[4]  = {1, 1, 1, 1};
    if (p) {
        for (int d = 0; d < 4; d++) {
            int ax = (p->axes[d] >= 0) ? p->axes[d] : d;
            if (ax >= 0 && ax < 4) {
                starts[ax] = p->starts[ax];
                steps[ax]  = p->steps[ax] > 0 ? p->steps[ax] : 1;
                if (starts[ax] < 0) starts[ax] = 0;
            }
        }
    }

    /* 嵌套循环复制 */
    for (int no = 0; no < N_out; no++) {
        int ni = starts[0] + no * steps[0];
        if (ni < 0 || ni >= N_in) continue;

        for (int co = 0; co < C_out; co++) {
            int ci = starts[1] + co * steps[1];
            if (ci < 0 || ci >= C_in) continue;

            for (int ho = 0; ho < H_out; ho++) {
                int hi = starts[2] + ho * steps[2];
                if (hi < 0 || hi >= H_in) continue;

                int o_base = ((no * C_out + co) * H_out + ho) * W_out;
                int i_base = ((ni * C_in  + ci) * H_in  + hi) * W_in;

                for (int wo = 0; wo < W_out; wo++) {
                    int wi = starts[3] + wo * steps[3];
                    if (wi >= 0 && wi < W_in)
                        out[o_base + wo] = in[i_base + wi];
                }
            }
        }
    }
}
