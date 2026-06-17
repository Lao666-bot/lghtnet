/**
 * global_avg_pool.c — LightNet GlobalAveragePool kernel (float32, NCHW)
 *
 * 对 H×W 做平均池化，输出 [N, C, 1, 1]。
 * 等价于对 dims 2,3 做 mean reduction。
 */

#include "ln_kernel_utils.h"

void ln_kernel_global_avg_pool(const ln_engine_t*   ctx,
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

    /* 安全复制 shape 到局部对齐数组（避免 packed 结构体未对齐访问） */
    int32_t ishape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(desc_in, ishape);

    int N = ishape[0] > 0 ? ishape[0] : 1;
    int C = ishape[1] > 0 ? ishape[1] : 1;
    int H = ishape[2] > 0 ? ishape[2] : 1;
    int W = ishape[3] > 0 ? ishape[3] : 1;
    int HW = H * W;

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int hw = 0; hw < HW; hw++) {
                sum += in[ln_idx_nchw(n, c, hw / W, hw % W, C, H, W)];
            }
            out[n * C + c] = sum / (float)HW;
        }
    }

    (void)desc_out;
}
