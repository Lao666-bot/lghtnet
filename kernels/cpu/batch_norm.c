/**
 * batch_norm.c — LightNet BatchNorm kernel（float32）
 *
 * ONNX BatchNormalization 公式：
 *   y = gamma * (x - mean) / sqrt(var + epsilon) + beta
 *
 * 输入（5 个）：
 *   inputs[0] = x       (输入张量，NCHW)
 *   inputs[1] = gamma   (缩放系数，[C])
 *   inputs[2] = beta    (偏置，[C])
 *   inputs[3] = mean    (均值，[C])
 *   inputs[4] = var     (方差，[C])
 *
 * shape_infer: OP_BATCHNORM 输出 shape 与输入相同。
 */

#include "ln_kernel_utils.h"
#include <math.h>

void ln_kernel_batch_norm(const ln_engine_t*   ctx,
                          const ln_op_step_t*   step,
                          void* const*          inputs,
                          void* const*          outputs,
                          const void*           params)
{
    const ln_batchnorm_params_t* p = (const ln_batchnorm_params_t*)params;

    const float* __restrict x     = (const float*)inputs[0];
    const float* __restrict gamma = (const float*)inputs[1];
    const float* __restrict beta  = (const float*)inputs[2];
    const float* __restrict mean  = (const float*)inputs[3];
    const float* __restrict var   = (const float*)inputs[4];
    float* __restrict out = (float*)outputs[0];

    if (!x || !gamma || !beta || !mean || !var || !out || !ctx) return;

    float eps = p ? p->epsilon : 1e-5f;

    /* 形状 */
    int32_t oshape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(&ctx->tensor_descs[step->output_ids[0]], oshape);

    int N = oshape[0] > 0 ? oshape[0] : 1;
    int C = oshape[1];
    int H = oshape[2];
    int W = oshape[3];

    /* 逐通道 normalize */
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            float g = gamma[c];
            float b = beta[c];
            float m = mean[c];
            float inv_std = 1.0f / sqrtf(var[c] + eps);

            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    int idx = ((n * C + c) * H + h) * W + w;
                    out[idx] = g * (x[idx] - m) * inv_std + b;
                }
            }
        }
    }
}
