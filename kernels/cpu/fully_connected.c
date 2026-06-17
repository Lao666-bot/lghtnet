/**
 * fully_connected.c — LightNet FullyConnected kernel (float32)
 *
 * 计算：output = alpha * input × weights^T + beta * bias
 * 输入：[N, in_features]  或 [N, 1, 1, in_features]（4D reshape 后）
 * 权重：[out_features, in_features]
 * 偏置：[out_features]
 *
 * v3 变化：支持 alpha / beta 参数（对应 ONNX Gemm alpha/beta）。
 */

#include "ln_kernel_utils.h"

void ln_kernel_fully_connected(const ln_engine_t*   ctx,
                               const ln_op_step_t*   step,
                               void* const*          inputs,
                               void* const*          outputs,
                               const void*           params)
{
    const ln_cpu_fc_params_t* p = (const ln_cpu_fc_params_t*)params;
    
    const float* __restrict input  = (const float*)inputs[0];
    const float* __restrict weight = (const float*)inputs[1];
    const float* __restrict bias   = (const float*)inputs[2];
    float* __restrict output = (float*)outputs[0];
    if (!input || !weight || !output || !ctx) return;

    /* 获取形状 */
    const ln_tensor_desc_t* desc_in  = &ctx->tensor_descs[step->input_ids[0]];
    const ln_tensor_desc_t* desc_out = &ctx->tensor_descs[step->output_ids[0]];
 
    int in_features  = p ? (int)p->in_features : 0;
    int out_features = p ? (int)p->out_features : 0;

    float alpha = p ? p->alpha : 1.0f;
    float beta  = p ? p->beta  : 1.0f;

    /* 如果 params 没有提供（退化），从 weight shape 反推 */
    if (in_features == 0 || out_features == 0) {
        const ln_tensor_desc_t* desc_wt = &ctx->tensor_descs[step->input_ids[1]];
        int32_t wshape[LN_MAX_TENSOR_DIM];
        ln_desc_get_shape(desc_wt, wshape);
        in_features  = wshape[1];
        out_features = wshape[0];
    }

    /* input channels 推算 N */
    int numel = ln_desc_numel(desc_in);
    int N = (in_features > 0) ? numel / in_features : 1;

    (void)desc_out; /* 输出形状由 planner 确保 */

    for (int n = 0; n < N; n++) {
        for (int o = 0; o < out_features; o++) {
            float sum = 0.0f;
            for (int i = 0; i < in_features; i++) {
                sum += input[n * in_features + i] * weight[o * in_features + i];
            }
            /* output = alpha * (A×B) + beta * bias */
            output[n * out_features + o] = alpha * sum + beta * (bias ? bias[o] : 0.0f);
        }
    }
}
