/**
 * fc_int8.c — INT8 FullyConnected kernel (symmetric quantization)
 */

#include "ln_kernel_utils.h"
#include <stdint.h>

void ln_kernel_fc_int8(const ln_engine_t*   ctx,
                        const ln_op_step_t*   step,
                        void* const*          inputs,
                        void* const*          outputs,
                        const void*           params)
{
    const ln_cpu_fc_params_t* p = (const ln_cpu_fc_params_t*)params;
    if (!p || !ctx) return;

    const int8_t*  __restrict input  = (const int8_t*)inputs[0];
    const int8_t*  __restrict weight = (const int8_t*)inputs[1];
    const int32_t* __restrict bias_i32 = (const int32_t*)inputs[2];
    int8_t*  __restrict output = (int8_t*)outputs[0];
    if (!input || !weight || !output) return;

    int16_t tid_out = step->output_ids[0];
    const ln_tensor_desc_t* desc_out = (tid_out >= 0) ? &ctx->tensor_descs[tid_out] : NULL;
    if (!desc_out) return;

    int in_features  = (int)p->in_features;
    int out_features = (int)p->out_features;
    int N = 1;

    /* 从 output shape 反推 batch */
    int32_t oshape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(desc_out, oshape);
    if (oshape[0] > 0) N = oshape[0];

    /* 量化参数 */
    int16_t tid_in = step->input_ids[0];
    int16_t tid_w  = step->input_ids[1];
    const ln_tensor_desc_t* desc_in = (tid_in >= 0) ? &ctx->tensor_descs[tid_in] : NULL;
    const ln_tensor_desc_t* desc_w  = (tid_w  >= 0) ? &ctx->tensor_descs[tid_w]  : NULL;
    if (!desc_in || !desc_w) return;

    float s_in  = desc_in->scale;
    float s_w   = desc_w->scale;
    float s_out = desc_out->scale;
    if (s_out <= 0.0f) s_out = s_in * s_w;

    double M          = (double)s_in * (double)s_w / (double)s_out;
    int    shift      = 0;
    while (M < 0.5 && shift < 31) { M *= 2.0; shift++; }
    int32_t multiplier = (int32_t)(M * (1LL << 31) + 0.5);

    for (int n = 0; n < N; n++) {
        for (int oc = 0; oc < out_features; oc++) {
            int32_t sum = bias_i32 ? bias_i32[oc] : 0;

            for (int ic = 0; ic < in_features; ic++) {
                sum += (int32_t)input[n * in_features + ic] *
                       (int32_t)weight[oc * in_features + ic];
            }

            int out_idx = n * out_features + oc;
            int64_t v = (int64_t)sum * multiplier;
            v = (v + (1LL << (shift - 1))) >> shift;
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            output[out_idx] = (int8_t)v;
        }
    }
}
