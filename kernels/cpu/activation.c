/**
 * activation.c — LightNet 激活函数 kernel（float32）
 *
 * 支持：ReLU (OP_RELU=3), ReLU6 (OP_RELU6=13), Tanh (OP_TANH=20),
 *       Sigmoid (OP_SIGMOID=21), Clip (OP_CLIP=16), NOP (OP_NOP=0)
 */

#include "ln_kernel_utils.h"
#include "ln_op_params.h"
#include <string.h>

/* ---- 本地辅助 ---- */
static float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* ---- NOP（恒等传递）---- */
void ln_kernel_nop(const ln_engine_t*   ctx,
                   const ln_op_step_t*   step,
                   void* const*          inputs,
                   void* const*          outputs,
                   const void*           params)
{
    (void)params;
    const void* __restrict in  = inputs[0];
    void* __restrict out = outputs[0];
    if (!in || !out || !ctx) return;

    const ln_tensor_desc_t* desc = &ctx->tensor_descs[step->output_ids[0]];
    uint32_t req = ln_desc_required_bytes(desc);
    int bytes = (int)req;
    if (bytes <= 0) return;
    memcpy(out, in, (size_t)bytes);
}

/* ---- Clip（elementwise 夹紧）---- */
void ln_kernel_clip(const ln_engine_t*   ctx,
                    const ln_op_step_t*   step,
                    void* const*          inputs,
                    void* const*          outputs,
                    const void*           params)
{
    const ln_clip_params_t* p = (const ln_clip_params_t*)params;

    const float* __restrict in  = (const float*)inputs[0];
    float* __restrict out = (float*)outputs[0];
    if (!in || !out || !ctx) return;

    /* 默认值：无限制 */
    float fmin = p ? p->min : -3.402823e+38f;
    float fmax = p ? p->max :  3.402823e+38f;

    const ln_tensor_desc_t* desc = &ctx->tensor_descs[step->output_ids[0]];
    int N = ln_desc_numel(desc);

    for (int i = 0; i < N; i++) {
        float v = in[i];
        if (v < fmin) v = fmin;
        if (v > fmax) v = fmax;
        out[i] = v;
    }
}

/* ---- LeakyReLU（负半轴斜率 alpha）---- */
void ln_kernel_leaky_relu(const ln_engine_t*   ctx,
                           const ln_op_step_t*   step,
                           void* const*          inputs,
                           void* const*          outputs,
                           const void*           params)
{
    const ln_leaky_relu_params_t* p = (const ln_leaky_relu_params_t*)params;
    float alpha = p ? p->alpha : 0.01f;

    const float* __restrict in  = (const float*)inputs[0];
    float* __restrict out = (float*)outputs[0];
    if (!in || !out || !ctx) return;

    const ln_tensor_desc_t* desc = &ctx->tensor_descs[step->output_ids[0]];
    int N = ln_desc_numel(desc);

    for (int i = 0; i < N; i++) {
        out[i] = (in[i] > 0.0f) ? in[i] : alpha * in[i];
    }
}

void ln_kernel_relu(const ln_engine_t*   ctx,
                    const ln_op_step_t*   step,
                    void* const*          inputs,
                    void* const*          outputs,
                    const void*           params)
{
    (void)params;

    const float* __restrict in  = (const float*)inputs[0];
    float* __restrict out = (float*)outputs[0];
    if (!in || !out || !ctx) return;

    const ln_tensor_desc_t* desc = &ctx->tensor_descs[step->output_ids[0]];
    int N = ln_desc_numel(desc);

    for (int i = 0; i < N; i++) {
        out[i] = in[i] > 0.0f ? in[i] : 0.0f;
    }
}

void ln_kernel_relu6(const ln_engine_t*   ctx,
                     const ln_op_step_t*   step,
                     void* const*          inputs,
                     void* const*          outputs,
                     const void*           params)
{
    (void)params;

    const float* __restrict in  = (const float*)inputs[0];
    float* __restrict out = (float*)outputs[0];
    if (!in || !out || !ctx) return;

    const ln_tensor_desc_t* desc = &ctx->tensor_descs[step->output_ids[0]];
    int N = ln_desc_numel(desc);

    for (int i = 0; i < N; i++) {
        float v = in[i];
        if (v < 0.0f) v = 0.0f;
        if (v > 6.0f) v = 6.0f;
        out[i] = v;
    }
}

void ln_kernel_tanh(const ln_engine_t*   ctx,
                    const ln_op_step_t*   step,
                    void* const*          inputs,
                    void* const*          outputs,
                    const void*           params)
{
    (void)params;

    const float* __restrict in  = (const float*)inputs[0];
    float* __restrict out = (float*)outputs[0];
    if (!in || !out || !ctx) return;

    const ln_tensor_desc_t* desc = &ctx->tensor_descs[step->output_ids[0]];
    int N = ln_desc_numel(desc);

    for (int i = 0; i < N; i++) {
        out[i] = tanhf(in[i]);
    }
}

void ln_kernel_sigmoid(const ln_engine_t*   ctx,
                       const ln_op_step_t*   step,
                       void* const*          inputs,
                       void* const*          outputs,
                       const void*           params)
{
    (void)params;

    const float* __restrict in  = (const float*)inputs[0];
    float* __restrict out = (float*)outputs[0];
    if (!in || !out || !ctx) return;

    const ln_tensor_desc_t* desc = &ctx->tensor_descs[step->output_ids[0]];
    int N = ln_desc_numel(desc);

    for (int i = 0; i < N; i++) {
        out[i] = sigmoidf(in[i]);
    }
}
