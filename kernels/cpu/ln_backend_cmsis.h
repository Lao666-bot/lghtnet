/**
 * ln_backend_cmsis.h — ARM CMSIS-NN 加速后端
 *
 * 当 #define LN_USE_CMSIS_NN 时，替换纯 C kernel 为 CMSIS-NN 实现。
 * CMSIS-NN 为 ARM Cortex-M4/M7/M33/M55 提供优化的卷积/全连接/池化。
 *
 * 使用方法：
 *   #define LN_USE_CMSIS_NN
 *   #include "ln_backend_cmsis.h"
 *   然后用 ln_register_all_cmsis_kernels() 替代 ln_register_all_cpu_kernels()
 *
 * CMSIS-NN 要求：
 *   - arm_math.h 可用（ARM CMSIS DSP 库）
 *   - 编译标志 -DARM_MATH_CM4（或 CM7/CM33/CM55）
 *   - 链接 -lm
 *
 * 退回机制：若未定义 LN_USE_CMSIS_NN，所有函数为弱引用占位。
 */

#ifndef LN_BACKEND_CMSIS_H
#define LN_BACKEND_CMSIS_H

#include "ln_types.h"
#include "ln_kernel_utils.h"

#ifdef LN_USE_CMSIS_NN

#include "arm_math.h"
#include "arm_nnfunctions.h"

/* ── CMSIS-NN Conv2D (INT8) ── */
static inline void ln_kernel_conv2d_cmsis_int8(
    const ln_engine_t*   ctx,
    const ln_op_step_t*   step,
    void* const*          inputs,
    void* const*          outputs,
    const void*           params)
{
    const ln_cpu_conv2d_params_t* p = (const ln_cpu_conv2d_params_t*)params;
    if (!p || !ctx) return;

    const int8_t* in  = (const int8_t*)inputs[0];
    const int8_t* wt  = (const int8_t*)inputs[1];
    const int32_t* bias = (const int32_t*)inputs[2];
    int8_t* out = (int8_t*)outputs[0];
    if (!in || !wt || !out) return;

    int16_t tid_in  = step->input_ids[0];
    int16_t tid_out = step->output_ids[0];

    const ln_tensor_desc_t* desc_in  = &ctx->tensor_descs[tid_in];
    const ln_tensor_desc_t* desc_out = &ctx->tensor_descs[tid_out];

    int32_t ishape[4], oshape[4];
    ln_desc_get_shape(desc_in,  ishape);
    ln_desc_get_shape(desc_out, oshape);

    cmsis_nn_context ctx_nn = {NULL, 0};
    cmsis_nn_conv_params conv_params = {
        .input_offset  = -(int32_t)desc_in->zero_point,
        .output_offset = desc_out->zero_point,
        .activation    = {ARM_SIGMOID, 0, 0}
    };
    cmsis_nn_per_channel_quant_params quant_params = {NULL, NULL};
    cmsis_nn_dims input_dims  = {.n = ishape[0], .h = ishape[1], .w = ishape[2], .c = ishape[3]};
    cmsis_nn_dims filter_dims = {.n = p->out_channels, .h = p->kernel_h, .w = p->kernel_w, .c = ishape[3]};
    cmsis_nn_dims output_dims = {.n = oshape[0], .h = oshape[2], .w = oshape[3], .c = p->out_channels};

    arm_convolve_s8(&ctx_nn, &conv_params, &quant_params,
                     &input_dims,  in,
                     &filter_dims, wt,
                     &bias_dims,   bias,
                     &output_dims, out);
}

/* ── CMSIS-NN FC (INT8) ── */
static inline void ln_kernel_fc_cmsis_int8(
    const ln_engine_t*   ctx,
    const ln_op_step_t*   step,
    void* const*          inputs,
    void* const*          outputs,
    const void*           params)
{
    const ln_cpu_fc_params_t* p = (const ln_cpu_fc_params_t*)params;
    if (!p || !ctx) return;

    const int8_t* in  = (const int8_t*)inputs[0];
    const int8_t* wt  = (const int8_t*)inputs[1];
    const int32_t* bias = (const int32_t*)inputs[2];
    int8_t* out = (int8_t*)outputs[0];
    if (!in || !wt || !out) return;

    int16_t tid_in  = step->input_ids[0];
    int16_t tid_out = step->output_ids[0];
    const ln_tensor_desc_t* desc_in  = &ctx->tensor_descs[tid_in];
    const ln_tensor_desc_t* desc_out = &ctx->tensor_descs[tid_out];

    cmsis_nn_context ctx_nn = {NULL, 0};
    cmsis_nn_fc_params fc_params = {
        .input_offset  = -(int32_t)desc_in->zero_point,
        .filter_offset = 0,
        .output_offset = desc_out->zero_point,
        .activation    = {ARM_SIGMOID, 0, 0}
    };
    cmsis_nn_per_tensor_quant_params quant_params = {
        .multiplier = 0, .shift = 0
    };

    int32_t N = 1;
    if (desc_in->shape[0] > 0) N = desc_in->shape[0];

    arm_fully_connected_s8(&ctx_nn, &fc_params, &quant_params,
                            in,  wt,
                            (int32_t)p->in_features, (int32_t)p->out_features,
                            (int32_t)N,
                            bias, out);
}

/* ── 注册CMSIS-NN kernels ── */
#include "../../include/ln_runtime.h"
static inline void ln_register_all_cmsis_kernels(ln_engine_t* eng)
{
    if (!eng) return;
    ln_register_kernel(eng, OP_CONV2D,         DEVICE_CPU, (ln_kernel_func_t)ln_kernel_conv2d_cmsis_int8);
    ln_register_kernel(eng, OP_FULLY_CONNECTED, DEVICE_CPU, (ln_kernel_func_t)ln_kernel_fc_cmsis_int8);
    ln_register_kernel(eng, OP_RELU,            DEVICE_CPU, ln_kernel_relu);
    ln_register_kernel(eng, OP_POOL2D,          DEVICE_CPU, ln_kernel_pool2d);
    ln_register_kernel(eng, OP_SOFTMAX,         DEVICE_CPU, ln_kernel_softmax);
    ln_register_kernel(eng, OP_RESHAPE,         DEVICE_CPU, ln_kernel_reshape);
    ln_register_kernel(eng, OP_CONCAT,          DEVICE_CPU, ln_kernel_concat);
    ln_register_kernel(eng, OP_TRANSPOSE,       DEVICE_CPU, ln_kernel_transpose);
    ln_register_kernel(eng, OP_SQUEEZE,         DEVICE_CPU, ln_kernel_squeeze);
    ln_register_kernel(eng, OP_ADD,             DEVICE_CPU, ln_kernel_add);
    ln_register_kernel(eng, OP_MUL,             DEVICE_CPU, ln_kernel_mul);
    ln_register_kernel(eng, OP_MEAN,            DEVICE_CPU, ln_kernel_global_avg_pool);
    ln_register_kernel(eng, OP_MEMCOPY,         DEVICE_CPU, ln_kernel_memcopy);
}

#else /* !LN_USE_CMSIS_NN — 退回纯 C */

/* 退回：声明与 CMSIS-NN 版本同名但为空的符号 */
#define ln_register_all_cmsis_kernels(eng)  ((void)(eng))

#endif /* LN_USE_CMSIS_NN */

#endif /* LN_BACKEND_CMSIS_H */
