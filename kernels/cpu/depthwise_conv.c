/**
 * depthwise_conv.c — LightNet DepthwiseConv2D CPU kernel (float32, NCHW)
 *
 * 深度可分离卷积：groups = C_in，每个输入通道有独立滤波器。
 *
 * 输入布局：NCHW
 * 权重布局：[C_out, 1, KH, KW]  （OIHW，其中 I=1 因为 groups=C_in）
 * 偏置：    [C_out]
 *
 * 与 conv2d.c 共用 ln_cpu_conv2d_params_t，groups 字段指定分组数（应等于 C_in）。
 */

#include "ln_kernel_utils.h"

void ln_kernel_depthwise_conv2d(const ln_engine_t*   ctx,
                                const ln_op_step_t*   step,
                                void* const*          inputs,
                                void* const*          outputs,
                                const void*           params)
{
    const ln_cpu_conv2d_params_t* p = (const ln_cpu_conv2d_params_t*)params;
    if (!p || !ctx) return;

    const float* __restrict input  = (const float*)inputs[0];
    const float* __restrict weight = (const float*)inputs[1];
    const float* __restrict bias   = (const float*)inputs[2];
    float* __restrict output = (float*)outputs[0];
    if (!input || !weight || !output) return;

    /* 形状 */
    int32_t ishape[LN_MAX_TENSOR_DIM], oshape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(&ctx->tensor_descs[step->input_ids[0]], ishape);
    ln_desc_get_shape(&ctx->tensor_descs[step->output_ids[0]], oshape);

    int N    = ishape[0] > 0 ? ishape[0] : 1;
    int C_in = ishape[1];
    int H    = ishape[2];
    int W    = ishape[3];

    int C_out = (int)p->out_channels;
    int KH    = (int)p->kernel_h;
    int KW    = (int)p->kernel_w;
    int Sy    = (int)p->stride_h;
    int Sx    = (int)p->stride_w;
    int pad_t = (int)p->pad_t;
    int pad_l = (int)p->pad_l;
    int DH    = (int)p->dilation_h;
    int DW    = (int)p->dilation_w;

    int H_out = oshape[2];
    int W_out = oshape[3];

    uint8_t act = p->fused_activation;

    /* depthwise: 每个输入通道独立卷积
     * weight 布局：[C_out, 1, KH, KW]，每个输出通道对应一个输入通道
     * 即 oc == ic（depth_multiplier=1 时）*/
    for (int n = 0; n < N; n++) {
        for (int ic = 0; ic < C_in; ic++) {
            int oc = ic;  /* depth_multiplier=1: 一一对应 */
            float b = bias ? bias[oc] : 0.0f;

            for (int oh = 0; oh < H_out; oh++) {
                for (int ow = 0; ow < W_out; ow++) {
                    float sum = b;

                    for (int kh = 0; kh < KH; kh++) {
                        int ih = oh * Sy + kh * DH - pad_t;
                        if ((unsigned)ih >= (unsigned)H) continue;

                        for (int kw = 0; kw < KW; kw++) {
                            int iw = ow * Sx + kw * DW - pad_l;
                            if ((unsigned)iw >= (unsigned)W) continue;

                            /* input: [N, C, H, W]
                             * weight: [C_out, 1, KH, KW] */
                            int in_idx = ((n * C_in + ic) * H + ih) * W + iw;
                            int wt_idx = ((oc * 1 + 0) * KH + kh) * KW + kw;
                            sum += input[in_idx] * weight[wt_idx];
                        }
                    }

                    sum = ln_act_apply(sum, act);

                    int out_idx = ((n * C_out + oc) * H_out + oh) * W_out + ow;
                    output[out_idx] = sum;
                }
            }
        }
    }
}
