/**
 * conv2d_int8.c — INT8 Conv2D kernel (symmetric quantization)
 *
 * 量化方案（MVP，无校准）：
 *   input:  int8, scale = s_in,  zp = 0
 *   weight: int8, scale = s_w,   zp = 0  (PC 端量化)
 *   bias:   int32, scale = s_in * s_w
 *   output: int8, scale = s_out, zp = 0
 *
 * 计算：int32 accum = Σ(int8_in * int8_w) + bias
 *        int8_out = saturate(round(accum * M), -128, 127)
 *        其中 M = (s_in * s_w) / s_out  ← 通过 multiply+shift 近似
 *
 * 注意：未采用 conv2d.c 的 IC tiling 优化。
 * 原因：int8 输出无法直接存储 int32 部分和（需要 4x 临时空间），
 * 在 MCU 有限的 SRAM 下得不偿失。INT8 数据本身更紧凑（1B vs 4B），
 * 缓存命中率本就优于 float32。
 */

#include "ln_kernel_utils.h"
#include <stdint.h>

#define INT8_MIN  (-128)
#define INT8_MAX   127

static void requantize_int32_to_int8(int32_t val,
                                      int32_t multiplier,
                                      int     shift,
                                      int8_t* out)
{
    int64_t v = (int64_t)val * multiplier;
    v = (v + (1LL << (shift - 1))) >> shift;  /* round */
    if (v > INT8_MAX) v = INT8_MAX;
    if (v < INT8_MIN) v = INT8_MIN;
    *out = (int8_t)v;
}

void ln_kernel_conv2d_int8(const ln_engine_t*   ctx,
                            const ln_op_step_t*   step,
                            void* const*          inputs,
                            void* const*          outputs,
                            const void*           params)
{
    const ln_cpu_conv2d_params_t* p = (const ln_cpu_conv2d_params_t*)params;
    if (!p || !ctx) return;

    const int8_t*  __restrict input  = (const int8_t*)inputs[0];
    const int8_t*  __restrict weight = (const int8_t*)inputs[1];
    const int32_t* __restrict bias_i32 = (const int32_t*)inputs[2];
    int8_t*  __restrict output = (int8_t*)outputs[0];
    if (!input || !weight || !output) return;

    int16_t tid_in  = step->input_ids[0];
    int16_t tid_out = step->output_ids[0];
    int16_t tid_w   = step->input_ids[1];

    const ln_tensor_desc_t* desc_in  = (tid_in  >= 0) ? &ctx->tensor_descs[tid_in]  : NULL;
    const ln_tensor_desc_t* desc_out = (tid_out >= 0) ? &ctx->tensor_descs[tid_out] : NULL;
    const ln_tensor_desc_t* desc_w   = (tid_w   >= 0) ? &ctx->tensor_descs[tid_w]   : NULL;
    if (!desc_in || !desc_out || !desc_w) return;

    int32_t ishape[LN_MAX_TENSOR_DIM], oshape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(desc_in,  ishape);
    ln_desc_get_shape(desc_out, oshape);

    int N     = ishape[0] > 0 ? ishape[0] : 1;
    int C_in  = ishape[1];
    int H     = ishape[2];
    int W     = ishape[3];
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

    /* 量化参数 */
    float s_in  = desc_in->scale;
    float s_w   = desc_w->scale;
    float s_out = desc_out->scale;
    if (s_out <= 0.0f) s_out = s_in * s_w;

    /* 计算 requant multiplier = (s_in * s_w) / s_out, 转为定点 multiply+shift */
    double M        = (double)s_in * (double)s_w / (double)s_out;
    int    shift    = 0;
    while (M < 0.5 && shift < 31) { M *= 2.0; shift++; }
    int32_t multiplier = (int32_t)(M * (1LL << 31) + 0.5);

    for (int n = 0; n < N; n++) {
        for (int oc = 0; oc < C_out; oc++) {
            int32_t bias_val = bias_i32 ? bias_i32[oc] : 0;

            for (int oh = 0; oh < H_out; oh++) {
                for (int ow = 0; ow < W_out; ow++) {
                    int32_t sum = bias_val;

                    for (int ic = 0; ic < C_in; ic++) {
                        for (int kh = 0; kh < KH; kh++) {
                            int ih = oh * Sy + kh * DH - pad_t;
                            if ((unsigned)ih >= (unsigned)H) continue;

                            for (int kw = 0; kw < KW; kw++) {
                                int iw = ow * Sx + kw * DW - pad_l;
                                if ((unsigned)iw >= (unsigned)W) continue;

                                int in_idx  = ln_idx_nchw(n, ic, ih, iw, C_in, H, W);
                                int wt_idx  = ((oc * C_in + ic) * KH + kh) * KW + kw;
                                sum += (int32_t)input[in_idx] * (int32_t)weight[wt_idx];
                            }
                        }
                    }

                    int out_idx = ln_idx_nchw(n, oc, oh, ow, C_out, H_out, W_out);
                    requantize_int32_to_int8(sum, multiplier, shift, &output[out_idx]);
                }
            }
        }
    }
}
