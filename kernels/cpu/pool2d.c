/**
 * pool2d.c — LightNet MaxPool2D / AvgPool2D CPU kernel (float32, NCHW)
 *
 * v3 变化：支持非对称 padding、dilation、ceil_mode。
 */

#include "ln_kernel_utils.h"

void ln_kernel_pool2d(const ln_engine_t*   ctx,
                      const ln_op_step_t*   step,
                      void* const*          inputs,
                      void* const*          outputs,
                      const void*           params)
{
    const ln_cpu_pool2d_params_t* p = (const ln_cpu_pool2d_params_t*)params;
    if (!p || !ctx) return;

    const float* __restrict input  = (const float*)inputs[0];
    float* __restrict output = (float*)outputs[0];
    if (!input || !output) return;

    /* 获取输入/输出形状 */
    const ln_tensor_desc_t* desc_in  = &ctx->tensor_descs[step->input_ids[0]];
    const ln_tensor_desc_t* desc_out = &ctx->tensor_descs[step->output_ids[0]];

    /* 安全复制 shape 到局部对齐数组（避免 packed 结构体未对齐访问） */
    int32_t ishape[LN_MAX_TENSOR_DIM];
    int32_t oshape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(desc_in, ishape);
    ln_desc_get_shape(desc_out, oshape);

    int N     = ishape[0] > 0 ? ishape[0] : 1;
    int C     = ishape[1];
    int H     = ishape[2];
    int W     = ishape[3];
    int H_out = oshape[2];
    int W_out = oshape[3];

    int KH    = (int)p->kernel_h;
    int KW    = (int)p->kernel_w;
    int Sy    = (int)p->stride_h;
    int Sx    = (int)p->stride_w;

    /* 非对称 padding */
    int pad_t = (int)p->pad_t;
    int pad_b = (int)p->pad_b;
    int pad_l = (int)p->pad_l;
    int pad_r = (int)p->pad_r;

    int DH    = (int)p->dilation_h;
    int DW    = (int)p->dilation_w;

    int is_maxpool = (p->pool_type == 0);  /* 0=MAX, 1=AVG */
    int ceil       = p->ceil_mode;

    /* 若 ceil_mode=1，from_bottom/from_right 的越界检查需要调整 */
    (void)ceil;   /* 输出形状由 onnx_to_ln.py 预先计算好，kernel 只需读 desc_out */
    (void)pad_b;  /* 只有 pad_t/pad_l 参与 ih/iw 计算；pad_b/pad_r 决定尺寸 */
    (void)pad_r;

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            for (int oh = 0; oh < H_out; oh++) {
                for (int ow = 0; ow < W_out; ow++) {
                    float val;
                    if (is_maxpool) {
                        val = -1e30f;
                    } else {
                        val = 0.0f;
                    }
                    int count = 0;

                    for (int kh = 0; kh < KH; kh++) {
                        int ih = oh * Sy + kh * DH - pad_t;
                        if ((unsigned)ih >= (unsigned)H) continue;

                        for (int kw = 0; kw < KW; kw++) {
                            int iw = ow * Sx + kw * DW - pad_l;
                            if ((unsigned)iw >= (unsigned)W) continue;

                            float v = input[ln_idx_nchw(n, c, ih, iw, C, H, W)];
                            if (is_maxpool) {
                                if (v > val) val = v;
                            } else {
                                val += v;
                                count++;
                            }
                        }
                    }

                    if (!is_maxpool && count > 0) val /= (float)count;
                    output[ln_idx_nchw(n, c, oh, ow, C, H_out, W_out)] = val;
                }
            }
        }
    }
}
