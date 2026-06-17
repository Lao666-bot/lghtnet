/**
 * pad.c — LightNet Pad kernel（float32）
 *
 * 支持 constant 模式零填充。ONNX Pad 的 pads 顺序为 [top, left, bottom, right]
 * 按 NCHW 含义：在 H 的上下、W 的左右各加对应数量的零。
 *
 * shape_infer: OP_PAD 为透明传递（输出 shape = 输入 shape，由 ONNX 侧已有 padding 大小推导）。
 */

#include "ln_kernel_utils.h"
#include <string.h>

void ln_kernel_pad(const ln_engine_t*   ctx,
                   const ln_op_step_t*   step,
                   void* const*          inputs,
                   void* const*          outputs,
                   const void*           params)
{
    const ln_pad_params_t* p = (const ln_pad_params_t*)params;

    const float* __restrict in  = (const float*)inputs[0];
    float* __restrict out = (float*)outputs[0];
    if (!in || !out || !ctx) return;

    /* 获取输出形状（已含 padding） */
    int32_t oshape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(&ctx->tensor_descs[step->output_ids[0]], oshape);

    int N = oshape[0] > 0 ? oshape[0] : 1;
    int C = oshape[1] > 0 ? oshape[1] : 1;
    int H = oshape[2] > 0 ? oshape[2] : 1;
    int W = oshape[3] > 0 ? oshape[3] : 1;

    /* 获取输入形状（不含 padding） */
    int32_t ishape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(&ctx->tensor_descs[step->input_ids[0]], ishape);

    int Hin = ishape[2] > 0 ? ishape[2] : 1;
    int Win = ishape[3] > 0 ? ishape[3] : 1;

    /* padding 参数 */
    int p_t = p ? (int)p->pad_top    : 0;
    int p_l = p ? (int)p->pad_left   : 0;
    (void)p_t; /* 通过 hi + p_t, wi + p_l 间接使用 */
    (void)p_l;

    /* 输出先全部清零 */
    int nelem = N * C * H * W;
    memset(out, 0, nelem * sizeof(float));

    /* 将输入数据复制到输出中的正确位置（跳过 padding 区域）*/
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            for (int hi = 0; hi < Hin; hi++) {
                int ho = hi + p_t;
                if (ho < 0 || ho >= H) continue;

                float*       dst_row = out + ((n * C + c) * H + ho) * W;
                const float* src_row = in  + ((n * C + c) * Hin + hi) * Win;

                for (int wi = 0; wi < Win; wi++) {
                    int wo = wi + p_l;
                    if (wo < 0 || wo >= W) continue;
                    dst_row[wo] = src_row[wi];
                }
            }
        }
    }
}
