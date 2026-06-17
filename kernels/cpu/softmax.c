/**
 * softmax.c — LightNet Softmax kernel (float32)
 *
 * 计算：softmax(x_i) = exp(x_i - max) / sum(exp(x_j - max))
 * 支持 axis 参数（-1 = 最后一维，即默认）。
 *
 * 【已知限制】当 inner_size > 1 时（如对 [N,C,H,W] 的 dim=1 做 softmax），
 * 索引公式需要修正。当前实现覆盖 ONNX 最常见场景（分类任务输出）。
 */

#include "ln_kernel_utils.h"

void ln_kernel_softmax(const ln_engine_t*   ctx,
                       const ln_op_step_t*   step,
                       void* const*          inputs,
                       void* const*          outputs,
                       const void*           params)
{
    const ln_cpu_softmax_params_t* p = (const ln_cpu_softmax_params_t*)params;

    const float* __restrict in  = (const float*)inputs[0];
    float* __restrict out = (float*)outputs[0];
    if (!in || !out || !ctx) return;

    const ln_tensor_desc_t* desc = &ctx->tensor_descs[step->output_ids[0]];
    int ndim = ln_desc_ndim(desc);
    int total = ln_desc_numel(desc);

    /* 安全复制 shape 到局部对齐数组（避免 packed 结构体未对齐访问） */
    int32_t shape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(desc, shape);

    /* 决定 softmax 维度 */
    int axis = p ? p->axis : -1;
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim) axis = ndim - 1;

    /* 计算 outer_size 和 inner_size */
    int outer_size = 1;
    for (int d = 0; d < axis; d++) {
        if (shape[d] > 0) outer_size *= shape[d];
    }
    int axis_size = shape[axis];
    int inner_size = total / (outer_size * axis_size);

    /* 逐组计算 softmax */
    for (int o = 0; o < outer_size; o++) {
        for (int k = 0; k < inner_size; k++) {
            /* ---- 找最大值（数值稳定） ---- */
            float max_val = -1e30f;
            for (int a = 0; a < axis_size; a++) {
                int idx = (o * axis_size + a) * inner_size + k;
                if (in[idx] > max_val) max_val = in[idx];
            }

            /* ---- exp 求和 ---- */
            float sum_exp = 0.0f;
            for (int a = 0; a < axis_size; a++) {
                int idx = (o * axis_size + a) * inner_size + k;
                float e = expf(in[idx] - max_val);
                out[idx] = e;
                sum_exp += e;
            }

            /* ---- 归一化 ---- */
            if (sum_exp > 0.0f) {
                float inv = 1.0f / sum_exp;
                for (int a = 0; a < axis_size; a++) {
                    int idx = (o * axis_size + a) * inner_size + k;
                    out[idx] *= inv;
                }
            }
        }
    }
}
