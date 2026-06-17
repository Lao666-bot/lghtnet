/**
 * matmul.c — LightNet MatMul kernel（float32）
 *
 * 矩阵乘法：C = A × B^T  （默认 B 转置，与 ONNX MatMul 一致）
 *
 * 输入：
 *   inputs[0] = A  [M, K]
 *   inputs[1] = B  [N, K]  权重矩阵（以转置形式存储 / 或转置标志）
 *
 * 输出：
 *   outputs[0] = C  [M, N]
 *
 * 参数：ln_fc_params_t（与 FullyConnected 共享）
 *   - output_units = N
 *   - input 形状：A 为 [M, K]，B 为 [out_units, in_features] = [N, K]
 *
 * shape_infer: OP_MATMUL 与 OP_FULLY_CONNECTED 相同处理
 *   - N_out = N_in[0]
 *   - C_out = output_units（或从 B 形状推导）
 */

#include "ln_kernel_utils.h"

void ln_kernel_matmul(const ln_engine_t*   ctx,
                      const ln_op_step_t*   step,
                      void* const*          inputs,
                      void* const*          outputs,
                      const void*           params)
{
    const ln_fc_params_t* p = (const ln_fc_params_t*)params;

    const float* __restrict a = (const float*)inputs[0];
    const float* __restrict b = (const float*)inputs[1];  /* 权重 [N, K] */
    float* __restrict out = (float*)outputs[0];
    if (!a || !b || !out || !ctx) return;

    /* 形状 */
    int32_t ashape[LN_MAX_TENSOR_DIM];
    int32_t bshape[LN_MAX_TENSOR_DIM];
    int32_t oshape[LN_MAX_TENSOR_DIM];
    ln_desc_get_shape(&ctx->tensor_descs[step->input_ids[0]],  ashape);
    ln_desc_get_shape(&ctx->tensor_descs[step->input_ids[1]],  bshape);
    ln_desc_get_shape(&ctx->tensor_descs[step->output_ids[0]], oshape);

    /* A = [M, K], B = [N, K], C = [M, N] */
    int M = ashape[0] > 0 ? ashape[0] : 1;
    int K = ashape[1] > 0 ? ashape[1] : 1;

    /* 从 B 或 params 推断 N */
    int N = (p && p->output_units > 0) ? p->output_units : (bshape[0] > 0 ? bshape[0] : 1);
    /* 验证 B 的 K 维度 */
    int Kb = bshape[1] > 0 ? bshape[1] : 1;
    if (Kb != K) return;  /* 形状不兼容 */

    /* C = A × B^T，即 C[m][n] = sum_k(A[m][k] * B[n][k]) */
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += a[m * K + k] * b[n * K + k];
            }
            out[m * N + n] = sum;
        }
    }
}
