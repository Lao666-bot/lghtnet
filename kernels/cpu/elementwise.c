/**
 * elementwise.c — LightNet 逐元素运算 kernel（float32）
 *
 * 支持：Add (OP_ADD=1), Mul (OP_MUL=9)
 * 完整支持 NumPy 风格广播（右对齐，维度 1 可广播）。
 *
 * 广播规则（与 PC 端 ln_shape_infer.c 的 Add/Mul case 对齐）：
 *   - 输出形状 = 各输入对应维度的最大值
 *   - 输入某维度 = 1 时，该维度读取索引恒为 0（广播）
 *   - 输入某维度 = 输出维度时，读取索引 = 输出索引
 */

#include "ln_kernel_utils.h"

/* =========================================================
 * 广播辅助
 * ========================================================= */

/**
 * 右对齐 shape 到 4 维（NumPy 风格）
 *
 * 框架中 shape[] 的前 ndim 项有效，未使用项 <= 0。
 * 右对齐后返回逻辑 4 维 NCHW 形状：
 *   1D [W]         → [1, 1, 1, W]
 *   2D [H, W]      → [1, 1, H, W]
 *   3D [C, H, W]   → [1, C, H, W]
 *   4D [N, C, H, W]→ [N, C, H, W]（不变）
 */
static inline void align_r(const int32_t shape[4],
                                int ndim,
                                int32_t aligned[4])
{
    if (ndim <= 0) ndim = 1;
    int pad = 4 - ndim;
    for (int i = 0; i < pad; i++) aligned[i] = 1;
    for (int i = 0; i < ndim; i++) aligned[pad + i] = shape[i];
}

/** 从 4 维 NCHW 坐标计算平坦索引 */
static inline int32_t idx_nchw_4d(int32_t n, int32_t c,
                                     int32_t h, int32_t w,
                                     const int32_t shape[4])
{
    return ((n * shape[1] + c) * shape[2] + h) * shape[3] + w;
}

/* =========================================================
 * 通用广播循环宏
 *
 * 展开为 4 层嵌套循环，按广播规则计算 a/b 索引。
 * 使用宏避免函数调用开销，同时保持 Add/Mul 代码复用。
 *
 * 参数：
 *   OP      操作表达式，如 (a_val + b_val)
 *   A_SHP   int32_t[4] 已右对齐的 A 形状
 *   B_SHP   int32_t[4] 已右对齐的 B 形状
 *   O_SHP   int32_t[4] 已右对齐的输出形状
 *   A       const float*
 *   B       const float*
 *   OUT     float*
 * ========================================================= */
#define ELEM_BROADCAST_LOOP(OP, A_SHP, B_SHP, O_SHP, A, B, OUT) \
    do { \
        for (int32_t n = 0; n < (O_SHP)[0]; n++) { \
            int32_t an = (A_SHP)[0] == 1 ? 0 : n; \
            int32_t bn = (B_SHP)[0] == 1 ? 0 : n; \
            for (int32_t c = 0; c < (O_SHP)[1]; c++) { \
                int32_t ac = (A_SHP)[1] == 1 ? 0 : c; \
                int32_t bc = (B_SHP)[1] == 1 ? 0 : c; \
                for (int32_t h = 0; h < (O_SHP)[2]; h++) { \
                    int32_t ah = (A_SHP)[2] == 1 ? 0 : h; \
                    int32_t bh = (B_SHP)[2] == 1 ? 0 : h; \
                    int32_t a_base = idx_nchw_4d(an, ac, ah, 0, (A_SHP)); \
                    int32_t b_base = idx_nchw_4d(bn, bc, bh, 0, (B_SHP)); \
                    int32_t o_base = idx_nchw_4d(n,  c,  h, 0, (O_SHP)); \
                    for (int32_t w = 0; w < (O_SHP)[3]; w++) { \
                        int32_t aw = (A_SHP)[3] == 1 ? 0 : w; \
                        int32_t bw = (B_SHP)[3] == 1 ? 0 : w; \
                        (OUT)[o_base + w] = (float)(OP); \
                    } \
                } \
            } \
        } \
    } while (0)

/* =========================================================
 *  exported kernel 函数
 * ========================================================= */

/* ---- Add（支持广播）---- */
void ln_kernel_add(const ln_engine_t*   ctx,
                   const ln_op_step_t*   step,
                   void* const*          inputs,
                   void* const*          outputs,
                   const void*           params)
{
    (void)params;
    const float* a = (const float*)inputs[0];
    const float* b = (const float*)inputs[1];
    float*       out = (float*)outputs[0];
    if (!a || !b || !out || !ctx) return;

    int32_t shape_a[4], shape_b[4], shape_out[4];
    ln_desc_get_shape(&ctx->tensor_descs[step->input_ids[0]], shape_a);
    ln_desc_get_shape(&ctx->tensor_descs[step->input_ids[1]], shape_b);
    ln_desc_get_shape(&ctx->tensor_descs[step->output_ids[0]], shape_out);

    /* 右对齐（处理 ndim < 4 的情况）*/
    int32_t a_aligned[4], b_aligned[4], out_aligned[4];
    align_r(shape_a,   ln_shape_ndim(shape_a),   a_aligned);
    align_r(shape_b,   ln_shape_ndim(shape_b),   b_aligned);
    align_r(shape_out, ln_shape_ndim(shape_out), out_aligned);

    ELEM_BROADCAST_LOOP(a[a_base + aw] + b[b_base + bw],
                          a_aligned, b_aligned, out_aligned,
                          a, b, out);
}

/* ---- Mul（支持广播）---- */
void ln_kernel_mul(const ln_engine_t*   ctx,
                   const ln_op_step_t*   step,
                   void* const*          inputs,
                   void* const*          outputs,
                   const void*           params)
{
    (void)params;
    const float* a = (const float*)inputs[0];
    const float* b = (const float*)inputs[1];
    float*       out = (float*)outputs[0];
    if (!a || !b || !out || !ctx) return;

    int32_t shape_a[4], shape_b[4], shape_out[4];
    ln_desc_get_shape(&ctx->tensor_descs[step->input_ids[0]], shape_a);
    ln_desc_get_shape(&ctx->tensor_descs[step->input_ids[1]], shape_b);
    ln_desc_get_shape(&ctx->tensor_descs[step->output_ids[0]], shape_out);

    int32_t a_aligned[4], b_aligned[4], out_aligned[4];
    align_r(shape_a,   ln_shape_ndim(shape_a),   a_aligned);
    align_r(shape_b,   ln_shape_ndim(shape_b),   b_aligned);
    align_r(shape_out, ln_shape_ndim(shape_out), out_aligned);

    ELEM_BROADCAST_LOOP(a[a_base + aw] * b[b_base + bw],
                          a_aligned, b_aligned, out_aligned,
                          a, b, out);
}
