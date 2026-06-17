/**
 * ln_shape_infer.c — LightNet 计算图形状推断
 *
 * 按拓扑序遍历图节点，根据算子类型计算输出 tensor 的 shape 和 required_bytes。
 * PC 端编译器使用，嵌入式端不适用（依赖 malloc）。
 */

#include "ln_graph_ir.h"
#include "ln_op_meta.h"
#include "ln_op_params.h"
#include <string.h>
#include <stdio.h>

/* =========================================================
 * 辅助函数
 * ========================================================= */

/* 将 shape 从 src 复制到 dst */
static void copy_shape(int32_t* dst, const int32_t* src, int ndim)
{
    for (int d = 0; d < LN_MAX_DIMS; d++)
        dst[d] = (d < ndim) ? src[d] : -1;
}

/* 计算 nelem，遇到 0/-1 表示维度结束（用于非 4D tensor） */
static int64_t compute_nelem(const int32_t* shape)
{
    int64_t n = 1;
    for (int d = 0; d < LN_MAX_DIMS; d++) {
        if (shape[d] <= 0) return n;  /* trailing zero = end of valid dims */
        n *= shape[d];
    }
    return n;
}

/* =========================================================
 * 形状推断
 *
 * 策略：
 *   1. 先对输入 tensor 计算 required_bytes
 *   2. 按拓扑序遍历节点，根据 op 类型推断输出 shape
 *   3. 对输出 tensor 计算 required_bytes = nelem * elem_size
 *
 * 未实现形状推断的算子：保守地用 0 填充 shape（不做错误假设）
 * ========================================================= */

ln_status_t ln_graph_shape_infer(LnIRGraph* g)
{
    if (!g) return LN_ERR_NULL_PTR;

    /* === 第一遍：输入 tensor 的 required_bytes === */
    for (int i = 0; i < g->num_tensors; i++) {
        LnIRTensor* t = &g->tensors[i];
        if (t->is_input && !t->is_constant) {
            uint32_t elem_size = (uint32_t)ln_dtype_bytes((ln_dtype_t)t->dtype);
            if (elem_size == 0) elem_size = 4;
            int64_t nelem = compute_nelem(t->shape);
            t->required_bytes = (nelem > 0) ? (uint32_t)(nelem * elem_size) : 0;
        }
    }

    /* === 第二遍：按节点顺序（假设已拓扑排序）推断输出 shape === */
    int errors = 0;
    for (int i = 0; i < g->num_nodes; i++) {
        LnIRNode* n = &g->nodes[i];
        if (n->op == OP_NOP) continue;

        /* 获取第一个有效输入的 shape（大多数算子的参考） */
        int32_t in_shape[LN_MAX_DIMS] = {0};
        int     in_ndim = 0;
        {
            int first_in = -1;
            for (int j = 0; j < n->num_inputs; j++) {
                int iid = n->input_ids[j];
                if (iid >= 0 && iid < g->num_tensors) {
                    first_in = iid;
                    break;
                }
            }
            if (first_in >= 0) {
                LnIRTensor* it = &g->tensors[first_in];
                memcpy(in_shape, it->shape, sizeof(in_shape));
                for (int d = LN_MAX_DIMS - 1; d >= 0; d--) {
                    if (in_shape[d] > 0) { in_ndim = d + 1; break; }
                }
            }
        }

        /* 推断输出 shape */
        int32_t out_shape[LN_MAX_DIMS] = {0};
        int     out_ndim = 0;  (void)out_ndim;  /* 记录实际 ndim */

        switch (n->op) {

        /* ------ Elementwise: 输出 shape = 输入 shape ------ */
        case OP_RELU:
        case OP_RELU6:
        case OP_TANH:
        case OP_SIGMOID:
        case OP_CLIP:
        case OP_SOFTMAX:
        case OP_BATCHNORM:
        case OP_LEAKY_RELU:
        case OP_NOP:
            copy_shape(out_shape, in_shape, in_ndim);
            out_ndim = in_ndim;
            break;

        /* ------ Conv2D: N_out=N_in, C_out=output_channels, H/W 由公式计算 ------ */
        case OP_CONV2D:
        case OP_DEPTHWISE_CONV: {
            if (in_ndim < 4) { errors++; break; }
            const ln_conv2d_params_t* cp = LN_PARAMS(n, ln_conv2d_params_t);

            int kh = cp ? cp->kernel_h : 3;
            int kw = cp ? cp->kernel_w : 3;
            int sh = cp ? cp->stride_h : 1;
            int sw = cp ? cp->stride_w : 1;
            int ph = cp ? cp->pad_h : 0;
            int pw = cp ? cp->pad_w : 0;
            int oc = cp ? cp->output_channels : in_shape[1];

            /* N = batch */
            out_shape[0] = in_shape[0];
            /* C = 输出通道 */
            if (n->op == OP_DEPTHWISE_CONV)
                out_shape[1] = in_shape[1];  /* depthwise: C_in = C_out */
            else
                out_shape[1] = oc;
            /* H, W */
            out_shape[2] = (in_shape[2] > 0) ? (in_shape[2] - kh + 2 * ph) / sh + 1 : -1;
            out_shape[3] = (in_shape[3] > 0) ? (in_shape[3] - kw + 2 * pw) / sw + 1 : -1;
            out_ndim = 4;
            break;
        }

        /* ------ Pool2D: 类似 Conv2D ------ */
        case OP_POOL2D: {
            if (in_ndim < 4) { errors++; break; }
            const ln_pool2d_params_t* pp = LN_PARAMS(n, ln_pool2d_params_t);

            int kh = pp ? pp->kernel_h : 2;
            int kw = pp ? pp->kernel_w : 2;
            int sh = pp ? pp->stride_h : 2;
            int sw = pp ? pp->stride_w : 2;
            int ph = pp ? pp->pad_h : 0;
            int pw = pp ? pp->pad_w : 0;

            out_shape[0] = in_shape[0];
            out_shape[1] = in_shape[1];
            out_shape[2] = (in_shape[2] > 0) ? (in_shape[2] - kh + 2 * ph) / sh + 1 : -1;
            out_shape[3] = (in_shape[3] > 0) ? (in_shape[3] - kw + 2 * pw) / sw + 1 : -1;
            out_ndim = 4;
            break;
        }

        /* ------ GlobalAvgPool: [N,C,H,W] → [N,C,1,1] ------ */
        case OP_MEAN:
            if (in_ndim >= 2) {
                out_shape[0] = in_shape[0];
                out_shape[1] = in_shape[1];
                out_shape[2] = 1;
                out_shape[3] = 1;
                out_ndim = 4;
            }
            break;

        /* ------ FullyConnected: [N, in_features] → [N, output_units] ------ */
        case OP_FULLY_CONNECTED:
        case OP_MATMUL: {
            if (in_ndim < 2) { errors++; break; }
            const ln_fc_params_t* fp = LN_PARAMS(n, ln_fc_params_t);

            out_shape[0] = in_shape[0];
            if (fp && fp->output_units > 0) {
                out_shape[1] = fp->output_units;
            } else if (n->num_inputs >= 2 && n->input_ids[1] >= 0) {
                /* 从第二个输入（权重矩阵）推断输出维度 */
                int32_t* w_shape = g->tensors[n->input_ids[1]].shape;
                out_shape[1] = w_shape[0];  /* FC weight: [out_features, in_features] */
            } else {
                out_shape[1] = in_shape[1];  /* fallback */
            }
            out_ndim = 2;
            break;
        }

        /* ------ Add/Mul/Sub: broadcast，取各维度最大值 ------ */
        case OP_ADD:
        case OP_MUL: {
            int max_ndim = in_ndim;  (void)max_ndim;
            memcpy(out_shape, in_shape, sizeof(out_shape));
            for (int j = 1; j < n->num_inputs; j++) {
                int iid = n->input_ids[j];
                if (iid < 0) continue;
                LnIRTensor* it = &g->tensors[iid];
                for (int d = 0; d < LN_MAX_DIMS; d++) {
                    if (it->shape[d] > out_shape[d]) out_shape[d] = it->shape[d];
                }
            }
            for (int d = LN_MAX_DIMS - 1; d >= 0; d--) {
                if (out_shape[d] > 0) { out_ndim = d + 1; break; }
            }
            break;
        }

        /* ------ Reshape: 从 params 读取新 shape ------ */
        case OP_RESHAPE: {
            const ln_reshape_params_t* rp = LN_PARAMS(n, ln_reshape_params_t);
            if (rp && rp->ndim > 0 && rp->ndim <= LN_MAX_DIMS) {
                memcpy(out_shape, rp->new_shape, sizeof(out_shape));
                out_ndim = rp->ndim;
            } else {
                /* 无 params：保持输入 shape */
                copy_shape(out_shape, in_shape, in_ndim);
                out_ndim = in_ndim;
            }
            break;
        }

        /* ------ Transpose: 根据 perm 参数置换维度 ------ */
        case OP_TRANSPOSE: {
            const ln_transpose_params_t* tp = LN_PARAMS(n, ln_transpose_params_t);
            if (tp) {
                /* 使用 perm 参数指定的置换 */
                for (int d = 0; d < LN_MAX_DIMS; d++) {
                    int src = tp->perm[d];
                    if (src >= 0 && src < LN_MAX_DIMS)
                        out_shape[d] = in_shape[src];
                    else
                        out_shape[d] = in_shape[d];
                }
            } else {
                /* 无 perm：默认反序（ONNX 行为）*/
                for (int d = 0; d < in_ndim; d++)
                    out_shape[d] = in_shape[in_ndim - 1 - d];
            }
            out_ndim = in_ndim;
            break;
        }

        /* ------ Squeeze: 移除维度为 1 的轴 ------ */
        case OP_SQUEEZE: {
            const ln_squeeze_params_t* sp = LN_PARAMS(n, ln_squeeze_params_t);
            int squeeze_mask[LN_MAX_DIMS] = {0};
            int has_axes = 0;

            if (sp) {
                for (int i = 0; i < LN_MAX_DIMS; i++) {
                    if (sp->axes[i] >= 0) {
                        if (sp->axes[i] < LN_MAX_DIMS)
                            squeeze_mask[sp->axes[i]] = 1;
                        has_axes = 1;
                    }
                }
            }

            if (has_axes) {
                /* 按指定 axes 移除 */
                int od = 0;
                for (int d = 0; d < in_ndim; d++) {
                    if (!squeeze_mask[d])
                        out_shape[od++] = in_shape[d];
                }
                out_ndim = (od > 0) ? od : 1;
            } else {
                /* 无 axes：移除所有维度为 1 的轴 */
                int od = 0;
                for (int d = 0; d < in_ndim; d++) {
                    if (in_shape[d] != 1)
                        out_shape[od++] = in_shape[d];
                }
                out_ndim = (od > 0) ? od : 1;
            }
            break;
        }

        /* ------ Concat: 沿 axis 求和 ------ */
        case OP_CONCAT: {
            int axis = 1;  /* 默认沿 channel 维度 */
            const ln_concat_params_t* cp = LN_PARAMS(n, ln_concat_params_t);
            if (cp) axis = cp->axis;
            copy_shape(out_shape, in_shape, in_ndim);
            out_ndim = in_ndim;
            if (axis >= 0 && axis < LN_MAX_DIMS) {
                out_shape[axis] = 0;
                for (int j = 0; j < n->num_inputs; j++) {
                    int iid = n->input_ids[j];
                    if (iid >= 0) {
                        int val = g->tensors[iid].shape[axis];
                        out_shape[axis] += (val > 0) ? val : 0;
                    }
                }
            }
            break;
        }

        /* ------ MemCopy / Pad / Custom: 保持输入 shape ------ */
        case OP_MEMCOPY:
        case OP_PAD:
        case OP_CUSTOM:
            copy_shape(out_shape, in_shape, in_ndim);
            out_ndim = in_ndim;
            break;

        /* ------ Slice: starts/ends 计算输出 shape ------ */
        case OP_SLICE: {
            const ln_slice_params_t* sp = LN_PARAMS(n, ln_slice_params_t);
            if (sp) {
                for (int d = 0; d < LN_MAX_DIMS; d++) {
                    int ax = (sp->axes[d] >= 0) ? sp->axes[d] : d;
                    if (ax < 0 || ax >= LN_MAX_DIMS) continue;
                    int st = sp->starts[ax];
                    int ed = sp->ends[ax];
                    int step = sp->steps[ax] > 0 ? sp->steps[ax] : 1;
                    if (st < 0) st = (in_shape[ax] > 0) ? in_shape[ax] + st : 0;
                    if (ed <= 0) ed = (in_shape[ax] > 0) ? in_shape[ax] + ed : 0;
                    int sz = (ed - st + step - 1) / step;
                    out_shape[ax] = (sz > 0) ? sz : 1;
                }
            } else {
                copy_shape(out_shape, in_shape, in_ndim);
            }
            out_ndim = in_ndim;
            break;
        }

        /* ------ Split: 沿轴均分 ------ */
        case OP_SPLIT: {
            const ln_split_params_t* sp = LN_PARAMS(n, ln_split_params_t);
            int axis = sp ? sp->axis : 0;
            int num = sp ? sp->num_outputs : 1;
            copy_shape(out_shape, in_shape, in_ndim);
            out_ndim = in_ndim;
            if (axis >= 0 && axis < LN_MAX_DIMS && num > 1 && in_shape[axis] > 0) {
                out_shape[axis] = in_shape[axis] / num;
            }
            break;
        }

        /* ------ Gemm: 复用 FC shape infer（输出 [M, N]）------ */
        case OP_GEMM: {
            /* Gemm: C = alpha*A*B + beta*C
             * A: [M, K], B: [N, K]（或 [K, N] 取决于 transB）
             * 输出: [M, N]
             * 默认 transB=1（B 为转置形式，与 FC 一致） */
            if (in_ndim < 2) { errors++; break; }
            out_shape[0] = in_shape[0];  /* M = A 的行数 */
            if (n->num_inputs >= 2 && n->input_ids[1] >= 0) {
                int32_t* w_shape = g->tensors[n->input_ids[1]].shape;
                out_shape[1] = w_shape[0];  /* N = B 的行数（B 以转置形式存储） */
            } else {
                out_shape[1] = in_shape[1];
            }
            out_ndim = 2;
            break;
        }

        /* ------ Gather: 沿轴收集 ------ */
        case OP_GATHER: {
            const ln_gather_params_t* gp = LN_PARAMS(n, ln_gather_params_t);
            int axis = gp ? gp->axis : 0;
            if (axis >= 0 && axis < LN_MAX_DIMS) {
                copy_shape(out_shape, in_shape, in_ndim);
                /* 查询 indices 的大小（inputs[1]） */
                if (n->num_inputs >= 2 && n->input_ids[1] >= 0) {
                    int32_t* idx_shape = g->tensors[n->input_ids[1]].shape;
                    if (idx_shape[0] > 0)
                        out_shape[axis] = idx_shape[0];
                }
                out_ndim = in_ndim;
            } else {
                copy_shape(out_shape, in_shape, in_ndim);
                out_ndim = in_ndim;
            }
            break;
        }

        /* ------ 未知算子：保守复制输入 shape ------ */
        default:
            copy_shape(out_shape, in_shape, in_ndim);
            out_ndim = in_ndim;
            break;
        }

        /* 将推断出的 shape 写入输出 tensor */
        for (int j = 0; j < n->num_outputs; j++) {
            int oid = n->output_ids[j];
            if (oid < 0 || oid >= g->num_tensors) continue;
            LnIRTensor* ot = &g->tensors[oid];
            memcpy(ot->shape, out_shape, sizeof(ot->shape));
            /* 计算 required_bytes */
            int64_t nelem = compute_nelem(out_shape);
            if (nelem > 0) {
                uint32_t elem_size = (uint32_t)ln_dtype_bytes((ln_dtype_t)ot->dtype);
                if (elem_size == 0) elem_size = 4;
                ot->required_bytes = (uint32_t)(nelem * elem_size);
            } else {
                ot->required_bytes = 0;
            }
        }
    }

    return (errors > 0) ? LN_ERR_SHAPE_INFER : LN_OK;
}
