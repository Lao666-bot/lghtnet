/**
 * ln_op_params.h — LightNet 算子参数结构体定义（共享）
 *
 * 这些结构体用于算子参数的二进制序列化和反序列化。
 * PC 端（编译/优化/codegen）和嵌入式端（CPU kernel 运行时）共用。
 *
 * 与 kernels/cpu/ln_kernel_utils.h 中 ln_cpu_*_params_t 的关系：
 *   - 本文件：序列化格式的最小/标准布局（与 Python onnx_to_ln.py 对齐）
 *   - ln_cpu_*_params_t：CPU kernel 运行时使用的扩展布局（包含 in/out_channels、
 *     pad_t/b/l/r 等推导字段），由 kernel 从标准布局解包得来
 *
 * 涉及 onnx_to_ln.py 需更新的结构体变更必须在此文件中同步。
 *
 * 自定义算子：按需在此追加参数结构体，并在 ln_op_meta.c 中注册即可。
 */

#ifndef LN_OP_PARAMS_H
#define LN_OP_PARAMS_H

#include <stdint.h>
#include "ln_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Conv2D / DepthwiseConv (32 bytes) ---- */
typedef struct {
    int32_t kernel_h, kernel_w;
    int32_t stride_h, stride_w;
    int32_t pad_h, pad_w;
    int32_t groups;
    int32_t output_channels;
} ln_conv2d_params_t;

/* ---- Pool2D (24 bytes) ---- */
typedef struct {
    int32_t kernel_h, kernel_w;
    int32_t stride_h, stride_w;
    int32_t pad_h, pad_w;
} ln_pool2d_params_t;

/* ---- FullyConnected / MatMul (4 bytes) ---- */
typedef struct {
    int32_t output_units;
} ln_fc_params_t;

/* ---- Reshape (20 bytes) ---- */
typedef struct {
    int32_t new_shape[LN_MAX_DIMS];
    int32_t ndim;
} ln_reshape_params_t;

/* ---- Concat (4 bytes) ---- */
typedef struct {
    int32_t axis;
} ln_concat_params_t;

/* ---- Transpose (16 bytes) ---- */
typedef struct {
    int32_t perm[LN_MAX_DIMS];
} ln_transpose_params_t;

/* ---- Squeeze (16 bytes) ---- */
typedef struct {
    int32_t axes[LN_MAX_DIMS];
} ln_squeeze_params_t;

/* ---- Clip (8 bytes) ---- */
typedef struct {
    float min;
    float max;
} ln_clip_params_t;

/* ---- BatchNorm (4 bytes) ---- */
typedef struct {
    float epsilon;
} ln_batchnorm_params_t;

/* ---- Pad (20 bytes) ---- */
typedef struct {
    int32_t pad_top;
    int32_t pad_bottom;
    int32_t pad_left;
    int32_t pad_right;
    int32_t mode;    /* 0=constant, 1=reflect, 2=edge */
} ln_pad_params_t;

/* ---- Slice (68 bytes) ---- */
typedef struct {
    int32_t starts[LN_MAX_DIMS];   /* 起始索引 */
    int32_t ends[LN_MAX_DIMS];     /* 结束索引（exclusive） */
    int32_t axes[LN_MAX_DIMS];      /* 切分的轴，-1=全部 */
    int32_t steps[LN_MAX_DIMS];    /* 步长，0=默认为1 */
} ln_slice_params_t;

/* ---- Split (8 bytes) ---- */
typedef struct {
    int32_t axis;           /* 分割轴 */
    int32_t num_outputs;    /* 输出份数 */
    int32_t split_sizes[LN_MAX_DIMS]; /* 每份大小，0=均分 */
} ln_split_params_t;

/* ---- LeakyReLU (4 bytes) ---- */
typedef struct {
    float alpha;            /* 负半轴斜率，默认 0.01 */
} ln_leaky_relu_params_t;

/* ---- Gather (4 bytes) ---- */
typedef struct {
    int32_t axis;           /* 收集轴 */
} ln_gather_params_t;

#ifdef __cplusplus
}
#endif

#endif /* LN_OP_PARAMS_H */
