/**
 * ln_kernel_utils.h — LightNet CPU kernel 共享工具
 *
 * 提供所有 kernel 共用的内联工具：张量形状读取、元素数计算、偏移计算。
 * 纯头文件，零依赖（除 ln_types.h），无需链接。
 */

#ifndef LN_KERNEL_UTILS_H
#define LN_KERNEL_UTILS_H

#include "../../include/ln_types.h"
#include "../../include/ln_op_params.h"   /* 共享参数结构体：Concat/Transpose/Squeeze */
#include <string.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================
 * Kernel 参数结构体（与 onnx_to_ln.py 打包格式严格一致）
 *
 * 设计原则：
 *   - 不含 PC 端 ops 头文件的复杂结构（ln_ops_conv.h 等）
 *   - 每个字段与 Python struct.pack 格式字节级一致
 *   - 利用 #pragma pack(1)（由 ln_types.h 已激活）
 * ========================================================= */

/*
 * Conv2D: struct.pack("<IIIIIIIIIIIIIBB2B",
 *     in_ch, out_ch, kh, kw, sh, sw,
 *     pad_t, pad_b, pad_l, pad_r,
 *     dil_h, dil_w, groups, fused_act, auto_pad, 0, 0)
 */
typedef struct {
    uint32_t in_channels;
    uint32_t out_channels;
    uint32_t kernel_h, kernel_w;
    uint32_t stride_h, stride_w;
    uint32_t pad_t, pad_b;           /* ONNX pads[0], pads[2] (top/bottom) */
    uint32_t pad_l, pad_r;           /* ONNX pads[1], pads[3] (left/right) */
    uint32_t dilation_h, dilation_w; /* 默认 1 */
    uint32_t groups;
    uint8_t  fused_activation;       /* 0=none, 1=relu, 2=relu6 */
    uint8_t  auto_pad;               /* 0=NOTSET, 1=VALID, 2=SAME_UPPER, 3=SAME_LOWER */
    uint8_t  _pad[2];
} ln_cpu_conv2d_params_t;            /* sizeof == 56 */

/*
 * Pool2D: struct.pack("<IIIIIIIIIIIBB2B",
 *     pool_type, kh, kw, sh, sw,
 *     pad_t, pad_b, pad_l, pad_r,
 *     dil_h, dil_w, ceil_mode, auto_pad, 0, 0)
 */
typedef struct {
    uint32_t pool_type;              /* 0=MAX, 1=AVG, 2=L2 */
    uint32_t kernel_h, kernel_w;
    uint32_t stride_h, stride_w;
    uint32_t pad_t, pad_b;           /* ONNX pads[0], pads[2] */
    uint32_t pad_l, pad_r;           /* ONNX pads[1], pads[3] */
    uint32_t dilation_h, dilation_w; /* 默认 1 */
    uint8_t  ceil_mode;              /* 0=floor, 1=ceil */
    uint8_t  auto_pad;               /* 0=NOTSET, 1=VALID, 2=SAME_UPPER, 3=SAME_LOWER */
    uint8_t  _pad[2];
} ln_cpu_pool2d_params_t;            /* sizeof == 48 */

/*
 * FullyConnected: struct.pack("<IIffBB2B",
 *     in_f, out_f, alpha, beta, transB, transA, 0, 0)
 */
typedef struct {
    uint32_t in_features;
    uint32_t out_features;
    float    alpha;                  /* ONNX Gemm alpha，默认 1.0 */
    float    beta;                   /* ONNX Gemm beta，默认 1.0 */
    uint8_t  transpose_weight;       /* transB in ONNX Gemm */
    uint8_t  transpose_input;        /* transA in ONNX Gemm */
    uint8_t  _pad[2];
} ln_cpu_fc_params_t;                /* sizeof == 20 */

/* Softmax: struct.pack("<i", axis) */
typedef struct {
    int32_t axis;
} ln_cpu_softmax_params_t;           /* sizeof == 4 */

/* Transpose / Squeeze / Concat — 使用共享的 ln_op_params.h 中定义 */

/* GlobalAveragePool: 无参数，kernel 从 input shape 推导 */

/* =========================================================
 * 编译时对齐安全检查（ARM 未对齐访问防御）
 *
 * 确保 packed 结构体中 4 字节字段在 4 字节边界上。
 * 若编译失败并报 "size of array 'LN_CHECK_xxx' is negative"，
 * 说明结构体字段顺序被修改导致未对齐，需修正布局。
 * ========================================================= */
#ifndef LN_CHECK_ALIGNED
#define LN_CHECK_ALIGNED(struct_type, field) \
    typedef char LN_CHECK_##struct_type##_##field##_align[ \
        (offsetof(struct_type, field) % sizeof(((struct_type*)0)->field) == 0) ? 1 : -1 \
    ]
#endif

/* Conv2D params: 14 个 uint32_t + 末尾 uint8_t，所有 uint32_t 必须对齐 */
LN_CHECK_ALIGNED(ln_cpu_conv2d_params_t, in_channels);
LN_CHECK_ALIGNED(ln_cpu_conv2d_params_t, out_channels);
LN_CHECK_ALIGNED(ln_cpu_conv2d_params_t, kernel_h);
LN_CHECK_ALIGNED(ln_cpu_conv2d_params_t, stride_h);
LN_CHECK_ALIGNED(ln_cpu_conv2d_params_t, pad_t);
LN_CHECK_ALIGNED(ln_cpu_conv2d_params_t, dilation_h);
LN_CHECK_ALIGNED(ln_cpu_conv2d_params_t, groups);

/* Pool2D params: 类似布局 */
LN_CHECK_ALIGNED(ln_cpu_pool2d_params_t, kernel_h);
LN_CHECK_ALIGNED(ln_cpu_pool2d_params_t, stride_h);
LN_CHECK_ALIGNED(ln_cpu_pool2d_params_t, pad_t);
LN_CHECK_ALIGNED(ln_cpu_pool2d_params_t, dilation_h);

/* FC params: float 字段在 uint32_t 之后 */
LN_CHECK_ALIGNED(ln_cpu_fc_params_t, in_features);
LN_CHECK_ALIGNED(ln_cpu_fc_params_t, alpha);

/* =========================================================
 * 基础宏（嵌入式端无 ln_common.h，在此重复定义）
 * ========================================================= */
#ifndef LN_MIN
#define LN_MIN(a,b)  ((a)<(b)?(a):(b))
#endif
#ifndef LN_MAX
#define LN_MAX(a,b)  ((a)>(b)?(a):(b))
#endif
#ifndef LN_ALIGN_UP
#define LN_ALIGN_UP(x,a)  (((x)+(a)-1)&~((a)-1))
#endif

/* =========================================================
 * 张量形状读取（辅助函数，基于 ln_desc_get_shape 结果操作）
 * ========================================================= */

/* ln_desc_get_shape() / ln_desc_ndim() / ln_desc_numel()
 * 已统一定义在 include/ln_types.h，所有模块共用。 */

/** 从已经 memcpy 出的 shape 数组读取有效维度数 */
static inline int ln_shape_ndim(const int32_t shape[LN_MAX_TENSOR_DIM]) {
    int ndim = 0;
    for (int i = 0; i < LN_MAX_TENSOR_DIM; i++) {
        if (shape[i] <= 0) break;
        ndim++;
    }
    return ndim > 0 ? ndim : 1;
}

/** 从已经 memcpy 出的 shape 数组计算元素总数 */
static inline int32_t ln_shape_numel(const int32_t shape[LN_MAX_TENSOR_DIM]) {
    int32_t n = 1;
    for (int i = 0; i < LN_MAX_TENSOR_DIM; i++) {
        if (shape[i] > 0) n *= shape[i];
    }
    return n;
}

/* =========================================================
 * 安全访问 packed 结构体成员（避免 -Waddress-of-packed-member）
 *
 * 以下辅助函数都属于 ln_types.h，此处仅保留 kernel 特有的工具。
 * ========================================================= */

/* ln_desc_required_bytes() / ln_desc_const_offset() / ln_desc_get_shape()
 * / ln_desc_ndim() / ln_desc_numel() 已统一定义在 ln_types.h */

/** 将 N 维坐标展平为线性索引（NCHW 布局） */
static inline int32_t ln_idx_nchw(int32_t n, int32_t c, int32_t h, int32_t w,
                                   int32_t C, int32_t H, int32_t W) {
    (void)C; /* C 不参与 N* 的乘法 */
    return ((n * C + c) * H + h) * W + w;
}

/* =========================================================
 * 激活函数（内联，被 Conv/FC 等 fused 调用）
 * ========================================================= */

static inline float ln_act_apply(float x, uint8_t act_type) {
    switch (act_type) {
        case 1: return x > 0.0f ? x : 0.0f;           /* RELU */
        case 2: return LN_MIN(LN_MAX(x, -1.0f), 1.0f); /* RELU_N1_TO_1 */
        case 3: return LN_MIN(LN_MAX(x, 0.0f), 6.0f);  /* RELU6 */
        case 4: return tanhf(x);                        /* TANH */
        default: return x;                              /* NONE */
    }
}

#ifdef __cplusplus
}
#endif

#endif /* LN_KERNEL_UTILS_H */
