/**
 * ln_op_meta.c — LightNet 算子元数据注册表实现
 *
 * 按 opcode 枚举值索引。
 * 修改此文件以添加新的内置算子元数据。
 *
 * 自定义算子：将 OP_CUSTOM 的 params_size 设为 0，
 *   用户在调用 LN_PARAMS() 时走基础 size 校验。
 */

#include "ln_op_meta.h"
#include "ln_op_params.h"

ln_op_meta_t g_ln_op_meta[OP_COUNT] = {
    /* -------- 无参数算子（elementwise / activation）-------- */
    [OP_NOP]            = {OP_NOP,            "NOP",             0},
    [OP_ADD]            = {OP_ADD,            "Add",              0},
    [OP_RELU]           = {OP_RELU,           "ReLU",             0},
    [OP_TANH]          = {OP_TANH,           "TanH",             0},
    [OP_SIGMOID]        = {OP_SIGMOID,        "Sigmoid",          0},
    [OP_CLIP]           = {OP_CLIP,           "Clip",             sizeof(ln_clip_params_t)},
    [OP_RELU6]         = {OP_RELU6,         "ReLU6",            0},
    [OP_MUL]            = {OP_MUL,            "Mul",              0},
    [OP_MEAN]           = {OP_MEAN,           "Mean",             0},
    [OP_LEAKY_RELU]     = {OP_LEAKY_RELU,     "LeakyReLU",        sizeof(ln_leaky_relu_params_t)},
    [OP_SOFTMAX]        = {OP_SOFTMAX,        "Softmax",          0},

    /* -------- 有参数算子 -------- */
    [OP_CONV2D]         = {OP_CONV2D,         "Conv2D",           sizeof(ln_conv2d_params_t)},
    [OP_DEPTHWISE_CONV] = {OP_DEPTHWISE_CONV, "DepthwiseConv",    sizeof(ln_conv2d_params_t)},
    [OP_POOL2D]         = {OP_POOL2D,         "Pool2D",           sizeof(ln_pool2d_params_t)},
    [OP_FULLY_CONNECTED] = {OP_FULLY_CONNECTED, "FullyConnected",   sizeof(ln_fc_params_t)},
    [OP_RESHAPE]        = {OP_RESHAPE,        "Reshape",          sizeof(ln_reshape_params_t)},
    [OP_CONCAT]         = {OP_CONCAT,         "Concat",           sizeof(ln_concat_params_t)},
    [OP_TRANSPOSE]      = {OP_TRANSPOSE,      "Transpose",        sizeof(ln_transpose_params_t)},
    [OP_SQUEEZE]        = {OP_SQUEEZE,        "Squeeze",          sizeof(ln_squeeze_params_t)},

    /* -------- 特殊：BatchNorm 多输入，无参数结构体 -------- */
    [OP_BATCHNORM]      = {OP_BATCHNORM,      "BatchNorm",         sizeof(ln_batchnorm_params_t)},

    /* -------- MatMul：参数通过 input[1] shape 推断 -------- */
    [OP_MATMUL]         = {OP_MATMUL,         "MatMul",           0},

    /* -------- Slice/Split/Gather/Gemm/Pad -------- */
    [OP_SLICE]          = {OP_SLICE,          "Slice",            sizeof(ln_slice_params_t)},
    [OP_SPLIT]          = {OP_SPLIT,          "Split",            sizeof(ln_split_params_t)},
    [OP_GATHER]         = {OP_GATHER,         "Gather",            sizeof(ln_gather_params_t)},
    [OP_GEMM]           = {OP_GEMM,           "Gemm",             sizeof(ln_fc_params_t)},
    [OP_PAD]            = {OP_PAD,            "Pad",              sizeof(ln_pad_params_t)},

    /* -------- 自定义算子：params_size 由用户运行时注册 -------- */
    [OP_CUSTOM]         = {OP_CUSTOM,         "Custom",           0},
};
