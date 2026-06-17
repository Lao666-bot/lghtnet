/**
 * ln_kernels.c — LightNet CPU kernel 注册入口
 *
 * 将所有已实现的 CPU kernel 注册到 engine 的 kernel_table。
 * 嵌入式端调用此函数一次即可。
 */

#include "ln_kernels.h"
#include "../../include/ln_runtime.h"

void ln_register_all_cpu_kernels(ln_engine_t* eng)
{
    if (!eng) return;

    ln_register_kernel(eng, OP_CONV2D,          DEVICE_CPU, ln_kernel_conv2d);
    ln_register_kernel(eng, OP_POOL2D,           DEVICE_CPU, ln_kernel_pool2d);
    ln_register_kernel(eng, OP_FULLY_CONNECTED,  DEVICE_CPU, ln_kernel_fully_connected);
    ln_register_kernel(eng, OP_RELU,             DEVICE_CPU, ln_kernel_relu);
    ln_register_kernel(eng, OP_RELU6,            DEVICE_CPU, ln_kernel_relu6);
    ln_register_kernel(eng, OP_TANH,             DEVICE_CPU, ln_kernel_tanh);
    ln_register_kernel(eng, OP_SIGMOID,          DEVICE_CPU, ln_kernel_sigmoid);
    ln_register_kernel(eng, OP_CLIP,             DEVICE_CPU, ln_kernel_clip);
    ln_register_kernel(eng, OP_NOP,              DEVICE_CPU, ln_kernel_nop);
    ln_register_kernel(eng, OP_LEAKY_RELU,       DEVICE_CPU, ln_kernel_leaky_relu);
    ln_register_kernel(eng, OP_SOFTMAX,          DEVICE_CPU, ln_kernel_softmax);
    ln_register_kernel(eng, OP_RESHAPE,          DEVICE_CPU, ln_kernel_reshape);
    ln_register_kernel(eng, OP_ADD,              DEVICE_CPU, ln_kernel_add);
    ln_register_kernel(eng, OP_MUL,              DEVICE_CPU, ln_kernel_mul);
    ln_register_kernel(eng, OP_MATMUL,           DEVICE_CPU, ln_kernel_matmul);
    ln_register_kernel(eng, OP_DEPTHWISE_CONV,   DEVICE_CPU, ln_kernel_depthwise_conv2d);
    ln_register_kernel(eng, OP_BATCHNORM,        DEVICE_CPU, ln_kernel_batch_norm);
    ln_register_kernel(eng, OP_PAD,              DEVICE_CPU, ln_kernel_pad);
    ln_register_kernel(eng, OP_SLICE,            DEVICE_CPU, ln_kernel_slice);
    ln_register_kernel(eng, OP_SPLIT,            DEVICE_CPU, ln_kernel_split);
    ln_register_kernel(eng, OP_GATHER,           DEVICE_CPU, ln_kernel_gather);
    ln_register_kernel(eng, OP_GEMM,             DEVICE_CPU, ln_kernel_fully_connected);  /* 复用 FC */
    ln_register_kernel(eng, OP_TRANSPOSE,        DEVICE_CPU, ln_kernel_transpose);
    ln_register_kernel(eng, OP_SQUEEZE,          DEVICE_CPU, ln_kernel_squeeze);
    ln_register_kernel(eng, OP_CONCAT,           DEVICE_CPU, ln_kernel_concat);
    ln_register_kernel(eng, OP_MEAN,             DEVICE_CPU, ln_kernel_global_avg_pool);
    ln_register_kernel(eng, OP_MEMCOPY,          DEVICE_CPU, ln_kernel_memcopy);
}

void ln_register_all_int8_kernels(ln_engine_t* eng)
{
    if (!eng) return;
    ln_register_kernel(eng, OP_CONV2D,          DEVICE_CPU, ln_kernel_conv2d_int8);
    ln_register_kernel(eng, OP_FULLY_CONNECTED,  DEVICE_CPU, ln_kernel_fc_int8);
}
