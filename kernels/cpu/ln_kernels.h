/**
 * ln_kernels.h — LightNet CPU kernel 函数声明
 *
 * 每个 kernel 函数遵循 ln_kernel_func_t 签名：
 *   void kernel(const ln_engine_t* ctx, const ln_op_step_t* step,
 *               void* const* inputs, void* const* outputs, const void* params)
 *
 * 用法：
 *   #include "ln_kernels.h"
 *   ln_register_all_cpu_kernels(&eng);
 */

#ifndef LN_KERNELS_H
#define LN_KERNELS_H

#include "../../include/ln_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- 卷积 ---- */
void ln_kernel_conv2d(const ln_engine_t* ctx, const ln_op_step_t* step,
                      void* const* inputs, void* const* outputs, const void* params);

/* ---- 池化 ---- */
void ln_kernel_pool2d(const ln_engine_t* ctx, const ln_op_step_t* step,
                      void* const* inputs, void* const* outputs, const void* params);

/* ---- 全连接 ---- */
void ln_kernel_fully_connected(const ln_engine_t* ctx, const ln_op_step_t* step,
                               void* const* inputs, void* const* outputs, const void* params);

/* ---- 激活 ---- */
void ln_kernel_relu(const ln_engine_t* ctx, const ln_op_step_t* step,
                    void* const* inputs, void* const* outputs, const void* params);
void ln_kernel_relu6(const ln_engine_t* ctx, const ln_op_step_t* step,
                     void* const* inputs, void* const* outputs, const void* params);
void ln_kernel_tanh(const ln_engine_t* ctx, const ln_op_step_t* step,
                    void* const* inputs, void* const* outputs, const void* params);
void ln_kernel_sigmoid(const ln_engine_t* ctx, const ln_op_step_t* step,
                       void* const* inputs, void* const* outputs, const void* params);
void ln_kernel_clip(const ln_engine_t* ctx, const ln_op_step_t* step,
                    void* const* inputs, void* const* outputs, const void* params);
void ln_kernel_nop(const ln_engine_t* ctx, const ln_op_step_t* step,
                   void* const* inputs, void* const* outputs, const void* params);
void ln_kernel_leaky_relu(const ln_engine_t* ctx, const ln_op_step_t* step,
                           void* const* inputs, void* const* outputs, const void* params);

/* ---- Softmax ---- */
void ln_kernel_softmax(const ln_engine_t* ctx, const ln_op_step_t* step,
                       void* const* inputs, void* const* outputs, const void* params);

/* ---- Reshape ---- */
void ln_kernel_reshape(const ln_engine_t* ctx, const ln_op_step_t* step,
                       void* const* inputs, void* const* outputs, const void* params);

/* ---- 逐元素运算 ---- */
void ln_kernel_add(const ln_engine_t* ctx, const ln_op_step_t* step,
                   void* const* inputs, void* const* outputs, const void* params);
void ln_kernel_mul(const ln_engine_t* ctx, const ln_op_step_t* step,
                   void* const* inputs, void* const* outputs, const void* params);

/* ---- Transpose ---- */
void ln_kernel_transpose(const ln_engine_t* ctx, const ln_op_step_t* step,
                         void* const* inputs, void* const* outputs, const void* params);

/* ---- Squeeze ---- */
void ln_kernel_squeeze(const ln_engine_t* ctx, const ln_op_step_t* step,
                       void* const* inputs, void* const* outputs, const void* params);

/* ---- Concat ---- */
void ln_kernel_concat(const ln_engine_t* ctx, const ln_op_step_t* step,
                      void* const* inputs, void* const* outputs, const void* params);

/* ---- GlobalAveragePool ---- */
void ln_kernel_global_avg_pool(const ln_engine_t* ctx, const ln_op_step_t* step,
                               void* const* inputs, void* const* outputs, const void* params);

/* ---- MemCopy / DMA ---- */
void ln_kernel_memcopy(const ln_engine_t* ctx, const ln_op_step_t* step,
                       void* const* inputs, void* const* outputs, const void* params);

/* ---- MatMul ---- */
void ln_kernel_matmul(const ln_engine_t* ctx, const ln_op_step_t* step,
                      void* const* inputs, void* const* outputs, const void* params);

/* ---- DepthwiseConv2D ---- */
void ln_kernel_depthwise_conv2d(const ln_engine_t* ctx, const ln_op_step_t* step,
                                 void* const* inputs, void* const* outputs, const void* params);

/* ---- BatchNorm ---- */
void ln_kernel_batch_norm(const ln_engine_t* ctx, const ln_op_step_t* step,
                           void* const* inputs, void* const* outputs, const void* params);

/* ---- Pad ---- */
void ln_kernel_pad(const ln_engine_t* ctx, const ln_op_step_t* step,
                    void* const* inputs, void* const* outputs, const void* params);

/* ---- Slice ---- */
void ln_kernel_slice(const ln_engine_t* ctx, const ln_op_step_t* step,
                     void* const* inputs, void* const* outputs, const void* params);

/* ---- Split ---- */
void ln_kernel_split(const ln_engine_t* ctx, const ln_op_step_t* step,
                     void* const* inputs, void* const* outputs, const void* params);

/* ---- Gather ---- */
void ln_kernel_gather(const ln_engine_t* ctx, const ln_op_step_t* step,
                      void* const* inputs, void* const* outputs, const void* params);

/* ---- INT8 variants ---- */
void ln_kernel_conv2d_int8(const ln_engine_t* ctx, const ln_op_step_t* step,
                            void* const* inputs, void* const* outputs, const void* params);
void ln_kernel_fc_int8(const ln_engine_t* ctx, const ln_op_step_t* step,
                        void* const* inputs, void* const* outputs, const void* params);

/* ---- 批量注册 ---- */
void ln_register_all_cpu_kernels(ln_engine_t* eng);
void ln_register_all_int8_kernels(ln_engine_t* eng);

#ifdef __cplusplus
}
#endif

#endif /* LN_KERNELS_H */
