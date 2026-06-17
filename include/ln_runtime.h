/**
 * ln_runtime.h — LightNet Inference Runtime API
 *
 * =========================================================
 * Lifecycle & Call Order（严格按顺序调用）:
 * =========================================================
 *  1. ln_engine_init(&eng, model_data, model_size);
 *      解析 .ln 文件头，填充 plan / tensor_descs / params_blob 等字段。
 *      eng->custom_kernels 初始化为 NULL（调用方需通过
 *      ln_engine_set_custom_kernels() 绑定缓冲区）。
 *
 *      ★ ARM 要求：model_data 必须 4 字节对齐。
 *        在以 Flash 直接 XIP 的场景通常满足；若从 FATFS/SPIFFS
 *        读到栈上 uint8_t buffer，需确保 buffer 为 static 或
 *        __attribute__((aligned(4)))。非对齐时引擎返回 LN_ERR_BAD_PARAM。
 *
 *  2. [必须] 绑定 custom_kernels 缓冲区（若使用自定义算子）:
 *      static ln_custom_kernel_t ck_table[LN_MAX_CUSTOM_KERNELS];
 *      ln_engine_set_custom_kernels(&eng, ck_table, LN_MAX_CUSTOM_KERNELS);
 *
 *  3. [可选] 注册 kernel:
 *      ln_register_kernel(&eng, OP_XXX, DEVICE_CPU, my_kernel_fn);
 *      ln_register_custom_kernel(&eng, "MyOp", my_custom_fn);
 *      → 必须在 prepare() 之前完成。
 *
 *  4. 设置内存 arena（prepare() 之前必须完成）:
 *      ln_engine_set_arena(&eng, 0, MEM_CPU_RAM, sram_buf, sram_size);
 *      ln_engine_set_arena(&eng, 1, MEM_DDR,    ddr_buf,  ddr_size);
 *
 *  5. 分配 runtime 数组（prepare() 之前必须完成）:
 *      eng->runtime = malloc(sizeof(ln_tensor_runtime_t) * eng->num_tensors);
 *      （嵌入式端可用静态数组或 arena 内分配，禁止 NULL 传入 prepare）
 *
 *  6. ln_engine_prepare(&eng);
 *      调用 ln_plan_tensors() 填写 eng->runtime[].arena_id/offset
 *      调用 ln_insert_memcopies() 插入跨设备拷贝节点
 *      ★ 要求：eng->runtime != NULL 且 eng->arenas[0] != NULL
 *
 *  7. 填充输入 tensor 数据，然后（二选一）:
 *
 *      [推荐] 多次推理:               [兼容] 单次推理:
 *        ln_engine_eval(&eng);          ln_engine_run(&eng);
 *        // 修改输入数据
 *        ln_engine_eval(&eng);          // run 内部调用 prepare+eval
 *        // 再修改输入
 *        ln_engine_eval(&eng);
 *
 *  8. 读取输出 tensor 数据
 *
 *  9. ln_engine_done(&eng);
 *
 * Memory model:
 *   - Caller provides arena buffers (SRAM, DDR, etc.)
 *   - Engine calls ln_arena_alloc() during prepare()
 *   - Zero heap allocation in the entire pipeline
 *
 * custom_kernels 使用说明:
 *   - 默认为 NULL，必须先调用 ln_engine_set_custom_kernels() 绑定缓冲区，
 *     然后才能调用 ln_register_custom_kernel()。
 *   - 若不调用 ln_engine_set_custom_kernels()，则 custom_kernels 保持 NULL，
 *     ln_register_custom_kernel() 会安全返回，不会崩溃。
 */

#ifndef LN_RUNTIME_H
#define LN_RUNTIME_H

#include "ln_types.h"
#include "ln_memory.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================
 * Engine lifecycle
 * ========================================================= */

/** Initialize engine with model data loaded from .ln file.
 *  `model_data` must remain valid until ln_engine_done() is called.
 *  Returns LN_OK or error code. */
ln_status_t ln_engine_init(ln_engine_t*   eng,
                           const uint8_t* model_data,
                           uint32_t       model_size);

/** Provide an arena buffer for a given memory space.
 *  Call this AFTER ln_engine_init() and BEFORE ln_engine_prepare().
 *  `arena_id` must be < LN_MAX_ARENA_POOLS. */
void ln_engine_set_arena(ln_engine_t* eng,
                         uint8_t      arena_id,
                         uint8_t      mem_space,
                         void*        buffer,
                         uint32_t     size);

/** Run the memory planner + prepare all kernels.
 *  ★ 调用前必须满足：
 *    - eng->runtime != NULL（已分配 ln_tensor_runtime_t 数组）
 *    - eng->arenas[0..N] 已通过 ln_engine_set_arena() 设置
 *  This is where tensor placement and MemCopy insertion happens. */
ln_status_t ln_engine_prepare(ln_engine_t* eng);

/** Execute one inference pass. Can be called repeatedly after prepare().
 *  Each call re-executes the full plan with current input tensor data.
 *  This is the preferred pattern for dynamic inference:
 *
 *    ln_engine_prepare(&eng);
 *    for each input:
 *      fill_input_data(ln_get_input(&eng, 0));
 *      ln_engine_eval(&eng);
 *      read_output_data(ln_get_output(&eng, 0));
 */
ln_status_t ln_engine_eval(ln_engine_t* eng);

/** Execute the inference plan (legacy, single-shot).
 *  If prepare() was not called, calls prepare() first internally.
 *  For repeated inference, use ln_engine_eval() instead. */
ln_status_t ln_engine_run(ln_engine_t* eng);

/** Reset engine state between eval runs (optional).
 *  Clears output tensors but preserves memory plan and kernel registrations.
 *  Not needed for basic use — eval() overwrites outputs naturally. */
void ln_engine_reset(ln_engine_t* eng);

/** Cleanup (release references, not Arena buffers). */
void ln_engine_done(ln_engine_t* eng);

/* =========================================================
 * Tensor access helpers
 * ========================================================= */

/** Get pointer to an input tensor (by graph input index 0..num_inputs-1). */
void* ln_get_input(ln_engine_t* eng, uint8_t input_idx);

/** Get pointer to an output tensor (by graph output index 0..num_outputs-1). */
void* ln_get_output(ln_engine_t* eng, uint8_t output_idx);

/** Get pointer to any tensor by its ID. */
void* ln_get_tensor(ln_engine_t* eng, int16_t tensor_id);

/** Get the desc for a tensor. */
const ln_tensor_desc_t* ln_get_tensor_desc(const ln_engine_t* eng,
                                          int16_t            tensor_id);

/* =========================================================
 * NPU Delegate blob access (v2.4)
 * ========================================================= */

/** Get NPU blob data pointer and size by blob index.
 *  Returns NULL if index is out of range or no blobs loaded.
 *  `out_size` receives the blob data size in bytes (may be NULL). */
const uint8_t* ln_get_npu_blob_data(const ln_engine_t* eng,
                                    uint16_t            blob_idx,
                                    uint32_t*           out_size);

/** Get NPU compatible string for a blob (e.g. "arm,ethos-u55").
 *  Returns NULL if index is out of range or no blobs loaded. */
const char* ln_get_npu_blob_compatible(const ln_engine_t* eng,
                                       uint16_t            blob_idx);

/* =========================================================
 * Kernel registration
 * ========================================================= */

/** Register a kernel function for a given opcode + device.
 *  Called during engine setup (before prepare). */
void ln_register_kernel(ln_engine_t*     eng,
                        ln_opcode_t      opcode,
                        ln_device_id_t   device,
                        ln_kernel_func_t func);

/* =========================================================
 * Custom kernel registration
 * ========================================================= */

/** Bind a pre-allocated buffer for custom kernel registration.
 *  Must be called before any ln_register_custom_kernel() call.
 *  `buf` must point to an array of `max` ln_custom_kernel_t entries.
 *  Typical usage:
 *    static ln_custom_kernel_t ck_table[LN_MAX_CUSTOM_KERNELS];
 *    ln_engine_set_custom_kernels(&eng, ck_table, LN_MAX_CUSTOM_KERNELS);
 */
void ln_engine_set_custom_kernels(ln_engine_t*       eng,
                                  ln_custom_kernel_t*  buf,
                                  uint16_t            max);

/** Register a custom kernel by name.
 *  必须先通过 ln_engine_set_custom_kernels() 绑定缓冲区。
 *  安全：若 eng->custom_kernels == NULL 则直接返回，不会崩溃。 */
void ln_register_custom_kernel(ln_engine_t*     eng,
                               const char*      name,
                               ln_kernel_func_t func);

/* =========================================================
 * Memory planner (internal, called by prepare)
 * ========================================================= */

/** Plan tensor placements across arenas.
 *  ★ 调用前必须满足：eng->runtime != NULL（已分配数组）
 *  Returns LN_OK or LN_ERR_OOM. */
ln_status_t ln_plan_tensors(ln_engine_t* eng);

/** Insert MemCopy steps where tensors cross device boundaries. */
ln_status_t ln_insert_memcopies(ln_engine_t* eng);

#ifdef __cplusplus
}
#endif

#endif /* LN_RUNTIME_H */
