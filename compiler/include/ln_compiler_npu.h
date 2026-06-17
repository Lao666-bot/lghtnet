/**
 * ln_compiler_npu.h — PC 端 NPU 编译器抽象层
 *
 * 与嵌入式 HAL (hal/include/ln_hal_npu.h) 对称：
 *   嵌入式：加载 blob → 执行
 *   PC 端：  提取子图 → 调用厂家编译器 → 生成 blob
 *
 * 被 compile_npu_blobs Pass 调用，在 assign_devices 之后、
 * memory_reuse 之前运行。
 *
 * 目录结构（仿 Zephyr driver 模式）：
 *   compiler/include/ln_compiler_npu.h       ← 本文件（API + vtable）
 *   compiler/src/ln_compiler_npu_framework.c  ← 注册表 + 子图提取 + 图重写
 *   compiler/vendors/arm/                      ← Arm Ethos-U Vela
 *   compiler/vendors/st/                       ← STM32CubeAI
 */

#ifndef LN_COMPILER_NPU_H
#define LN_COMPILER_NPU_H

#include "ln_types.h"
#include "ln_graph_ir.h"
#include "ln_dts.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================
 * NPU 硬件描述（直接使用 DTS 节点）
 *
 * 不同 NPU 编译器需要不同的硬件参数，不应设固定字段。
 * 改为直接传递完整的 ln_dts_node_t，各编译器按需取用：
 *
 *   Ethos-U Vela:  compatible, alignment, mem_size, dma_channel
 *   STM32CubeAI:   compatible, mem_size, clock_id
 *   K210/KPU:      compatible, mem_base, mem_size, dma_channel
 *
 * 字段未使用时（值为 0/0xFF/空字符串），编译器使用内部默认值。
 * ========================================================= */

/* 向后兼容别名（不引入新类型，直接用 ln_dts_node_t） */
typedef struct ln_dts_node_t ln_npu_compiler_config_t;

/* =========================================================
 * NPU 编译器 vtable
 *
 * 每个厂家实现一个 compile() 回调：
 *   输入：完整图 + 分配给该 NPU 的节点 ID 列表 + DTS 硬件描述
 *   输出：编译后的 blob（malloc 分配，调用者负责释放）
 *
 * dts_node 包含所有 DTS 声明的硬件参数（compatible, alignment,
 * mem_size, dma_channel, clock_id 等），编译器各取所需。
 * 字段未设时使用编译器内部默认值。
 * ========================================================= */

typedef struct ln_npu_compiler_t ln_npu_compiler_t;

/**
 * compile 回调签名
 *
 * @param ctx          编译器上下文（厂家自定义）
 * @param graph        完整图（供编译器分析上下文）
 * @param node_ids     分配给该 NPU 的节点 ID 列表
 * @param num_nodes    节点数量
 * @param out_blob     输出：编译后的 blob（malloc，调用者 free）
 * @param out_size     输出：blob 大小
 * @return LN_OK 或错误码
 */
typedef ln_status_t (*ln_npu_compiler_compile_fn)(
    void*                 ctx,
    const LnIRGraph*      graph,
    const int*            node_ids,
    int                   num_nodes,
    const ln_dts_node_t*  dts_node,
    uint8_t**             out_blob,
    size_t*               out_size);

struct ln_npu_compiler_t {
    const char* name;            /* 编译器名称，如 "Arm Ethos-U Vela" */
    const char* compatible;      /* 匹配字符串，如 "arm,ethos-u55" */

    ln_npu_compiler_compile_fn compile;

    void* ctx;                   /* 编译器私有上下文 */
    int    initialized;          /* init 是否已被调用 */
};

/* =========================================================
 * Registry API（仿 HAL 的 register_drivers）
 * ========================================================= */

#define LN_NPU_COMPILER_MAX 8

/**
 * 注册 NPU 编译器实例。
 * 通常在 main() 中由应用层调用，注册所有需要的厂家编译器。
 * 编译器实例必须是非 const 的（.initialized 字段可变），
 * 按 compatible 字符串匹配。
 */
void ln_npu_compiler_register(ln_npu_compiler_t* compiler);

/**
 * 按 compatible 字符串查找编译器。
 * @return 编译器指针，或 NULL（未找到）
 */
ln_npu_compiler_t* ln_npu_compiler_find(const char* compatible);

/* =========================================================
 * 设备 DTS 映射
 *
 * 将 ln_device_id_t 映射到完整的 DTS 节点。
 * 编译器从此节点读取所需的全部硬件参数。
 *
 * 用法：
 *   // 从 DTS 宏构建节点
 *   ln_dts_node_t npu = LN_DTS_NPU("npu@0", 0x30000000, 512K, 64, 1);
 *   ln_npu_compiler_set_dts_node(DEVICE_NPU, &npu);
 *
 *   // 或仅设置 compatible（向后兼容，其余字段为 0）
 *   ln_npu_compiler_set_device_compat(DEVICE_NPU, "arm,ethos-u55");
 * ========================================================= */

/**
 * 便捷 API：仅设置 compatible（向后兼容，其余字段为 0）。
 */
void ln_npu_compiler_set_device_compat(int device_id, const char* compatible);

/**
 * 完整 API：为设备设置 DTS 节点（包含全部硬件描述）。
 * node 内容会被拷贝到内部存储，调用后可释放。
 */
void ln_npu_compiler_set_dts_node(int device_id, const ln_dts_node_t* node);

/**
 * 查询设备的 DTS 节点。
 * @return DTS 节点指针，或 NULL（未设置）
 */
const ln_dts_node_t* ln_npu_compiler_get_dts_node(int device_id);

/**
 * 查询设备的 compatible 字符串。
 * 等价于 get_dts_node(device_id)->compatible。
 */
const char* ln_npu_compiler_get_device_compat(int device_id);

/* =========================================================
 * 高层 API：编译图中所有 NPU 子图
 *
 * 这是 compile_npu_blobs Pass 的核心函数。
 *
 * 流程：
 *   1. 扫描图中所有 target_device == DEVICE_NPU 的节点
 *   2. 按 device_id 分组
 *   3. 对每组：查找 compatible → 匹配编译器 → compile() → 得到 blob
 *   4. 将 blob 存入 graph->npu_blobs (ln_graph_add_npu_blob)
 *   5. 图重写：用单个 OP_NPU_DELEGATE 节点替换 NPU 子图
 *      - 提取边界 tensor（CPU↔NPU 跨设备边）
 *      - OP_NPU_DELEGATE 的 I/O 映射到边界 tensor
 *      - 原始 NPU 节点标记为 NOP
 *      - 所有 CPU 消费者重指向 delegate 输出
 *
 * 前置条件：
 *   - assign_devices pass 已执行（节点有 target_device）
 *   - ln_npu_compiler_set_device_compat() 已调用
 *
 * @return LN_OK 成功，负数 = 错误码（LN_ERR_*）
 * ========================================================= */

ln_status_t ln_npu_compiler_compile_graph(LnIRGraph* graph);

#ifdef __cplusplus
}
#endif

#endif /* LN_COMPILER_NPU_H */
