/**
 * ln_codegen.h — LnIRGraph → .ln 二进制文件转换器
 *
 * 输入：优化后、已完成形状推断的 LnIRGraph
 * 输出：.ln 二进制文件（嵌入式端可加载）
 *
 * .ln 文件布局 (v2)：
 *   ┌────────────────────────┐
 *   │ ln_model_header_t      │ 64 字节固定头
 *   ├────────────────────────┤
 *   │ ln_op_step_t × N       │ 算子节点（拓扑序，含 opcode + I/O + param_offset）
 *   ├────────────────────────┤
 *   │ ln_tensor_desc_t × M   │ 张量描述（含 required_bytes）
 *   ├────────────────────────┤
 *   │ params_blob             │ 所有算子参数连续存放
 *   ├────────────────────────┤
 *   │ custom_names_blob       │ 自定义算子名称表（以 '\0' 分隔）
 *   ├────────────────────────┤
 *   │ const_blob              │ 权重/偏置原始数据
 *   └────────────────────────┘
 */

#ifndef LN_CODEGEN_H
#define LN_CODEGEN_H

#include <stdint.h>
#include <stddef.h>
#include "ln_graph_ir.h"
#include "ln_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================
 * Codegen 结果
 * ========================================================= */
typedef struct {
    uint8_t*  data;      /* 完整的 .ln 二进制数据 */
    uint32_t  size;      /* 数据大小（字节） */
} ln_codegen_result_t;

/* =========================================================
 * Codegen API
 * ========================================================= */

/**
 * 将 LnIRGraph 编译为 .ln 二进制格式。
 *
 * 前置条件：
 *   1. 图已完成拓扑排序
 *   2. 已完成形状推断（每个 tensor 有 required_bytes）
 *
 * 返回：堆分配的 ln_codegen_result_t，调用者负责 free() result->data 和 result
 */
ln_codegen_result_t* ln_codegen_compile(const LnIRGraph* graph);

/**
 * 将编译结果写入文件。
 * 返回 LN_OK 表示成功。
 */
ln_status_t ln_codegen_write_file(const ln_codegen_result_t* result, const char* filepath);

/**
 * 释放 codegen 结果
 */
void ln_codegen_result_free(ln_codegen_result_t* result);

#ifdef __cplusplus
}
#endif

#endif /* LN_CODEGEN_H */
