/**
 * ln_common.h — LightNet PC 端公共类型（基于 ln_types.h 扩展）
 *
 * 包含 ln_types.h 的全部嵌入式类型，并追加辅助宏。
 *
 * 嵌入式端只需 #include "ln_types.h"
 * PC 端使用 #include "ln_common.h"
 */

#ifndef LN_COMMON_H
#define LN_COMMON_H

#include <stdint.h>
#include <stddef.h>
#include "../../../include/ln_types.h"   /* 嵌入式基础类型 */

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================
 * 辅助宏
 * ============================================================ */
/* LN_MAX_DIMS 已移至 include/ln_types.h，与 LN_MAX_TENSOR_DIM 统一 */
/* 单个算子最大输入/输出数 —— 必须与序列化格式 ln_op_step_t 的槽位数量一致 */
#define LN_MAX_OP_INPUTS    LN_MAX_SERIAL_IO_SLOTS  /* =4，与 .ln 文件格式对齐 */
#define LN_MAX_OP_OUTPUTS   LN_MAX_SERIAL_IO_SLOTS  /* =4，与 .ln 文件格式对齐 */
#define LN_ALIGN_UP(x, align)  (((x) + (align) - 1) & ~((align) - 1))
#define LN_MIN(a, b)           ((a) < (b) ? (a) : (b))
#define LN_MAX(a, b)           ((a) > (b) ? (a) : (b))
#define LN_UNUSED(x)           ((void)(x))

/* ln_dtype_bytes() 已移至 ln_types.h（嵌入式端和 PC 端共享）*/

#ifdef __cplusplus
}
#endif

#endif /* LN_COMMON_H */
