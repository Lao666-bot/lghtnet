/**
 * ln_op_meta.h — LightNet 算子元数据注册表
 *
 * 提供：
 *   1. ln_op_meta_t — 每个 opcode 的元数据（名称、参数大小）
 *   2. g_ln_op_meta[] — 全局注册表
 *   3. LN_PARAMS(node, T) — 一步取值宏，内置 size 校验
 *
 * 设计原则：
 *   - 注册时声明参数结构体 → sizeof 存入表
 *   - 取用时 LN_PARAMS(node, T) → 查表校验 → cast 返回
 *   - 自定义算子：OP_CUSTOM 无固定 params_size，走基础校验
 *
 * 使用示例：
 *   // 注册
 *   g_ln_op_meta[OP_CONV2D] = (ln_op_meta_t){
 *       OP_CONV2D, "Conv2D", sizeof(ln_conv2d_params_t)
 *   };
 *
 *   // 取值（一行，类型安全校验）
 *   const ln_conv2d_params_t* cp = LN_PARAMS(node, ln_conv2d_params_t);
 */

#ifndef LN_OP_META_H
#define LN_OP_META_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>   /* abort() */

#include "ln_graph_ir.h"   /* LnIRNode */

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================
 * 算子元数据
 * ========================================================= */
typedef struct {
    ln_opcode_t opcode;        /* 算子类型码 */
    const char* name;          /* 调试名，"Conv2D" / "ReLU" 等 */
    size_t      params_size;   /* 参数结构体 sizeof；0 = 无参数/自定义 */
} ln_op_meta_t;

/** 全局注册表，按 opcode 索引。定义于 ln_op_meta.c */
extern ln_op_meta_t g_ln_op_meta[];

/* =========================================================
 * LN_PARAMS — 一步取值宏（内置 size 校验）
 *
 * 用法：const ln_conv2d_params_t* cp = LN_PARAMS(node, ln_conv2d_params_t);
 *
 * 校验逻辑：
 *   - 若表中有记录 (params_size > 0)：严格比对 sizeof(T)
 *   - 若表中无记录 (params_size == 0)：仅校验 node->params_size >= sizeof(T)
 *   - 不匹配 → 打印诊断信息 → abort()
 * ========================================================= */
#define LN_PARAMS(node, T) \
    ((const T*)_ln_params_checked((node), sizeof(T), #T))

static inline const void* _ln_params_checked(
    const LnIRNode* node, size_t expected, const char* type_name)
{
    if (!node) return NULL;

    /* params == NULL 是正常情况（elementwise 算子无参数）*/
    if (!node->params) return NULL;

    const ln_op_meta_t* m = &g_ln_op_meta[node->op];
    size_t registered = m->params_size;

    if (registered > 0) {
        /* 内置算子：严格比对 */
        if (registered != expected) {
            fprintf(stderr,
                "\n*** LN_PARAMS TYPE MISMATCH ***\n"
                "  node   : '%s' (op=%d)\n"
                "  table  : '%s' registered sizeof=%zu bytes\n"
                "  cast   : '%s' sizeof=%zu bytes\n"
                "  hint   : check your LN_PARAMS(node, T) type argument\n\n",
                node->name, node->op,
                m->name ? m->name : "?", registered,
                type_name ? type_name : "?", expected);
            abort();
        }
    } else if (expected > 0) {
        /* 自定义或无注册算子：基础 size 校验 */
        if ((size_t)node->params_size < expected) {
            fprintf(stderr,
                "\n*** LN_PARAMS SIZE ERROR ***\n"
                "  node       : '%s' (op=%d)\n"
                "  params_size: %zu bytes\n"
                "  cast type  : '%s' sizeof=%zu bytes (too large!)\n\n",
                node->name, node->op,
                node->params_size,
                type_name ? type_name : "?", expected);
            abort();
        }
    }
    return node->params;
}

#ifdef __cplusplus
}
#endif

#endif /* LN_OP_META_H */
