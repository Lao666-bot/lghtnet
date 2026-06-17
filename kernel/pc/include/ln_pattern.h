/**
 * ln_pattern.h — 模式匹配与图重写引擎
 *
 * 仿 TVM Relay 的 Pattern Language 设计。
 * 允许用声明式方式描述"什么样的子图可以被匹配"，
 * 以及"匹配后如何重写"。
 *
 * 自定义算子通过注册 Pattern + Rewrite Rule 参与优化。
 *
 * 示例：注册 "Conv2D + MyCustomOp" 融合规则
 *   ln_pattern_t* p = ln_pattern_create();
 *   ln_pattern_add_op(p, 0, OP_CONV2D);
 *   ln_pattern_add_op(p, 1, OP_CUSTOM);
 *   ln_pattern_set_custom_name(p, 1, "MyCustomOp");
 *   ln_pattern_add_edge(p, 0, 1);  // Conv2D 的输出是 MyCustomOp 的输入
 *   ln_pattern_set_rewrite(p, my_fusion_rewrite);
 *   ln_pattern_register(p);
 */

#ifndef LN_PATTERN_H
#define LN_PATTERN_H

#include "ln_graph_ir.h"
#include "ln_pass.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================
 * 1. Pattern 节点类型
 * ========================================================= */

typedef enum {
    LN_PATTERN_OP,       /* 匹配一个算子节点 */
    LN_PATTERN_VAR,      /* 匹配任意子图（通配符）*/
    LN_PATTERN_WILDCARD, /* 匹配任意单个节点 */
    LN_PATTERN_ATTR,     /* 匹配带特定属性的节点 */
} ln_pattern_node_type_t;

/* =========================================================
 * 2. Pattern 描述
 * ========================================================= */

/**
 * Pattern 中的一个节点描述。
 * 一个 Pattern 是一组 PatternNode + 边，描述一个子图模式。
 */
typedef struct ln_pattern_node {
    int                   pat_id;    /* Pattern 内部节点 ID */
    ln_pattern_node_type_t type;
    ln_opcode_t           opcode;    /* 若 type=OP，指定匹配的算子类型 */
    char                  custom_name[32]; /* 若 opcode=OP_CUSTOM，指定名称 */
    
    /* 属性约束（可选）*/
    /* 例如：stride=1, kernel=3 等，仿 TVM 的 pattern.with_attr() */
    void* attr_constraints;
    size_t attr_constraints_size;
} ln_pattern_node_t;

/**
 * Pattern 边：描述 Pattern 内部的数据流。
 */
typedef struct ln_pattern_edge {
    int src_pat_id;   /* 源 Pattern 节点 ID */
    int dst_pat_id;   /* 目标 Pattern 节点 ID */
    int src_output_idx;
    int dst_input_idx;
} ln_pattern_edge_t;

/**
 * 完整的 Pattern 描述。
 */
typedef struct ln_pattern {
    char   name[32];          /* Pattern 名称，如 "conv_mycustom_fusion" */
    char   description[64];
    
    ln_pattern_node_t nodes[8];   /* Pattern 节点（最多 8 个）*/
    int                num_nodes;
    ln_pattern_edge_t  edges[8];  /* Pattern 边（最多 8 条）*/
    int                num_edges;
    
    /* 重写函数：匹配成功后调用，返回 LN_OK 或错误码 */
    ln_status_t (*rewrite_func)(LnIRGraph* g,
                        int* matched_node_ids,  /* 按 pat_id 索引的图中节点 ID */
                        int num_matched);
} ln_pattern_t;

/* =========================================================
 * 3. Pattern API
 * ========================================================= */

/** 创建一个空 Pattern */
ln_pattern_t* ln_pattern_create(void);

/** 销毁 Pattern */
void ln_pattern_destroy(ln_pattern_t* pat);

/** 添加一个算子节点到 Pattern */
ln_status_t ln_pattern_add_op(ln_pattern_t* pat, int pat_id,
                      ln_opcode_t opcode, const char* custom_name);

/** 添加一个通配符节点（匹配任意子图）到 Pattern */
ln_status_t ln_pattern_add_wildcard(ln_pattern_t* pat, int pat_id);

/** 添加一条边：src_pat_id 的输出连接到 dst_pat_id 的输入 */
ln_status_t ln_pattern_add_edge(ln_pattern_t* pat,
                        int src_pat_id, int dst_pat_id,
                        int src_output_idx, int dst_input_idx);

/** 设置 Pattern 的重写函数 */
void ln_pattern_set_rewrite(ln_pattern_t* pat,
                            ln_status_t (*rewrite_func)(LnIRGraph*, int*, int));

/** 注册 Pattern（加入全局 Pattern 表，供 Pass 使用）*/
ln_status_t ln_pattern_register(ln_pattern_t* pat);

/* =========================================================
 * 4. Pattern 匹配引擎
 * ========================================================= */

/**
 * 在图中匹配一个 Pattern。
 * 返回匹配到的子图根节点 ID，未匹配返回 -1。
 *
 * 仿 TVM 的 `relay.pattern.match()`。
 */
int ln_pattern_match(const LnIRGraph* g, const ln_pattern_t* pat,
                     int* matched_node_ids, int max_matched);

/* =========================================================
 * 5. 自定义算子融合规则注册（高级 API）
 * ========================================================= */

/**
 * 自定义算子融合规则描述。
 * 用于声明："我的自定义算子 X 可以和 Y 融合"。
 */
typedef struct ln_fusion_rule {
    char     name[32];           /* 规则名称 */
    ln_opcode_t op_pre;          /* 前驱算子类型 */
    char       custom_name[32];  /* 若为 OP_CUSTOM，需指定名称 */
    ln_opcode_t op_post;         /* 后继算子类型（可选，0=任意）*/
    
    /* 融合后的新算子（可以是另一个 OP_CUSTOM）*/
    char     fused_custom_name[32];
    
    /* 融合执行函数（PC 端 codegen 用）*/
    ln_status_t (*fuse_func)(LnIRGraph* g, int node_pre, int node_post, int* fused_node_id);
} ln_fusion_rule_t;

/**
 * 注册一个融合规则。
 * 示例：让 "Conv2D + MyReLU" 融合为 "ConvReLU"（若硬件支持）
 */
ln_status_t ln_register_fusion_rule(const ln_fusion_rule_t* rule);

/**
 * 应用所有融合规则（在 fuse_pass 中调用）。
 */
ln_status_t ln_apply_fusion_rules(LnIRGraph* g);

/* =========================================================
 * 6. 自定义算子属性声明（仿 TVM 的 Op::get_attr）
 * ========================================================= */

/**
 * 算子代数属性，用于优化决策。
 * 仿 TVM 的 `Op::get_attr<FTVMMutableOp>()。
 */
typedef struct ln_op_properties {
    uint8_t fusible;          /* 是否可参与算子融合 */
    uint8_t elemwise;         /* 是否为逐元素算子（Add/Mul/Relu 等）*/
    uint8_t reduce;           /* 是否为归约算子 */
    uint8_t conv_like;        /* 是否为卷积类算子 */
    uint8_t injective;        /* 是否为单射算子（Relu/Sigmoid 等）*/
    
    /* 融合优先级：数字越大越优先融合 */
    int      fusion_priority;
    
    /* 算子支持的 layout（如 "NCHW", "NHWC"）*/
    char    supported_layouts[4][8];
    uint8_t num_layouts;
} ln_op_properties_t;

/**
 * 查询一个算子的属性（内置或自定义）。
 */
const ln_op_properties_t* ln_op_get_properties(ln_opcode_t opcode,
                                               const char* custom_name);

/**
 * 设置自定义算子的属性。
 */
ln_status_t ln_op_set_properties(const char* custom_name,
                         const ln_op_properties_t* props);

#ifdef __cplusplus
}
#endif

#endif /* LN_PATTERN_H */
