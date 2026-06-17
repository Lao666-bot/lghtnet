/**
 * ln_pass.h — LightNet Pass 优化框架
 *
 * 仿 TVM Relay Pass 基础设施设计。
 * 每个 Pass 是一个函数，输入 LnIRGraph*，可以修改图结构。
 * Pass 通过名称注册，按调度表顺序执行。
 *
 * 自定义算子融入方式：
 *   1. 注册 OpDef（含代数属性）→ 内置 Pass 会自动考虑它
 *   2. 注册自定义 Pass → 插入调度表
 *   3. 注册 Pattern + Rewrite Rule → 参与图匹配替换
 */

#ifndef LN_PASS_H
#define LN_PASS_H

#include "ln_graph_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================
 * 1. Pass 函数签名
 * ========================================================= */

/**
 * Pass 函数类型。
 * 输入：graph（可被修改）
 * 输入：opts（Pass 特定选项，可为 NULL）
 * 返回：LN_OK 表示成功，错误码表示失败。
 *
 * 仿 TVM Relay 的 Pass 设计：每个 Pass 是一个可调用对象，
 * 对计算图进行某种变换（优化、分析、修改）。
 */
typedef ln_status_t (*ln_pass_func_t)(LnIRGraph* g, void* opts);

/* =========================================================
 * 2. Pass 描述结构体
 * ========================================================= */

typedef struct ln_pass_desc {
    char            name[32];       /* Pass 名称，如 "fold_constants" */
    char            description[64]; /* 人类可读描述 */
    ln_pass_func_t  func;           /* Pass 执行函数 */
    uint8_t         required;       /* 是否必须执行（失败后终止） */
    uint8_t         is_custom;      /* 是否为用户自定义 Pass */
    uint8_t         is_implemented;/* 是否已实现（0=WIP, 1=已实现）*/
} ln_pass_desc_t;

/* =========================================================
 * 3. Pass 注册表
 * ========================================================= */

/**
 * 注册一个 Pass。
 * 内置 Pass 在 ln_pass_init() 中自动注册。
 * 自定义 Pass 由用户调用此函数注册。
 *
 * 用法：
 *   ln_pass_register("my_pass", "my custom fusion pass",
 *                     my_pass_func, 0, 1, 1);
 */
void ln_pass_register(const char* name,
                     const char* description,
                     ln_pass_func_t func,
                     uint8_t required,
                     uint8_t is_custom,
                     uint8_t is_implemented);

/**
 * 查找已注册的 Pass。
 * 返回 NULL 表示未找到。
 */
const ln_pass_desc_t* ln_pass_lookup(const char* name);

/**
 * 列出所有已注册的 Pass（用于调试）。
 */
void ln_pass_list_all(void);

/**
 * 初始化内置 Pass 注册表。
 * 应在程序启动时调用一次。
 */
void ln_pass_init(void);

/**
 * 清理 Pass 注册表。
 */
void ln_pass_cleanup(void);

/* =========================================================
 * 4. Pass 调度表（Schedule）
 * ========================================================= */

/**
 * Pass 调度表：有序的 Pass 名称列表。
 * 仿 TVM 的 PassContext / PassContext::opt_level。
 */
typedef struct ln_pass_schedule {
    const char* pass_names[32];  /* Pass 名称列表，按执行顺序 */
    int         num_passes;
} ln_pass_schedule_t;

/**
 * 创建默认 Pass 调度表。
 * 仅包含已实现的 Pass（is_implemented=1），WIP Pass 自动跳过并打印警告。
 * 默认顺序：fuse_conv_bn → eliminate_dead_code → reorder_nodes
 */
void ln_pass_schedule_default(ln_pass_schedule_t* sched);

/**
 * 在调度表末尾追加一个 Pass。
 */
ln_status_t ln_pass_schedule_append(ln_pass_schedule_t* sched, const char* pass_name);

/**
 * 在调度表指定位置插入一个 Pass。
 */
ln_status_t ln_pass_schedule_insert(ln_pass_schedule_t* sched, int index, const char* pass_name);

/**
 * 从调度表移除一个 Pass。
 */
ln_status_t ln_pass_schedule_remove(ln_pass_schedule_t* sched, const char* pass_name);

/* =========================================================
 * 5. Pass 执行引擎
 * ========================================================= */

/**
 * 按调度表顺序执行所有 Pass。
 *
 * 仿 TVM 的 PassContext::run_passes()。
 * 每个 Pass 按序执行，若 required Pass 失败则终止。
 *
 * 返回：LN_OK 表示所有 Pass 执行成功。
 */
ln_status_t ln_run_passes(LnIRGraph* g, const ln_pass_schedule_t* sched);

/**
 * 单独执行一个 Pass（用于调试）。
 */
ln_status_t ln_run_pass(LnIRGraph* g, const char* pass_name);

/* =========================================================
 * 6. 内置 Pass 声明
 * ========================================================= */

/* 常量折叠：将可静态计算的算子提前计算 */
ln_status_t ln_pass_fold_constants(LnIRGraph* g, void* opts);

/* Conv + BatchNorm 融合：Conv 吸收 BN 参数 */
ln_status_t ln_pass_fuse_conv_bn(LnIRGraph* g, void* opts);

/* 死代码消除：移除不被任何输出依赖的节点 */
ln_status_t ln_pass_eliminate_dead_code(LnIRGraph* g, void* opts);

/* 量化传播：根据校准数据将 FP32 子图转为 INT8 */
ln_status_t ln_pass_propagate_quantization(LnIRGraph* g, void* opts);

/* 算子重排序：按内存局部性重排节点顺序（可选） */
ln_status_t ln_pass_reorder_nodes(LnIRGraph* g, void* opts);

/** 设备分配 + MemCopy 插入（基于 DTS）。
 *  按算子类型分配 target_device，为跨设备张量插入 OP_MEMCOPY。 */
ln_status_t ln_pass_assign_devices(LnIRGraph* g, void* opts);

/** 内存复用（TF Lite arena planner 算法）。
 *  对每个 arena 做 liveness 分析 + greedy best-fit。 */
ln_status_t ln_pass_memory_reuse(LnIRGraph* g, void* opts);

/** NPU 子图编译（v3）。
 * 将 DEVICE_NPU 节点的子图提取出来，调用厂家编译器生成 blob，
 * 用单个 OP_NPU_DELEGATE 节点替换该子图。
 * 前置条件：assign_devices pass 已执行。 */
ln_status_t ln_pass_compile_npu_blobs(LnIRGraph* g, void* opts);

/* =========================================================
 * 7. 图修改辅助 API（供 Pass 实现使用）
 * ========================================================= */

/**
 * 在图中替换一个节点：用新节点替换旧节点，并重连边。
 * 旧节点不会被立即删除，标记为 "dead"，由 DCE Pass 清理。
 *
 * 仿 TVM 的 relay::ExprMutator / relay::ExprRewriter。
 */
ln_status_t ln_graph_replace_node(LnIRGraph* g, int old_node_id, int new_node_id);

/**
 * 在图中插入一个新节点，插入到指定边之间。
 * 用于：将 Conv+BN 融合节点插入到原来 Conv 的位置。
 */
ln_status_t ln_graph_insert_node(LnIRGraph* g, int new_node_id,
                         int dst_node_id, int dst_input_idx);

/**
 * 删除一个节点（及其边）。仅当节点无下游依赖时可删除。
 */
ln_status_t ln_graph_remove_node(LnIRGraph* g, int node_id);

/**
 * 添加一个新节点到图末尾。
 * 返回新节点的 ID。
 */
int ln_graph_append_node(LnIRGraph* g, const char* name,
                         ln_opcode_t opcode, const char* custom_name,
                         int num_inputs, int* input_tids,
                         int num_outputs, int* output_tids,
                         const void* params, size_t params_size);

#ifdef __cplusplus
}
#endif

#endif /* LN_PASS_H */
