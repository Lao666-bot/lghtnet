/**
 * ln_graph_ir.h — LightNet 计算图中间表示
 *
 * PC 端编译器的核心数据结构。职责：
 *   1. 表示 ONNX 导入后的计算图
 *   2. 提供图操作 API（增删节点、拓扑排序）
 *   3. 提供图优化 Pass 框架入口
 *   4. 提供形状推断 + 内存需求计算
 *
 * 数据流：
 *   ONNX → LnIRGraph → (图优化 Pass) → (形状推断) → (codegen) → .ln 文件
 *
 * 自定义算子：
 *   opcode = OP_CUSTOM + custom_name 字符串（OP_CUSTOM = 200，定义于 ln_types.h）
 *   嵌入式端按 custom_name 在注册表中查找 kernel
 *
 * 与嵌入式端的关系：
 *   PC 端：计算 required_bytes（内存需求）
 *   嵌入式端：根据设备树分配 arena 和 offset（内存分配）
 */

#ifndef LN_GRAPH_IR_H
#define LN_GRAPH_IR_H

#include <stdint.h>
#include <stddef.h>
#include "ln_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================
 * 1. IR Tensor 描述
 * ========================================================= */
typedef struct {
    char     name[32];
    int32_t  shape[LN_MAX_DIMS];         /* -1 = unused, -2 = dynamic */
    uint8_t  dtype;                      /* ln_dtype_t */
    uint8_t  is_constant;               /* 1 = 权重/常量 */
    uint8_t  is_input;                  /* 1 = 图级输入 */
    uint8_t  is_output;                 /* 1 = 图级输出 */
    float    scale;                     /* 量化 scale (float32 时为 1.0) */
    int32_t  zero_point;                /* 量化 zero point */
    uint32_t const_offset;             /* 在 const_blob 中的偏移 */
    uint32_t const_size;               /* 常量数据大小（字节） */
    uint32_t required_bytes;           /* ★ 运行时内存需求（字节） */
    uint8_t  mem_space;                /* ln_mem_space_t — PC 编译器分配 */
    uint8_t  _pad[3];
} LnIRTensor;

/* =========================================================
 * 2. IR 图节点（算子）
 * ========================================================= */
typedef struct LnIRNode {
    char        name[32];               /* 调试名，如 "Conv_1" */
    ln_opcode_t op;                     /* 算子类型 */
    char        custom_name[48];       /* op == OP_CUSTOM 时使用 */

    int         num_inputs;
    int         input_ids[LN_MAX_OP_INPUTS];   /* -1 = 空 */
    int         num_outputs;
    int         output_ids[LN_MAX_OP_OUTPUTS]; /* -1 = 空 */

    void*       params;                 /* 指向算子参数结构体 */
    size_t      params_size;

    int         id;                     /* 节点唯一序号 */
    struct LnIRNode* next;             /* 拓扑排序链表 */

    ln_device_id_t target_device;    /* 设备亲和性 */
    uint8_t        memcopy_flags;     /* OP_MEMCOPY: 1=CPU→NPU, 2=NPU→CPU */
    uint8_t        _pad[1];
    uint16_t       npu_blob_idx;       /* OP_NPU_DELEGATE: npu_blobs[] 索引；LN_NPU_BLOB_NONE=无 */
} LnIRNode;

/* =========================================================
 * 2.5 NPU Delegate Blob 描述（v2.4）
 * ========================================================= */

typedef struct {
    char     name[32];               /* 算子名称，如 "conv1" */
    char     npu_compatible[32];     /* NPU 兼容字符串，如 "arm,ethos-u55" */
    uint8_t* data;                   /* blob 二进制数据 */
    uint32_t size;                   /* blob 数据大小（字节） */
} LnIRNpuBlob;

/* =========================================================
 * 3. 计算图
 * ========================================================= */
typedef struct {
    LnIRNode*      nodes;               /* 节点数组（按拓扑序排列） */
    int            num_nodes;
    int            max_nodes;

    LnIRTensor*    tensors;             /* 张量数组 */
    int            num_tensors;
    int            max_tensors;

    /* 常量数据块（权重/偏置） */
    uint8_t*       const_blob;
    size_t         const_blob_size;
    size_t         const_blob_capacity;

    /* 图级 I/O */
    int            graph_in_ids[LN_MAX_OP_INPUTS];
    int            graph_out_ids[LN_MAX_OP_OUTPUTS];
    int            num_graph_inputs;
    int            num_graph_outputs;

    char           model_name[64];

    /* 内存复用计划（v2.3，ln_pass_memory_reuse 生成） */
    uint32_t*      plan_offsets;          /* plan[tensor_id] = arena_offset */
    uint32_t       plan_offsets_size;     /* 字节数 = num_tensors * sizeof(uint32_t) */

    /* NPU delegate blobs（v2.4 — 外部编译器生成，嵌入 .ln） */
    LnIRNpuBlob*   npu_blobs;
    int            num_npu_blobs;
    int            max_npu_blobs;
} LnIRGraph;

/* =========================================================
 * 4. 图操作 API
 * ========================================================= */

LnIRGraph* ln_graph_create(int max_nodes, int max_tensors);
void       ln_graph_free(LnIRGraph* g);

/** 添加 tensor，返回 tensor ID（从 0 递增） */
int ln_graph_add_tensor(LnIRGraph* g, const char* name,
                        ln_dtype_t dtype,
                        const int32_t* shape, int ndim,
                        int is_constant);

/** 添加算子节点。若 op == OP_CUSTOM，custom_name 必填 */
int ln_graph_add_node(LnIRGraph* g, const char* name,
                      ln_opcode_t op,
                      const char* custom_name,
                      int num_inputs, const int* input_ids,
                      int num_outputs, const int* output_ids,
                      const void* params, size_t params_size);

/** 添加常量数据到 const_blob，返回 offset */
int ln_graph_add_const(LnIRGraph* g, const void* data, size_t size);

/** 标记图级输入/输出 tensor */
void ln_graph_set_input(LnIRGraph* g, int tensor_id);
void ln_graph_set_output(LnIRGraph* g, int tensor_id);

/** 拓扑排序。
 *  返回 LN_OK 或 LN_ERR_TOPO_SORT（有环）*/
ln_status_t ln_graph_topo_sort(LnIRGraph* g);

/** 形状推断（按拓扑序计算每 tensor 的 shape 和 required_bytes）。
 *  返回 LN_OK 或 LN_ERR_SHAPE_INFER（维度不兼容）*/
ln_status_t ln_graph_shape_infer(LnIRGraph* g);

/** 获取 tensor */
LnIRTensor* ln_graph_get_tensor(const LnIRGraph* g, int tid);

/* =========================================================
 * 5. NPU Delegate Blob 管理（v2.4）
 * ========================================================= */

/** 添加 NPU delegate blob，返回 blob 索引 */
int ln_graph_add_npu_blob(LnIRGraph* g, const char* name,
                          const char* npu_compatible,
                          const uint8_t* data, uint32_t size);

/** 获取 NPU blob */
LnIRNpuBlob* ln_graph_get_npu_blob(const LnIRGraph* g, int idx);

/** 图修改辅助 */
ln_status_t ln_graph_replace_node(LnIRGraph* g, int old_node_id, int new_node_id);
ln_status_t ln_graph_remove_node(LnIRGraph* g, int node_id);
ln_status_t ln_graph_insert_node(LnIRGraph* g, int new_node_id,
                                 int dst_node_id, int dst_input_idx);

/** 调试打印 */
void ln_graph_dump(const LnIRGraph* g);

#ifdef __cplusplus
}
#endif

#endif /* LN_GRAPH_IR_H */
