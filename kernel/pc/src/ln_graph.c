/**
 * ln_graph.c — LightNet 计算图 IR 实现
 *
 * 对应 ln_graph_ir.h 中所有声明函数的实现。
 * PC 端编译器使用，嵌入式端不适用（依赖 malloc）。
 */

#include "ln_graph_ir.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 参数结构体和形状推断已拆分到独立文件：
 *   - 参数结构体:    include/ln_op_params.h
 *   - 形状推断:      kernel/pc/src/ln_shape_infer.c
 *   - 调试打印:      kernel/pc/src/ln_graph_dump.c
 */

/* =========================================================
 * 1. 图创建 / 销毁
 * ========================================================= */

LnIRGraph* ln_graph_create(int max_nodes, int max_tensors)
{
    if (max_nodes <= 0 || max_tensors <= 0) return NULL;

    LnIRGraph* g = (LnIRGraph*)calloc(1, sizeof(LnIRGraph));
    if (!g) return NULL;

    g->nodes = (LnIRNode*)calloc((size_t)max_nodes, sizeof(LnIRNode));
    g->tensors = (LnIRTensor*)calloc((size_t)max_tensors, sizeof(LnIRTensor));
    if (!g->nodes || !g->tensors) {
        free(g->nodes);
        free(g->tensors);
        free(g);
        return NULL;
    }

    g->max_nodes   = max_nodes;
    g->max_tensors = max_tensors;
    g->num_nodes   = 0;
    g->num_tensors = 0;
    g->const_blob       = NULL;
    g->const_blob_size   = 0;
    g->const_blob_capacity = 0;
    g->num_graph_inputs  = 0;
    g->num_graph_outputs = 0;
    g->model_name[0] = '\0';
    g->npu_blobs        = NULL;
    g->num_npu_blobs    = 0;
    g->max_npu_blobs    = 0;

    return g;
}

void ln_graph_free(LnIRGraph* g)
{
    if (!g) return;
    /* 释放各节点参数 */
    for (int i = 0; i < g->num_nodes; i++)
        free(g->nodes[i].params);
    /* 释放 NPU blob 数据 */
    if (g->npu_blobs) {
        for (int i = 0; i < g->num_npu_blobs; i++)
            free(g->npu_blobs[i].data);
        free(g->npu_blobs);
    }
    free(g->const_blob);
    free(g->plan_offsets);       /* memory_reuse pass 分配 */
    free(g->nodes);
    free(g->tensors);
    free(g);
}

/* =========================================================
 * 2. Tensor 操作
 * ========================================================= */

int ln_graph_add_tensor(LnIRGraph* g, const char* name,
                        ln_dtype_t dtype,
                        const int32_t* shape, int ndim,
                        int is_constant)
{
    if (!g || !name) return -1;
    if (g->num_tensors >= g->max_tensors) return -1;

    int tid = g->num_tensors;
    LnIRTensor* t = &g->tensors[tid];

    memset(t, 0, sizeof(LnIRTensor));
    strncpy(t->name, name, 31);
    t->name[31] = '\0';
    t->dtype = (uint8_t)dtype;
    t->is_constant = (uint8_t)(is_constant ? 1 : 0);
    t->is_input  = 0;
    t->is_output = 0;
    t->scale      = 1.0f;
    t->zero_point = 0;
    t->const_offset = 0;
    t->const_size   = 0;
    t->required_bytes = 0;

    if (shape && ndim > 0) {
        int d = (ndim > LN_MAX_DIMS) ? LN_MAX_DIMS : ndim;
        for (int i = 0; i < d; i++)
            t->shape[i] = shape[i];
    }

    g->num_tensors++;
    return tid;
}

LnIRTensor* ln_graph_get_tensor(const LnIRGraph* g, int tid)
{
    if (!g || tid < 0 || tid >= g->num_tensors) return NULL;
    return &g->tensors[tid];
}

int ln_graph_add_const(LnIRGraph* g, const void* data, size_t size)
{
    if (!g || !data || size == 0) return -1;

    /* 扩容 */
    size_t new_cap = g->const_blob_size + size;
    if (new_cap > g->const_blob_capacity) {
        size_t cap = (g->const_blob_capacity == 0) ? 4096 : g->const_blob_capacity * 2;
        while (cap < new_cap) cap *= 2;
        uint8_t* new_blob = (uint8_t*)realloc(g->const_blob, cap);
        if (!new_blob) return -1;
        g->const_blob = new_blob;
        g->const_blob_capacity = cap;
    }

    int offset = (int)g->const_blob_size;
    memcpy(g->const_blob + g->const_blob_size, data, size);
    g->const_blob_size += size;
    return offset;
}

void ln_graph_set_input(LnIRGraph* g, int tensor_id)
{
    if (!g || tensor_id < 0 || tensor_id >= g->num_tensors) return;
    if (g->num_graph_inputs >= LN_MAX_OP_INPUTS) return;
    g->graph_in_ids[g->num_graph_inputs++] = tensor_id;
    g->tensors[tensor_id].is_input = 1;
}

void ln_graph_set_output(LnIRGraph* g, int tensor_id)
{
    if (!g || tensor_id < 0 || tensor_id >= g->num_tensors) return;
    if (g->num_graph_outputs >= LN_MAX_OP_OUTPUTS) return;
    g->graph_out_ids[g->num_graph_outputs++] = tensor_id;
    g->tensors[tensor_id].is_output = 1;
}

/* =========================================================
 * 3. 节点操作
 * ========================================================= */

int ln_graph_add_node(LnIRGraph* g, const char* name,
                      ln_opcode_t op,
                      const char* custom_name,
                      int num_inputs, const int* input_ids,
                      int num_outputs, const int* output_ids,
                      const void* params, size_t params_size)
{
    if (!g || !name) return -1;
    if (g->num_nodes >= g->max_nodes) return -1;

    /* 防御：检查 IO 槽位是否超出限制 */
    if (num_inputs > LN_MAX_OP_INPUTS) {
        fprintf(stderr, "ERROR: ln_graph_add_node('%s'): num_inputs=%d > LN_MAX_OP_INPUTS(%d)\n",
                name, num_inputs, LN_MAX_OP_INPUTS);
        return -1;
    }
    if (num_outputs > LN_MAX_OP_OUTPUTS) {
        fprintf(stderr, "ERROR: ln_graph_add_node('%s'): num_outputs=%d > LN_MAX_OP_OUTPUTS(%d)\n",
                name, num_outputs, LN_MAX_OP_OUTPUTS);
        return -1;
    }

    int nid = g->num_nodes;
    LnIRNode* n = &g->nodes[nid];

    memset(n, 0, sizeof(LnIRNode));
    strncpy(n->name, name, 31);
    n->name[31] = '\0';
    n->op = op;
    n->num_inputs  = num_inputs;
    n->num_outputs = num_outputs;
    n->params      = NULL;
    n->params_size = 0;
    n->id          = nid;
    n->next        = NULL;
    n->target_device = 0;
    n->npu_blob_idx  = LN_NPU_BLOB_NONE;  /* 0xFFFF = 未使用 NPU delegate */

    if (custom_name && custom_name[0]) {
        strncpy(n->custom_name, custom_name, 47);
        n->custom_name[47] = '\0';
    }

    for (int i = 0; i < n->num_inputs; i++)
        n->input_ids[i] = input_ids ? input_ids[i] : -1;

    /* 输出 tensor：若 output_ids[i] == -1，自动创建新 tensor */
    for (int i = 0; i < n->num_outputs; i++) {
        int oid = (output_ids && output_ids[i] >= 0) ? output_ids[i] : -1;
        if (oid < 0) {
            /* 自动创建输出 tensor */
            char buf[40];
            snprintf(buf, sizeof(buf), "%s_out%d", name, i);
            oid = ln_graph_add_tensor(g, buf,
                                      LN_DTYPE_FLOAT32,
                                      NULL, 0,  /* shape 稍后由 shape_infer 填充 */
                                      0);       /* is_constant = 0 */
        }
        /* 始终设置为节点输出 */
        if (oid >= 0 && oid < g->num_tensors)
            g->tensors[oid].is_output = 0;  /* 图级输出由 ln_graph_set_output 决定 */
        n->output_ids[i] = oid;
    }

    /* 复制 params */
    if (params && params_size > 0) {
        n->params = malloc(params_size);
        if (n->params) {
            memcpy(n->params, params, params_size);
            n->params_size = params_size;
        }
    }

    g->num_nodes++;
    return nid;
}

/* =========================================================
 * 4. 拓扑排序（Kahn 算法）
 *
 * 边语义：node.input_ids[] → 生产该 tensor 的 node
 * 入度 = 有多少个别的节点生产了我的输入 tensor
 * ========================================================= */

ln_status_t ln_graph_topo_sort(LnIRGraph* g)
{
    if (!g) return LN_ERR_NULL_PTR;
    if (g->num_nodes <= 1) return LN_OK;

    /* ---------- 1. 计算入度 ---------- */
    int* indegree = (int*)calloc((size_t)g->num_nodes, sizeof(int));
    if (!indegree) return LN_ERR_OOM;

    for (int i = 0; i < g->num_nodes; i++) {
        LnIRNode* n = &g->nodes[i];
        for (int j = 0; j < n->num_inputs; j++) {
            int tid = n->input_ids[j];
            if (tid < 0) continue;
            /* 找生产 tensor tid 的节点 */
            for (int k = 0; k < g->num_nodes; k++) {
                if (k == i) continue;
                for (int l = 0; l < g->nodes[k].num_outputs; l++) {
                    if (g->nodes[k].output_ids[l] == tid) {
                        indegree[i]++;
                        k = g->num_nodes;  /* 跳出 k 循环 */
                        break;
                    }
                }
            }
        }
    }

    /* ---------- 2. Kahn BFS ---------- */
    int* queue = (int*)malloc(sizeof(int) * g->num_nodes);
    if (!queue) { free(indegree); return LN_ERR_OOM; }
    int qh = 0, qt = 0;

    for (int i = 0; i < g->num_nodes; i++)
        if (indegree[i] == 0) queue[qt++] = i;

    int* order = (int*)malloc(sizeof(int) * g->num_nodes);
    if (!order) { free(indegree); free(queue); return LN_ERR_OOM; }
    int cnt = 0;

    while (qh < qt) {
        int cur = queue[qh++];
        order[cnt++] = cur;

        /* 找 cur 的消费者（后继），入度 -1 */
        for (int i = 0; i < g->num_nodes; i++) {
            if (i == cur) continue;
            LnIRNode* m = &g->nodes[i];
            int is_consumer = 0;
            for (int j = 0; j < m->num_inputs; j++) {
                int tid = m->input_ids[j];
                if (tid < 0) continue;
                for (int k = 0; k < g->nodes[cur].num_outputs; k++) {
                    if (g->nodes[cur].output_ids[k] == tid) {
                        is_consumer = 1;
                        break;
                    }
                }
                if (is_consumer) break;
            }
            if (is_consumer) {
                indegree[i]--;
                if (indegree[i] == 0)
                    queue[qt++] = i;
            }
        }
    }

    free(indegree);
    free(queue);

    if (cnt != g->num_nodes) {
        free(order);
        fprintf(stderr, "[topo_sort] Cycle detected!\n");
        return LN_ERR_TOPO_SORT;
    }

    /* ---------- 3. 按拓扑序重排 ---------- */
    LnIRNode* tmp = (LnIRNode*)malloc(sizeof(LnIRNode) * (size_t)g->num_nodes);
    if (!tmp) { free(order); return LN_ERR_OOM; }
    memcpy(tmp, g->nodes, sizeof(LnIRNode) * (size_t)g->num_nodes);

    for (int i = 0; i < cnt; i++) {
        g->nodes[i] = tmp[order[i]];
        g->nodes[i].id  = i;
        g->nodes[i].next = (i + 1 < cnt) ? &g->nodes[i + 1] : NULL;
    }
    g->num_nodes = cnt;

    free(tmp);
    free(order);
    return LN_OK;
}

/* =========================================================
 * 5. 图修改辅助 API
 * ========================================================= */

ln_status_t ln_graph_replace_node(LnIRGraph* g, int old_node_id, int new_node_id)
{
    if (!g) return LN_ERR_NULL_PTR;
    if (old_node_id < 0 || old_node_id >= g->num_nodes) return LN_ERR_RANGE;
    if (new_node_id < 0 || new_node_id >= g->num_nodes) return LN_ERR_RANGE;

    LnIRNode* old = &g->nodes[old_node_id];
    LnIRNode* new = &g->nodes[new_node_id];

    /* 将所有引用 old 输出的输入重指向 new 输出 */
    for (int i = 0; i < g->num_nodes; i++) {
        if (i == old_node_id) continue;
        LnIRNode* m = &g->nodes[i];
        for (int j = 0; j < m->num_inputs; j++) {
            /* 简化：假设单输出 */
            if (old->num_outputs > 0 &&
                m->input_ids[j] == old->output_ids[0] &&
                new->num_outputs > 0) {
                m->input_ids[j] = new->output_ids[0];
            }
        }
    }

    /* 标记 old 为 dead */
    old->op = OP_NOP;
    if (old->num_outputs > 0)
        old->output_ids[0] = -1;
    return LN_OK;
}

ln_status_t ln_graph_remove_node(LnIRGraph* g, int node_id)
{
    if (!g || node_id < 0 || node_id >= g->num_nodes) return LN_ERR_BAD_PARAM;

    LnIRNode* n = &g->nodes[node_id];
    /* 检查是否有消费者 */
    for (int i = 0; i < g->num_nodes; i++) {
        if (i == node_id) continue;
        for (int j = 0; j < g->nodes[i].num_inputs; j++) {
            for (int k = 0; k < n->num_outputs; k++) {
                if (g->nodes[i].input_ids[j] == n->output_ids[k])
                    return LN_ERR_CONSTRAINT; /* 仍有消费者，不能删 */
            }
        }
    }

    n->op = OP_NOP;
    for (int i = 0; i < n->num_outputs; i++)
        n->output_ids[i] = -1;
    return LN_OK;
}

ln_status_t ln_graph_insert_node(LnIRGraph* g, int new_node_id,
                         int dst_node_id, int dst_input_idx)
{
    if (!g) return LN_ERR_NULL_PTR;
    if (new_node_id < 0 || new_node_id >= g->num_nodes) return LN_ERR_RANGE;
    if (dst_node_id < 0 || dst_node_id >= g->num_nodes) return LN_ERR_RANGE;
    if (dst_input_idx < 0 || dst_input_idx >= g->nodes[dst_node_id].num_inputs)
        return LN_ERR_RANGE;

    /* 将 dst 的第 dst_input_idx 个输入重指向 new 的输出 */
    LnIRNode* dst = &g->nodes[dst_node_id];
    LnIRNode* nw = &g->nodes[new_node_id];
    if (nw->num_outputs > 0)
        dst->input_ids[dst_input_idx] = nw->output_ids[0];
    return LN_OK;
}
/* (调试打印已移至 ln_graph_dump.c) */

/* =========================================================
 * 6. NPU Delegate Blob 管理（v2.4）
 * ========================================================= */

#define LN_NPU_BLOB_CHUNK  8

int ln_graph_add_npu_blob(LnIRGraph* g, const char* name,
                          const char* npu_compatible,
                          const uint8_t* data, uint32_t size)
{
    if (!g || !name || !npu_compatible || !data || size == 0) return -1;

    /* 按需扩展数组 */
    if (g->num_npu_blobs >= g->max_npu_blobs) {
        int new_max = g->max_npu_blobs + LN_NPU_BLOB_CHUNK;
        LnIRNpuBlob* tmp = (LnIRNpuBlob*)realloc(g->npu_blobs,
                                                   (size_t)new_max * sizeof(LnIRNpuBlob));
        if (!tmp) return -1;
        g->npu_blobs = tmp;
        g->max_npu_blobs = new_max;
    }

    int idx = g->num_npu_blobs;
    LnIRNpuBlob* blob = &g->npu_blobs[idx];

    memcpy(blob->name, name, 31);
    blob->name[31] = '\0';
    memcpy(blob->npu_compatible, npu_compatible, 31);
    blob->npu_compatible[31] = '\0';

    blob->data = (uint8_t*)malloc(size);
    if (!blob->data) return -1;
    memcpy(blob->data, data, size);
    blob->size = size;

    g->num_npu_blobs++;
    return idx;
}

LnIRNpuBlob* ln_graph_get_npu_blob(const LnIRGraph* g, int idx)
{
    if (!g || idx < 0 || idx >= g->num_npu_blobs) return NULL;
    return &g->npu_blobs[idx];
}
