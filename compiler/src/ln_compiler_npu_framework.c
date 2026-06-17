/**
 * ln_compiler_npu_framework.c — NPU 编译器框架实现
 *
 * 职责：
 *   1. 编译器注册表（静态数组）
 *   2. device_id → compatible 映射
 *   3. 子图提取（边界 tensor 检测）
 *   4. 图重写（NPU 子图 → OP_NPU_DELEGATE）
 *   5. 调用厂家 compile 回调 + 封装 blob 到 graph->npu_blobs
 */

#include "ln_compiler_npu.h"
#include "ln_graph_ir.h"
#include "ln_common.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

/* =========================================================
 * 编译器注册表
 * ========================================================= */

static ln_npu_compiler_t* s_compilers[LN_NPU_COMPILER_MAX];
static int                 s_num_compilers = 0;

void ln_npu_compiler_register(ln_npu_compiler_t* compiler)
{
    if (!compiler) return;
    if (s_num_compilers >= LN_NPU_COMPILER_MAX) {
        fprintf(stderr, "[npu_compiler] registry full (max %d)\n", LN_NPU_COMPILER_MAX);
        return;
    }
    s_compilers[s_num_compilers++] = compiler;
    printf("[npu_compiler] registered '%s' (compatible='%s')\n",
           compiler->name, compiler->compatible);
}

ln_npu_compiler_t* ln_npu_compiler_find(const char* compatible)
{
    if (!compatible) return NULL;
    for (int i = 0; i < s_num_compilers; i++) {
        if (s_compilers[i] && s_compilers[i]->compatible) {
            if (strcmp(s_compilers[i]->compatible, compatible) == 0)
                return s_compilers[i];
        }
    }
    return NULL;
}

/* =========================================================
 * device_id → DTS 节点映射
 * ========================================================= */

#define MAX_DEVICE_DTS 16

static struct {
    int            device_id;
    ln_dts_node_t  dts_node;
} s_device_dts[MAX_DEVICE_DTS];

static int s_num_device_dts = 0;

void ln_npu_compiler_set_device_compat(int device_id, const char* compatible)
{
    ln_dts_node_t node;
    memset(&node, 0, sizeof(node));
    if (compatible) {
        strncpy(node.compatible, compatible, LN_DTS_COMPAT_MAX - 1);
        node.compatible[LN_DTS_COMPAT_MAX - 1] = '\0';
    }
    ln_npu_compiler_set_dts_node(device_id, &node);
}

void ln_npu_compiler_set_dts_node(int device_id, const ln_dts_node_t* node)
{
    if (!node) return;
    for (int i = 0; i < s_num_device_dts; i++) {
        if (s_device_dts[i].device_id == device_id) {
            memcpy(&s_device_dts[i].dts_node, node, sizeof(ln_dts_node_t));
            return;
        }
    }
    if (s_num_device_dts < MAX_DEVICE_DTS) {
        s_device_dts[s_num_device_dts].device_id = device_id;
        memcpy(&s_device_dts[s_num_device_dts].dts_node, node, sizeof(ln_dts_node_t));
        s_num_device_dts++;
    }
}

const ln_dts_node_t* ln_npu_compiler_get_dts_node(int device_id)
{
    for (int i = 0; i < s_num_device_dts; i++) {
        if (s_device_dts[i].device_id == device_id)
            return &s_device_dts[i].dts_node;
    }
    return NULL;
}

const char* ln_npu_compiler_get_device_compat(int device_id)
{
    const ln_dts_node_t* node = ln_npu_compiler_get_dts_node(device_id);
    return node ? node->compatible : NULL;
}

/* =========================================================
 * 子图提取辅助 (性能优化版)
 * ========================================================= */

/** 检查 tensor 是否被非 NPU 节点消费 (使用位图加速) */
static int is_tensor_consumed_by_non_npu(const LnIRGraph* g, int tid,
                                         const uint8_t* is_npu_node_bitmap)
{
    for (int i = 0; i < g->num_nodes; i++) {
        LnIRNode* n = &g->nodes[i];
        if (n->op == OP_NOP) continue;

        /* 使用位图快速跳过 NPU 节点，比内层循环快得多 */
        if (is_npu_node_bitmap[i]) continue;

        /* 检查这个非 NPU 节点是否消费 tid */
        for (int j = 0; j < n->num_inputs; j++) {
            if (n->input_ids[j] == tid) return 1;
        }
    }
    return 0;
}

/** 收集边界 tensor（CPU↔NPU 跨设备边）- 性能优化版 */
static int collect_boundary_tensors(
    const LnIRGraph* g,
    const int* npu_node_ids, int num_npu,
    int* boundary_inputs,  int max_in,  int* num_in,
    int* boundary_outputs, int max_out, int* num_out)
{
    *num_in  = 0;
    *num_out = 0;

    /* 优化1: 构建节点是否为NPU的位图，时间复杂度 O(N) */
    uint8_t* is_npu_node_bitmap = (uint8_t*)calloc(g->num_nodes, sizeof(uint8_t));
    if (!is_npu_node_bitmap) return LN_ERR_OOM;
    for (int i = 0; i < num_npu; i++) {
        is_npu_node_bitmap[npu_node_ids[i]] = 1;
    }

    /* 优化2: 构建 Tensor -> Producer Node 的映射，时间复杂度 O(N*E) */
    int* tensor_producer = (int*)malloc(g->num_tensors * sizeof(int));
    if (!tensor_producer) { 
        free(is_npu_node_bitmap); 
        return LN_ERR_OOM; 
    }
    
    /* 初始化为 -1 表示没有生产者 (输入张量) */
    memset(tensor_producer, -1, g->num_tensors * sizeof(int));
    for (int i = 0; i < g->num_nodes; i++) {
        LnIRNode* n = &g->nodes[i];
        for (int j = 0; j < n->num_outputs; j++) {
            int out_tid = n->output_ids[j];
            if (out_tid >= 0 && out_tid < g->num_tensors) {
                tensor_producer[out_tid] = i;
            }
        }
    }

    /* 主遍历逻辑 */
    for (int i = 0; i < num_npu; i++) {
        LnIRNode* node = &g->nodes[npu_node_ids[i]];
        if (node->op == OP_NOP) continue;

        /* 检查输入：来自非 NPU 节点的 tensor = boundary input */
        for (int j = 0; j < node->num_inputs; j++) {
            int tid = node->input_ids[j];
            if (tid < 0) continue;

            /* 优化3: O(1) 查找生产者，O(1) 判断是否在 NPU 内 */
            int producer_nid = tensor_producer[tid];
            int producer_in_npu = (producer_nid >= 0) ? is_npu_node_bitmap[producer_nid] : 0;

            if (!producer_in_npu) {
                /* 来自 CPU 侧的输入 → boundary input */
                /* 去重检查 */
                int exists = 0;
                for (int x = 0; x < *num_in; x++) {
                    if (boundary_inputs[x] == tid) { exists = 1; break; }
                }
                if (!exists && *num_in < max_in) {
                    boundary_inputs[(*num_in)++] = tid;
                }
            }
        }

        /* 检查输出：被非 NPU 节点消费的 tensor = boundary output */
        for (int j = 0; j < node->num_outputs; j++) {
            int tid = node->output_ids[j];
            if (tid < 0) continue;

            if (is_tensor_consumed_by_non_npu(g, tid, is_npu_node_bitmap)) {
                /* 去重 */
                int exists = 0;
                for (int x = 0; x < *num_out; x++) {
                    if (boundary_outputs[x] == tid) { exists = 1; break; }
                }
                if (!exists && *num_out < max_out) {
                    boundary_outputs[(*num_out)++] = tid;
                }
            }
        }
    }

    /* 图级输出也可能是 boundary */
    for (int o = 0; o < g->num_graph_outputs; o++) {
        int tid = g->graph_out_ids[o];
        if (tid < 0) continue;
        
        int producer_nid = tensor_producer[tid];
        /* 如果这个输出 tensor 由 NPU 节点产生，加入 boundary outputs */
        if (producer_nid >= 0 && is_npu_node_bitmap[producer_nid]) {
            int exists = 0;
            for (int x = 0; x < *num_out; x++) {
                if (boundary_outputs[x] == tid) { exists = 1; break; }
            }
            if (!exists && *num_out < max_out) {
                boundary_outputs[(*num_out)++] = tid;
            }
        }
    }

    free(is_npu_node_bitmap);
    free(tensor_producer);
    return 0;
}

/* =========================================================
 * 高层 API：编译图中所有 NPU 子图
 * ========================================================= */

/* TODO: 实现 多NPU 编译器 */
ln_status_t ln_npu_compiler_compile_graph(LnIRGraph* graph)
{
    if (!graph) return LN_ERR_NULL_PTR;

    /* --- Phase 1: 扫描 NPU 节点，按 device_id 分组 --- */

    /* 当前简化：所有 NPU 节点归为一组。
     * 未来可扩展为按 device_id 分组（支持多 NPU 异构）。*/
    int npu_nodes[256];  /* max NPU nodes per graph */
    int num_npu = 0;

    for (int i = 0; i < graph->num_nodes; i++) {
        LnIRNode* node = &graph->nodes[i];
        if (node->op == OP_NOP || node->op == OP_MEMCOPY) continue;

        /* device_id 在 NPU 范围（1-2, 4-5 等） */
        int dev = (int)node->target_device;
        if (dev == DEVICE_NPU || (dev >= 4 && dev <= 9)) {
            if (num_npu < 256) {
                npu_nodes[num_npu++] = i;
            }
        }
    }

    if (num_npu == 0) {
        printf("[npu_compiler] no NPU nodes found, skip\n");
        return LN_OK;
    }

    printf("[npu_compiler] found %d NPU nodes\n", num_npu);

    /* --- Phase 2: 查找编译器 + DTS 节点 --- */

    /* 取第一个 NPU 节点的 device_id 查找 DTS 节点 */
    int device_id = (int)graph->nodes[npu_nodes[0]].target_device;
    const ln_dts_node_t* dts_node = ln_npu_compiler_get_dts_node(device_id);

    if (!dts_node || !dts_node->compatible[0]) {
        fprintf(stderr, "[npu_compiler] ERROR: no DTS node for device_id=%d\n"
                        "  call ln_npu_compiler_set_dts_node() before this pass.\n",
                device_id);
        return LN_ERR_BAD_PARAM;
    }

    const char* compat = dts_node->compatible;
    printf("[npu_compiler] DTS node: compatible='%s', alignment=%u, mem_size=%uKB\n",
           compat, dts_node->alignment, dts_node->mem_size / 1024);

    ln_npu_compiler_t* compiler = ln_npu_compiler_find(compat);
    if (!compiler) {
        fprintf(stderr, "[npu_compiler] ERROR: no compiler for compatible='%s'\n"
                        "  registered compilers:", compat);
        for (int i = 0; i < s_num_compilers; i++) {
            fprintf(stderr, " '%s'", s_compilers[i]->compatible);
        }
        fprintf(stderr, "\n");
        return LN_ERR_BAD_PARAM;
    }

    printf("[npu_compiler] using '%s' for compatible='%s'\n",
           compiler->name, compat);

    /* --- Phase 3: 调用编译器生成 blob --- */

    if (!compiler->compile) {
        fprintf(stderr, "[npu_compiler] ERROR: compiler has no compile callback\n");
        return LN_ERR_BAD_PARAM;
    }

    uint8_t* blob_data = NULL;
    size_t   blob_size = 0;

    ln_status_t st = compiler->compile(
        compiler->ctx,
        graph,
        npu_nodes,
        num_npu,
        dts_node,
        &blob_data,
        &blob_size);

    if (st != LN_OK) {
        fprintf(stderr, "[npu_compiler] compile failed: %d\n", st);
        return st;
    }

    printf("[npu_compiler] compiled blob: %zu bytes\n", blob_size);

    /* --- Phase 4: 存 blob 到 graph --- */

    /* 生成 blob 名称 */
    char blob_name[32];
    snprintf(blob_name, sizeof(blob_name), "npu_blob_%d", graph->num_npu_blobs);

    int blob_idx = ln_graph_add_npu_blob(
        graph, blob_name, compat, blob_data, (uint32_t)blob_size);

    free(blob_data);  /* blob data 已拷贝到 graph 中 */

    if (blob_idx < 0) {
        fprintf(stderr, "[npu_compiler] failed to add blob to graph\n");
        return LN_ERR_OOM;
    }

    /* --- Phase 5: 图重写（NPU 子图 → OP_NPU_DELEGATE） --- */

    /* 5a. 收集边界 tensor */
    /* 修复：使用 memset 初始化数组，避免全0带来的逻辑歧义 */
    int boundary_in[LN_MAX_OP_INPUTS];
    int boundary_out[LN_MAX_OP_OUTPUTS];
    memset(boundary_in, -1, sizeof(boundary_in));
    memset(boundary_out, -1, sizeof(boundary_out));
    
    int num_boundary_in = 0, num_boundary_out = 0;

    collect_boundary_tensors(
        graph, npu_nodes, num_npu,
        boundary_in,  LN_MAX_OP_INPUTS,  &num_boundary_in,
        boundary_out, LN_MAX_OP_OUTPUTS, &num_boundary_out);

    printf("[npu_compiler] boundary: %d inputs, %d outputs\n",
           num_boundary_in, num_boundary_out);

    if (num_boundary_in > LN_MAX_OP_INPUTS || num_boundary_out > LN_MAX_OP_OUTPUTS) {
        fprintf(stderr, "[npu_compiler] ERROR: boundary tensors exceed slot limit (%d/%d)\n",
                num_boundary_in, num_boundary_out);
        return LN_ERR_RANGE;
    }

    /* 5b. 创建 OP_NPU_DELEGATE 节点 */
    char delegate_name[48];
    snprintf(delegate_name, sizeof(delegate_name), "NPU_Delegate_%d", blob_idx);

    /* 构造 params：将 npu_blob_idx 封装为参数 */
    uint16_t blob_idx_u16 = (uint16_t)blob_idx;
    int delegate_nid = ln_graph_add_node(
        graph, delegate_name,
        OP_NPU_DELEGATE, NULL,
        num_boundary_in,  boundary_in,
        num_boundary_out, boundary_out,
        &blob_idx_u16, sizeof(blob_idx_u16));

    if (delegate_nid < 0) {
        fprintf(stderr, "[npu_compiler] failed to create OP_NPU_DELEGATE node\n");
        return LN_ERR_OOM;
    }

    /* 设置 delegate 节点的 target_device 和 npu_blob_idx */
    graph->nodes[delegate_nid].target_device = (ln_device_id_t)device_id;
    graph->nodes[delegate_nid].npu_blob_idx  = (uint16_t)blob_idx;

    /* 5c. 重连消费者：
     *   所有非 NPU 节点如果消费了 boundary output tensor，
     *   改为消费 delegate 节点的对应输出槽位。
     *
     *   注意：delegate 输出槽位顺序与 boundary_out 一致。
     */
     
    /* 构建位图加速 Phase 5c 的判断 */
    uint8_t* is_npu_node_bitmap_5c = (uint8_t*)calloc(graph->num_nodes, sizeof(uint8_t));
    if (!is_npu_node_bitmap_5c) return LN_ERR_OOM;
    for (int i = 0; i < num_npu; i++) {
        is_npu_node_bitmap_5c[npu_nodes[i]] = 1;
    }

    for (int o = 0; o < num_boundary_out; o++) {
        int old_tid = boundary_out[o];                  /* 原 NPU 输出 tensor */
        int new_tid = graph->nodes[delegate_nid].output_ids[o];  /* delegate 新输出 tensor */

        /* 遍历所有非 NPU 节点，重指向 */
        for (int i = 0; i < graph->num_nodes; i++) {
            LnIRNode* n = &graph->nodes[i];
            if (n->op == OP_NOP) continue;

            /* 使用位图快速跳过 NPU 子图节点（即将被标记为 NOP） */
            if (is_npu_node_bitmap_5c[i]) continue;

            /* 跳过刚创建的 delegate 节点自身 */
            if (i == delegate_nid) continue;

            /* 重指向 */
            for (int j = 0; j < n->num_inputs; j++) {
                if (n->input_ids[j] == old_tid) {
                    n->input_ids[j] = new_tid;
                }
            }
        }

        /* 图级输出也可能需要更新 */
        for (int go = 0; go < graph->num_graph_outputs; go++) {
            if (graph->graph_out_ids[go] == old_tid) {
                graph->graph_out_ids[go] = new_tid;
            }
        }
    }
    
    free(is_npu_node_bitmap_5c); /* 释放位图 */

    /* 5d. 标记旧的 NPU 子图节点为 NOP，并清理内部中间张量 */
    for (int i = 0; i < num_npu; i++) {
        LnIRNode* old_node = &graph->nodes[npu_nodes[i]];
        
        /* 优化：将 NPU 子图内部的中间张量从图中剥离，防止后续内存分配 Pass 为其分配内存 */
        for (int j = 0; j < old_node->num_outputs; j++) {
            int out_tid = old_node->output_ids[j];
            if (out_tid < 0) continue;

            /* 检查该输出是否是边界输出 */
            int is_boundary = 0;
            for (int k = 0; k < num_boundary_out; k++) {
                if (boundary_out[k] == out_tid) {
                    is_boundary = 1;
                    break;
                }
            }

            /* 如果不是边界输出，说明是 NPU 内部中间张量，标记为无效/释放 */
            if (!is_boundary) {
                /* 假设你的 IR 中有标记张量无效的机制，例如设大小为0或标记位 */
                memset(graph->tensors[out_tid].shape, -1, sizeof(graph->tensors[out_tid].shape));//标记为unused
                printf("[npu_compiler] Marked internal tensor %d as dead\n", out_tid);
            }
        }
        
        old_node->op = OP_NOP;
    }

    printf("[npu_compiler] rewrote %d NPU nodes → 1 OP_NPU_DELEGATE (blob_idx=%d)\n",
           num_npu, blob_idx);

    return LN_OK;
}
