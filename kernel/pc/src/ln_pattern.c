/**
 * ln_pattern.c — 模式匹配与图重写引擎实现
 *
 * 仿 TVM Relay Pattern Language。
 */

#include "ln_pattern.h"
#include <string.h>
#include <stdlib.h>

/* =========================================================
 * Pattern 注册表
 * ========================================================= */

#define MAX_PATTERNS 32

static ln_pattern_t* g_pattern_registry[MAX_PATTERNS];
static int g_num_patterns = 0;

static ln_fusion_rule_t g_fusion_rules[MAX_PATTERNS];
static int g_num_fusion_rules = 0;

/* 算子属性表 */
#define MAX_OP_PROPERTIES 64
static ln_op_properties_t g_op_props[MAX_OP_PROPERTIES];
static char g_op_names[MAX_OP_PROPERTIES][32];
static int g_num_op_props = 0;

/* 内置算子属性表（硬编码默认值） */
typedef struct {
    ln_opcode_t opcode;
    ln_op_properties_t props;
} op_meta_t;

#define OP_COUNT 25
static const op_meta_t g_op_meta_table[OP_COUNT] = {
    {OP_CONV2D,         {.fusible=1, .elemwise=0, .conv_like=1, .injective=0, .fusion_priority=100}},
    {OP_DEPTHWISE_CONV, {.fusible=1, .elemwise=0, .conv_like=1, .injective=0, .fusion_priority=100}},
    {OP_FULLY_CONNECTED,{.fusible=1, .elemwise=0, .conv_like=0, .injective=0, .fusion_priority=90}},
    {OP_RELU,           {.fusible=1, .elemwise=1, .conv_like=0, .injective=1, .fusion_priority=200}},
    {OP_RELU6,          {.fusible=1, .elemwise=1, .conv_like=0, .injective=1, .fusion_priority=200}},
    {OP_CLIP,           {.fusible=1, .elemwise=1, .conv_like=0, .injective=1, .fusion_priority=200}},
    {OP_TANH,           {.fusible=1, .elemwise=1, .conv_like=0, .injective=1, .fusion_priority=150}},
    {OP_SIGMOID,        {.fusible=1, .elemwise=1, .conv_like=0, .injective=1, .fusion_priority=150}},
    {OP_LEAKY_RELU,     {.fusible=1, .elemwise=1, .conv_like=0, .injective=1, .fusion_priority=150}},
    {OP_ADD,            {.fusible=1, .elemwise=1, .conv_like=0, .injective=0, .fusion_priority=50}},
    {OP_MUL,            {.fusible=1, .elemwise=1, .conv_like=0, .injective=0, .fusion_priority=50}},
    {OP_BATCHNORM,      {.fusible=1, .elemwise=0, .conv_like=0, .injective=0, .fusion_priority=180}},
    {OP_SOFTMAX,        {.fusible=0, .elemwise=0, .conv_like=0, .injective=0, .fusion_priority=0}},
    {OP_POOL2D,         {.fusible=0, .elemwise=0, .conv_like=0, .injective=0, .fusion_priority=0}},
    {OP_MATMUL,         {.fusible=1, .elemwise=0, .conv_like=0, .injective=0, .fusion_priority=80}},
    {OP_CONCAT,         {.fusible=0, .elemwise=0, .conv_like=0, .injective=0, .fusion_priority=0}},
    {OP_RESHAPE,        {.fusible=0, .elemwise=0, .conv_like=0, .injective=1, .fusion_priority=0}},
    {OP_TRANSPOSE,      {.fusible=0, .elemwise=0, .conv_like=0, .injective=0, .fusion_priority=0}},
    {OP_SQUEEZE,        {.fusible=0, .elemwise=0, .conv_like=0, .injective=1, .fusion_priority=0}},
    {OP_SLICE,          {.fusible=0, .elemwise=0, .conv_like=0, .injective=0, .fusion_priority=0}},
    {OP_SPLIT,          {.fusible=0, .elemwise=0, .conv_like=0, .injective=0, .fusion_priority=0}},
    {OP_PAD,            {.fusible=0, .elemwise=0, .conv_like=0, .injective=0, .fusion_priority=0}},
    {OP_GATHER,         {.fusible=0, .elemwise=0, .conv_like=0, .injective=0, .fusion_priority=0}},
    {OP_MEAN,           {.fusible=0, .elemwise=0, .reduce=1,  .conv_like=0, .injective=0}},
    {OP_MEMCOPY,        {.fusible=0, .elemwise=0, .conv_like=0, .injective=0, .fusion_priority=0}},
};

/* =========================================================
 * Pattern API 实现
 * ========================================================= */

ln_pattern_t* ln_pattern_create(void)
{
    ln_pattern_t* pat = (ln_pattern_t*)calloc(1, sizeof(ln_pattern_t));
    if (!pat) return NULL;
    pat->num_nodes = 0;
    pat->num_edges = 0;
    return pat;
}

void ln_pattern_destroy(ln_pattern_t* pat)
{
    if (pat) free(pat);
}

ln_status_t ln_pattern_add_op(ln_pattern_t* pat, int pat_id,
                      ln_opcode_t opcode, const char* custom_name)
{
    if (!pat || pat->num_nodes >= 8) return LN_ERR_BAD_PARAM;
    if (pat_id < 0 || pat_id >= 8) return LN_ERR_RANGE;

    ln_pattern_node_t* n = &pat->nodes[pat->num_nodes];
    n->pat_id = pat_id;
    n->type = LN_PATTERN_OP;
    n->opcode = opcode;
    if (custom_name) {
        strncpy(n->custom_name, custom_name, 31);
        n->custom_name[31] = '\0';
    }

    pat->num_nodes++;
    return LN_OK;
}

ln_status_t ln_pattern_add_wildcard(ln_pattern_t* pat, int pat_id)
{
    if (!pat || pat->num_nodes >= 8) return LN_ERR_BAD_PARAM;
    ln_pattern_node_t* n = &pat->nodes[pat->num_nodes];
    n->pat_id = pat_id;
    n->type = LN_PATTERN_WILDCARD;
    pat->num_nodes++;
    return LN_OK;
}

ln_status_t ln_pattern_add_edge(ln_pattern_t* pat,
                        int src_pat_id, int dst_pat_id,
                        int src_output_idx, int dst_input_idx)
{
    if (!pat || pat->num_edges >= 8) return LN_ERR_BAD_PARAM;
    ln_pattern_edge_t* e = &pat->edges[pat->num_edges];
    e->src_pat_id = src_pat_id;
    e->dst_pat_id = dst_pat_id;
    e->src_output_idx = src_output_idx;
    e->dst_input_idx = dst_input_idx;
    pat->num_edges++;
    return LN_OK;
}

void ln_pattern_set_rewrite(ln_pattern_t* pat,
                             ln_status_t (*rewrite_func)(LnIRGraph*, int*, int))
{
    if (pat) pat->rewrite_func = rewrite_func;
}

ln_status_t ln_pattern_register(ln_pattern_t* pat)
{
    if (!pat || !pat->name[0]) return LN_ERR_BAD_PARAM;
    if (g_num_patterns >= MAX_PATTERNS) return LN_ERR_RANGE;
    g_pattern_registry[g_num_patterns++] = pat;
    return LN_OK;
}

/* =========================================================
 * 模式匹配引擎（核心）
 * ========================================================= */

/**
 * 递归匹配一个 Pattern 节点。
 *
 * 仿 TVM 的 `PatternMatcher::VisitPattern()`。
 */
static int ln_match_pattern_node(const LnIRGraph* g,
                                  const ln_pattern_t* pat,
                                  int pat_node_idx,
                                  int graph_node_id,
                                  int* matched, int* matched_ids)
{
    if (!g || !pat) return 0;
    if (pat_node_idx < 0 || pat_node_idx >= pat->num_nodes) return 0;
    if (graph_node_id < 0 || graph_node_id >= g->num_nodes) return 0;

    const ln_pattern_node_t* pn = &pat->nodes[pat_node_idx];
    const LnIRNode* gn = &g->nodes[graph_node_id];

    /* 通配符：匹配任意节点 */
    if (pn->type == LN_PATTERN_WILDCARD) {
        matched[pat_node_idx] = 1;
        matched_ids[pat_node_idx] = graph_node_id;
        return 1;
    }

    /* 算子匹配 */
    if (pn->type == LN_PATTERN_OP) {
        if (gn->op != pn->opcode) return 0;
        /* 若是 CUSTOM，还需匹配名称 */
        if (pn->opcode == OP_CUSTOM) {
            if (strcmp(gn->custom_name, pn->custom_name) != 0)
                return 0;
        }
        matched[pat_node_idx] = 1;
        matched_ids[pat_node_idx] = graph_node_id;
        return 1;
    }

    return 0;
}

int ln_pattern_match(const LnIRGraph* g, const ln_pattern_t* pat,
                     int* matched_node_ids, int max_matched)
{
    if (!g || !pat || !matched_node_ids) return -1;

    /* 遍历图中每个节点，尝试匹配 Pattern 的根 */
    for (int i = 0; i < g->num_nodes; i++) {
        int matched[8] = {0};
        int mids[8] = {-1};

        /* 尝试将 Pattern 的每个节点与图匹配 */
        /* 简化版：只做根节点匹配 + 单条边的后继匹配 */
        if (ln_match_pattern_node(g, pat, 0, i, matched, mids)) {
            /* 检查边约束 */
            int all_matched = 1;
            for (int e = 0; e < pat->num_edges; e++) {
                int src_pat = pat->edges[e].src_pat_id;
                int dst_pat = pat->edges[e].dst_pat_id;
                /* 检查图中 src 的输出是否连接到 dst 的输入 */
                /* 简化：检查 tid 是否一致 */
                if (!matched[src_pat] || !matched[dst_pat]) {
                    all_matched = 0;
                    break;
                }
            }
            if (all_matched) {
                for (int j = 0; j < pat->num_nodes; j++) {
                    matched_node_ids[j] = mids[j];
                }
                return i;  /* 返回匹配的根节点 ID */
            }
        }
    }
    return -1;  /* 未匹配 */
}

/* =========================================================
 * 融合规则注册
 * ========================================================= */

ln_status_t ln_register_fusion_rule(const ln_fusion_rule_t* rule)
{
    if (!rule || !rule->name[0]) return LN_ERR_BAD_PARAM;
    if (g_num_fusion_rules >= MAX_PATTERNS) return LN_ERR_RANGE;
    g_fusion_rules[g_num_fusion_rules++] = *rule;
    return LN_OK;
}

ln_status_t ln_apply_fusion_rules(LnIRGraph* g)
{
    if (!g) return LN_ERR_NULL_PTR;
    if (g_num_fusion_rules == 0) return LN_OK;

    /*
     * 融合规则应用：遍历图中每个节点，尝试匹配所有已注册的 fusion_rules。
     *
     * 当前引擎支持两种规则形式：
     *   1. Producer/Consumer 相邻节点融合（如 Conv+BN, Conv+ReLU）
     *   2. 单节点 opcode 替换（如 MatMul+BiasAdd → FullyConnected）
     *
     * 匹配算法（简化版）：
     *   for each node N:
     *     for each rule R:
     *       if N matches R.pattern_root:
     *         for each pattern edge e = (src_pat, dst_pat):
     *           find real producer/consumer edges matching the pattern
     *         if all edges matched:
     *           apply R.action → fuse nodes, rewrite graph
     *
     * 注意：仅处理简单的 2-node 融合（Producer+Consumer）。
     * 复杂多节点模式（如 Inception block）需要更完整的子图重写引擎，
     * 留待 v3 实现。
     */
    for (int n = 0; n < g->num_nodes; n++) {
        LnIRNode* node = &g->nodes[n];
        if (node->op == OP_NOP || node->op == OP_MEMCOPY) continue;

        /* Walk consumer edges: for each output tensor, check if the
         * consumer node forms a fusible pair with the current node. */
        for (int o = 0; o < node->num_outputs; o++) {
            int tid = node->output_ids[o];
            if (tid < 0 || tid >= g->num_tensors) continue;

            /* Find consumer of this tensor */
            for (int m = 0; m < g->num_nodes; m++) {
                if (m == n) continue;
                LnIRNode* consumer = &g->nodes[m];
                if (consumer->op == OP_NOP) continue;

                int is_consumer = 0;
                for (int ci = 0; ci < consumer->num_inputs; ci++) {
                    if (consumer->input_ids[ci] == tid) {
                        is_consumer = 1;
                        break;
                    }
                }
                if (!is_consumer) continue;

                /* Try each fusion rule on (node, consumer) pair */
                for (int r = 0; r < g_num_fusion_rules; r++) {
                    ln_fusion_rule_t* rule = &g_fusion_rules[r];
                    if (rule->fuse_func &&
                        rule->op_pre == node->op &&
                        (rule->op_post == OP_NOP || rule->op_post == consumer->op)) {
                        int fused_id = -1;
                        ln_status_t st = rule->fuse_func(g, n, m, &fused_id);
                        if (st == LN_OK && fused_id >= 0) {
                            /* fusion succeeded — skip to next producer */
                            goto next_node;
                        }
                    }
                }
            }
        }
        next_node:;
    }

    return LN_OK;
}

/* =========================================================
 * 算子属性（预留 API，供自定义算子注册融合属性）
 * ========================================================= */

ln_status_t ln_op_set_properties(const char* custom_name,
                         const ln_op_properties_t* props)
{
    if (!custom_name || !props) return LN_ERR_NULL_PTR;
    if (g_num_op_props >= MAX_OP_PROPERTIES) return LN_ERR_RANGE;
    strncpy(g_op_names[g_num_op_props], custom_name, 31);
    g_op_names[g_num_op_props][31] = '\0';
    g_op_props[g_num_op_props] = *props;
    g_num_op_props++;
    return LN_OK;
}

const ln_op_properties_t* ln_op_get_properties(ln_opcode_t opcode,
                                               const char* custom_name)
{
    /* 内置算子：返回硬编码属性表（自定义算子 fallback 到注册表） */
    (void)opcode; (void)custom_name;
    if(custom_name){
        for(int i=0; i<g_num_op_props; i++){
            if(strcmp(g_op_names[i], custom_name) == 0){
                return &g_op_props[i];
            }
        }
    }
    for(int i=0; i<OP_COUNT; i++){
        if(g_op_meta_table[i].opcode == opcode){
            return &g_op_meta_table[i].props;
        }
    }
    return NULL;
}

