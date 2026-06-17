/**
 * ln_graph_dump.c — LightNet 计算图调试打印
 *
 * 将 LnIRGraph 的内容以可读格式输出到 stdout。
 * PC 端编译器使用，嵌入式端不适用。
 */

#include "ln_graph_ir.h"
#include <stdio.h>

void ln_graph_dump(const LnIRGraph* g)
{
    if (!g) { printf("(null graph)\n"); return; }

    printf("=== LnIRGraph: %s ===\n", g->model_name[0] ? g->model_name : "(unnamed)");
    printf("Nodes: %d, Tensors: %d\n", g->num_nodes, g->num_tensors);
    printf("Graph inputs: [");
    for (int i = 0; i < g->num_graph_inputs; i++)
        printf(" T%d", g->graph_in_ids[i]);
    printf(" ], outputs: [");
    for (int i = 0; i < g->num_graph_outputs; i++)
        printf(" T%d", g->graph_out_ids[i]);
    printf(" ]\n\n");

    printf("--- Tensors ---\n");
    for (int i = 0; i < g->num_tensors; i++) {
        const LnIRTensor* t = &g->tensors[i];
        printf("  T%d: %-20s shape=[", i, t->name);
        for (int d = 0; d < LN_MAX_DIMS; d++) {
            if (d > 0) printf(",");
            if (t->shape[d] == -1) printf("?");
            else if (t->shape[d] == -2) printf("dyn");
            else printf("%d", t->shape[d]);
        }
        printf("] dtype=%d const=%d req_bytes=%u\n",
               t->dtype, t->is_constant, t->required_bytes);
    }

    printf("\n--- Nodes ---\n");
    for (int i = 0; i < g->num_nodes; i++) {
        const LnIRNode* n = &g->nodes[i];
        printf("  N%d [%s] op=%d %s\n",
               i, n->name, n->op,
               n->custom_name[0] ? n->custom_name : "");
        printf("      inputs: [");
        for (int j = 0; j < n->num_inputs; j++)
            printf(" T%d", n->input_ids[j]);
        printf(" ], outputs: [");
        for (int j = 0; j < n->num_outputs; j++)
            printf(" T%d", n->output_ids[j]);
        printf(" ]\n");
    }
}
