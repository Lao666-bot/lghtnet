/**
 * example_custom_op.c — 自定义算子融入 LightNet 优化框架的完整示例
 *
 * 编译：
 *   cd ../.. && gcc -std=c99 -Wall -Iinclude -Ikernel/pc/include \
 *       kernel/pc/test/example_custom_op.c \
 *       kernel/pc/src/ln_graph.c \
 *       kernel/pc/src/ln_shape_infer.c \
 *       kernel/pc/src/ln_graph_dump.c \
 *       kernel/pc/src/ln_pass.c \
 *       kernel/pc/src/ln_pattern.c \
 *       kernel/pc/src/ln_codegen.c \
 *       kernel/pc/src/ln_op_meta.c \
 *       -o build/example_custom_op.exe -lm
 *
 * 功能演示：
 *   1. 定义自定义算子 "MyReLU"
 *   2. 注册自定义 Pass（MyReLU 特定的优化）
 *   3. 注册融合规则（Conv2D + MyReLU → ConvReLU）
 *   4. 构建计算图：Input → Conv2D → MyReLU → Output
 *   5. 运行 Pass 调度表（fuse_conv_bn + DCE）
 *   6. 生成 .ln 文件
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ln_graph_ir.h"
#include "ln_pass.h"
#include "ln_pattern.h"
#include "ln_codegen.h"
#include "ln_op_params.h"

/* =========================================================
 * 1. 自定义算子的参数结构体
 * ========================================================= */
typedef struct {
    float negative_slope;   /* 负值斜率，=0 则为 ReLU，>0 则为 LeakyReLU */
} MyReLUParams;

/* =========================================================
 * 2. 自定义 Pass：折叠重复的 MyReLU
 * ========================================================= */
static ln_status_t my_pass_fold_myrelu(LnIRGraph* g, void* opts)
{
    (void)opts;
    printf("  [my_pass_fold_myrelu] Scanning graph for duplicate MyReLU...\n");

    int folded = 0;
    for (int i = 0; i < g->num_nodes; i++) {
        LnIRNode* n = &g->nodes[i];
        if (n->op != OP_CUSTOM) continue;
        if (n->custom_name[0] == '\0' || strcmp(n->custom_name, "MyReLU") != 0) continue;

        /* 检查输出是否连接到另一个 MyReLU */
        for (int j = 0; j < g->num_nodes; j++) {
            if (j == i) continue;
            LnIRNode* m = &g->nodes[j];
            if (m->op != OP_CUSTOM) continue;
            if (strcmp(m->custom_name, "MyReLU") != 0) continue;

            /* 检查 n 的输出是否连接到 m 的输入 */
            for (int k = 0; k < m->num_inputs; k++) {
                if (m->input_ids[k] == n->output_ids[0]) {
                    printf("    Found MyReLU -> MyReLU at nodes %d -> %d, folding...\n", i, j);
                    /* 将 m 的输入直接指向 n 的输入（跳过第二个 MyReLU）*/
                    m->input_ids[k] = n->input_ids[0];
                    folded = 1;
                }
            }
        }
    }

    if (folded) {
        printf("  [my_pass_fold_myrelu] Folded duplicate MyReLU, run DCE next.\n");
    }
    return LN_OK;
}

/* =========================================================
 * 3. 融合规则：Conv2D + MyReLU → ConvReLU（若硬件支持）
 * ========================================================= */

/** 融合执行函数：将 Conv2D + MyReLU 合并为一个 ConvReLU 节点 */
static ln_status_t fuse_conv_myrelu(LnIRGraph* g, int node_pre, int node_post,
                                     int* fused_node_id)
{
    printf("  [fusion] Fusing Conv2D (node %d) + MyReLU (node %d) -> ConvReLU\n",
           node_pre, node_post);

    /* 使用 Conv2D 的输入和 MyReLU 的输出创建融合节点 */
    int inputs[1] = { g->nodes[node_pre].input_ids[0] };
    int outputs[1] = { g->nodes[node_post].output_ids[0] };

    *fused_node_id = ln_graph_add_node(g, "ConvReLU",
        OP_CUSTOM, "ConvReLU",
        1, inputs,
        1, outputs,
        NULL, 0);

    return LN_OK;
}

/* =========================================================
 * 4. main()：完整流程演示
 * ========================================================= */

int main(void)
{
    printf("=== LightNet 自定义算子优化框架示例 ===\n\n");

    /* --- 步骤 1：初始化 Pass 框架 + 注册自定义 Pass --- */
    printf("[1] 初始化 Pass 框架 + 注册自定义 Pass...\n");
    ln_pass_init();

    ln_pass_register("fold_myrelu",
                     "Fold duplicate MyReLU nodes",
                     my_pass_fold_myrelu,
                     0,   /* not required */
                     1,   /* is_custom */
                     1);  /* is_implemented */

    printf("[2] 注册融合规则 Conv2D + MyReLU → ConvReLU\n");
    ln_fusion_rule_t rule = {
        .name = "fuse_conv_myrelu",
        .op_pre = OP_CONV2D,
        .custom_name = "",
        .op_post = OP_CUSTOM,
        .fused_custom_name = "ConvReLU",
        .fuse_func = fuse_conv_myrelu,
    };
    ln_register_fusion_rule(&rule);

    /* --- 步骤 2：构建计算图 --- */
    printf("[3] 构建计算图...\n");
    LnIRGraph* g = ln_graph_create(16, 16);
    if (!g) {
        fprintf(stderr, "Failed to create graph\n");
        return 1;
    }

    /* 定义张量形状 */
    int32_t shape_1x3x32x32[4]  = {1, 3, 32, 32};
    int32_t shape_1x16x32x32[4] = {1, 16, 32, 32};

    /* 添加张量：is_constant=0 表示运行时张量，=1 表示常量/权重 */
    int t_input = ln_graph_add_tensor(g, "input", LN_DTYPE_FLOAT32,
                                       shape_1x3x32x32, 4, 0);

    /* conv_weight 是常量（运行时从 const_blob 中读取）*/
    int t_weight = ln_graph_add_tensor(g, "conv_weight", LN_DTYPE_FLOAT32,
                                        shape_1x16x32x32, 4, 1);
    /* 添加占位常量数据（实际应为真实权重）*/
    {
        float dummy_weight[16 * 16 * 32 * 32];
        memset(dummy_weight, 0, sizeof(dummy_weight));
        int off = ln_graph_add_const(g, dummy_weight, sizeof(dummy_weight));
        g->tensors[t_weight].const_offset = (uint32_t)off;
        g->tensors[t_weight].const_size = (uint32_t)sizeof(dummy_weight);
    }

    /* 添加节点：Conv2D（输出由框架自动创建，传 -1）*/
    ln_conv2d_params_t conv_params = {3, 3, 1, 1, 1, 1, 1, 16};
    int conv_in[1] = { t_weight };
    int conv_out[1] = { -1 };  /* auto-create output tensor */
    int conv_node = ln_graph_add_node(g, "conv1", OP_CONV2D, NULL,
        1, conv_in,
        1, conv_out,
        &conv_params, sizeof(conv_params));

    /* 添加节点：MyReLU（自定义算子）*/
    MyReLUParams myrelu_params = { .negative_slope = 0.0f };
    int myrelu_in[1] = { g->nodes[conv_node].output_ids[0] };
    int myrelu_out[1] = { -1 };
    int myrelu_node = ln_graph_add_node(g, "myrelu1", OP_CUSTOM, "MyReLU",
        1, myrelu_in,
        1, myrelu_out,
        &myrelu_params, sizeof(myrelu_params));

    /* 标记图级 I/O */
    ln_graph_set_input(g, t_input);
    ln_graph_set_output(g, g->nodes[myrelu_node].output_ids[0]);

    printf("    图构建完成：输入=%d, 输出=%d, 节点数=%d, 张量数=%d\n\n",
           g->num_graph_inputs, g->num_graph_outputs,
           g->num_nodes, g->num_tensors);

    /* --- 步骤 3：拓扑排序 + 形状推断 --- */
    printf("[4] 拓扑排序 + 形状推断...\n");
    ln_status_t st = ln_graph_topo_sort(g);
    if (st != LN_OK) { fprintf(stderr, "拓扑排序失败\n"); return 1; }
    st = ln_graph_shape_infer(g);
    if (st != LN_OK) { fprintf(stderr, "形状推断失败\n"); return 1; }
    printf("    形状推断完成，输出形状已验证\n\n");

    /* --- 步骤 4：运行 Pass 调度表 --- */
    printf("[5] 运行 Pass 调度表...\n");
    ln_pass_schedule_t sched;
    ln_pass_schedule_default(&sched);
    /* 追加自定义 Pass */
    ln_pass_schedule_append(&sched, "fold_myrelu");
    st = ln_run_passes(g, &sched);
    if (st != LN_OK) { fprintf(stderr, "Pass 执行失败\n"); return 1; }
    printf("    Pass 执行完成\n\n");

    /* --- 步骤 5：生成 .ln 文件 --- */
    printf("[6] 生成 .ln 文件...\n");
    ln_codegen_result_t* result = ln_codegen_compile(g);
    if (result) {
        st = ln_codegen_write_file(result, "model_with_custom_op.ln");
        if (st != LN_OK) {
            fprintf(stderr, "写入 .ln 文件失败\n");
        } else {
            printf("    .ln 文件已生成：model_with_custom_op.ln (大小=%u 字节)\n\n", result->size);
        }
        ln_codegen_result_free(result);
    } else {
        fprintf(stderr, "codegen 失败\n");
    }

    /* --- 清理 --- */
    ln_graph_free(g);
    ln_pass_cleanup();

    printf("=== 示例完成 ===\n");
    return 0;
}
