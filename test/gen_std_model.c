/**
 * gen_std_model.c — 生成标准 .ln 模型（无 OP_CUSTOM，用于 test_e2e）
 *
 * 模型: Conv2D(3→8, 3x3) → ReLU → Softmax
 * 输入: [1,3,8,8]
 * 输出: [1,8]
 *
 * 编译:
 *   gcc -std=c99 -Wall -Iinclude -Ikernel/pc/include -Icompiler/include -Ihal/include
 *       test/gen_std_model.c kernel/pc/src/*.c compiler/src/ln_compiler_npu_framework.c
 *       compiler/vendors/arm/ln_compiler_npu_ethosu.c
 *       -o build/gen_std_model.exe -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ln_graph_ir.h"
#include "ln_codegen.h"
#include "ln_pass.h"
#include "ln_op_params.h"

int main(void)
{
    printf("=== Generating standard test model ===\n");

    /* 1. 创建图 */
    LnIRGraph* g = ln_graph_create(16, 32);
    if (!g) { fprintf(stderr, "graph_create failed\n"); return 1; }
    printf("[1] Graph created (max 16 nodes, 32 tensors)\n");

    /* 2. 添加张量: input [1,3,8,8] */
    int tid_in = ln_graph_add_tensor(g, "input", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1,3,8,8}, 4, 0);
    ln_graph_set_input(g, tid_in);

    /* 权重: 8*3*3*3 = 216 floats */
    int nw = 8 * 3 * 3 * 3;
    float* w = (float*)calloc((size_t)nw, sizeof(float));
    for (int i = 0; i < nw; i++) w[i] = 0.01f * (float)(i % 100);
    int tid_w = ln_graph_add_tensor(g, "weight", LN_DTYPE_FLOAT32,
                                     (int32_t[]){8,3,3,3}, 4, 1);
    g->tensors[tid_w].const_offset = (uint32_t)ln_graph_add_const(g, w, (size_t)nw * sizeof(float));
    g->tensors[tid_w].const_size   = (uint32_t)(nw * sizeof(float));

    /* 偏置: 8 floats */
    float* b = (float*)calloc(8, sizeof(float));
    for (int i = 0; i < 8; i++) b[i] = 0.1f;
    int tid_b = ln_graph_add_tensor(g, "bias", LN_DTYPE_FLOAT32,
                                     (int32_t[]){8}, 1, 1);
    g->tensors[tid_b].const_offset = (uint32_t)ln_graph_add_const(g, b, 8 * sizeof(float));
    g->tensors[tid_b].const_size   = 32;
    free(w); free(b);

    /* Conv2D: 3x3 kernel, stride=1, pad=1, 8 output channels */
    ln_conv2d_params_t cp = {3,3, 1,1, 1,1, 1, 8};
    int conv_in[3]  = {tid_in, tid_w, tid_b};
    int conv_out[1] = {-1};
    int nid_conv = ln_graph_add_node(g, "Conv", OP_CONV2D, NULL,
                                      3, conv_in, 1, conv_out, &cp, sizeof(cp));
    printf("[2] Conv2D node added (id=%d)\n", nid_conv);

    /* ReLU */
    int relu_in[1]  = { g->nodes[nid_conv].output_ids[0] };
    int relu_out[1] = {-1};
    int nid_relu = ln_graph_add_node(g, "ReLU", OP_RELU, NULL,
                                      1, relu_in, 1, relu_out, NULL, 0);
    printf("[3] ReLU node added (id=%d)\n", nid_relu);

    /* Softmax */
    int softmax_in[1]  = { g->nodes[nid_relu].output_ids[0] };
    int softmax_out[1] = {-1};
    int nid_sm = ln_graph_add_node(g, "Softmax", OP_SOFTMAX, NULL,
                                    1, softmax_in, 1, softmax_out, NULL, 0);
    ln_graph_set_output(g, g->nodes[nid_sm].output_ids[0]);
    printf("[4] Softmax node added (id=%d)\n", nid_sm);

    /* 3. 拓扑排序 + 形状推断 */
    if (ln_graph_topo_sort(g) != LN_OK) {
        fprintf(stderr, "topo sort failed\n");
        return 1;
    }
    printf("[5] Topo sort OK\n");

    if (ln_graph_shape_infer(g) != LN_OK) {
        fprintf(stderr, "shape infer failed\n");
        return 1;
    }
    printf("[6] Shape infer OK\n");

    /* 4. 运行优化 pass（仅 CPU 相关，跳过 NPU 编译） */
    ln_pass_init();
    ln_run_pass(g, "fuse_conv_bn");
    ln_run_pass(g, "eliminate_dead_code");
    ln_run_pass(g, "reorder_nodes");
    ln_run_pass(g, "assign_devices");
    ln_run_pass(g, "memory_reuse");
    printf("[7] Passes run\n");

    /* 5. Codegen */
    ln_codegen_result_t* r = ln_codegen_compile(g);
    if (!r) {
        fprintf(stderr, "codegen failed\n");
        return 1;
    }
    printf("[9] Codegen: %u bytes\n", r->size);

    /* 7. 写入文件 */
    if (ln_codegen_write_file(r, "build/std_model.ln") != LN_OK) {
        fprintf(stderr, "write file failed\n");
        return 1;
    }
    printf("[8] Written to build/std_model.ln\n");

    /* 7. 验证 */
    const ln_model_header_t* hdr = (const ln_model_header_t*)r->data;
    printf("\n  model: %d steps, %d tensors, %d inputs, %d outputs\n",
           hdr->num_steps, hdr->num_tensors, hdr->num_inputs, hdr->num_outputs);
    printf("  params=%uB  consts=%uB  plan_off=%u  dev_off=%u\n",
           hdr->params_size, hdr->consts_size, hdr->plan_offset, hdr->devices_offset);

    ln_codegen_result_free(r);
    ln_graph_free(g);
    ln_pass_cleanup();

    printf("\n=== Standard model generated ===\n");
    return 0;
}
