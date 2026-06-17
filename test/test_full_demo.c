// test_full_demo.c - LightNet full-stack demo
//
// Full pipeline:
//   1. DTS device tree -> dts_parser.py -> ln_dts_gen.h (generated, then #include)
//   2. Build graph -> Custom fusion Pass -> DTS-driven device assign -> Codegen -> .ln
//
// Scenario: dual NPU heterogeneous SoC
//   NPUv1 (256KB, align=64)  Conv2D, Pool2D
//   NPUv2 (512KB, align=128) Conv2D, MatMul, Pool2D, ConvPReLU (custom fusion)
//   CPU   (128KB, align=4)   activation/reshape/softmax/memcopy
//
// Build:
//   python kernel/pc/tools/dts_parser.py kernel/pc/tools/boards/my_board.dts -o include/ln_dts_gen.h
//   gcc -std=c99 -Wall -Werror -Wno-unused-parameter -Wno-type-limits -Iinclude -Ikernel/pc/include test/test_full_demo.c kernel/pc/src/*.c -o build/test_full_demo.exe -lm

#include "ln_graph_ir.h"
#include "ln_pass.h"
#include "ln_codegen.h"
#include "ln_op_params.h"
#include "ln_types.h"
#include "ln_dts_gen.h"
#include <stdio.h>
#include <string.h>

/* =========================================================
 * 自定义算子参数
 * ========================================================= */
typedef struct {
    float alpha;
} my_prelu_params_t;

/* =========================================================
 * 自定义 Pass：Conv2D + PReLU → ConvPReLU
 *
 * 对应 DTS 声明：
 *   op_caps {
 *       conv2d  = <&npu_v1 &npu_v2>;   ← NPUv1 优先
 *       matmul  = <&npu_v2 &npu_v1>;   ← NPUv2 优先
 *   }
 *
 * ConvPReLU 是 NPUv2 的原生融合算子（不在 DTS op_caps 中，
 * 因为它是自定义 OP_CUSTOM，由厂家驱动提供）。
 * ========================================================= */
static ln_status_t pass_fuse_conv_prelu(LnIRGraph* g, void* opts)
{
    (void)opts;
    for (int i = 0; i < g->num_nodes - 1; i++) {
        LnIRNode* n = &g->nodes[i];
        if (n->op != OP_CONV2D) continue;

        for (int o = 0; o < n->num_outputs; o++) {
            int out_tid = n->output_ids[o];
            if (out_tid < 0) continue;

            for (int j = i + 1; j < g->num_nodes; j++) {
                LnIRNode* consumer = &g->nodes[j];
                if (consumer->op != OP_CUSTOM ||
                    strcmp(consumer->custom_name, "PReLU") != 0)
                    continue;

                int match = 0;
                for (int in = 0; in < consumer->num_inputs; in++)
                    if (consumer->input_ids[in] == out_tid)
                        { match = 1; break; }
                if (!match) continue;

                (void)consumer->params;
                strcpy(n->name, "ConvPReLU_fused");
                n->op = OP_CUSTOM;
                strcpy(n->custom_name, "ConvPReLU");
                n->output_ids[o] = consumer->output_ids[0];
                consumer->op = OP_NOP;
                return LN_OK;  /* 融合一次就够了 */
            }
        }
    }
    return LN_OK;
}

/* =========================================================
 * 构建测试图
 * ========================================================= */
static LnIRGraph* build_demo_graph(void)
{
    LnIRGraph* g = ln_graph_create(32, 64);
    int32_t ishape[] = {1, 3, 16, 16};

    int t_in = ln_graph_add_tensor(g, "input",    LN_DTYPE_FLOAT32, ishape, 4, 0);
    ln_graph_set_input(g, t_in);
    int t_w  = ln_graph_add_tensor(g, "conv_w",   LN_DTYPE_FLOAT32, NULL, 0, 1);
    int t_b  = ln_graph_add_tensor(g, "conv_b",   LN_DTYPE_FLOAT32, NULL, 0, 1);

    /* 各算子的输出张量显式创建 */
    int t_co = ln_graph_add_tensor(g, "conv_out",  LN_DTYPE_FLOAT32, NULL, 0, 0);
    int t_po = ln_graph_add_tensor(g, "prelu_out", LN_DTYPE_FLOAT32, NULL, 0, 0);
    int t_pl = ln_graph_add_tensor(g, "pool_out",  LN_DTYPE_FLOAT32, NULL, 0, 0);
    int t_sm = ln_graph_add_tensor(g, "sm_out",    LN_DTYPE_FLOAT32, NULL, 0, 0);

    ln_graph_set_output(g, t_sm);

    /* Conv2D */
    ln_conv2d_params_t cp = {3, 3, 1, 1, 1, 1, 1, 8};
    int ci[] = {t_in, t_w, t_b}, co[] = {t_co};
    ln_graph_add_node(g, "Conv_0", OP_CONV2D, NULL, 3, ci, 1, co, &cp, sizeof(cp));

    /* PReLU (自定义) */
    my_prelu_params_t pp = {0.25f};
    int pi[] = {t_co}, po[] = {t_po};
    ln_graph_add_node(g, "PReLU_0", OP_CUSTOM, "PReLU", 1, pi, 1, po, &pp, sizeof(pp));

    /* Pool2D */
    ln_pool2d_params_t pool = {2, 2, 2, 2, 0, 0};
    int pli[] = {t_po}, plo[] = {t_pl};
    ln_graph_add_node(g, "Pool_0", OP_POOL2D, NULL, 1, pli, 1, plo, &pool, sizeof(pool));

    /* Softmax */
    int si[] = {t_pl}, so[] = {t_sm};
    ln_graph_add_node(g, "Softmax_0", OP_SOFTMAX, NULL, 1, si, 1, so, NULL, 0);

    return g;
}

/* =========================================================
 * 打印 DTS 信息
 * ========================================================= */
static void print_dts_info(void)
{
    printf("======== DTS Device Tree (from my_board.dts) ========\n");
    printf("  Devices: %d\n", LN_DTS_NUM_DEVICES);
    printf("  CPU:     base=0x%08X  size=%u  align=%d\n",
           LN_DTS_CPU_BASE, LN_DTS_CPU_SIZE, LN_DTS_CPU_ALIGN);
    printf("  NPUv1:   base=0x%08X  size=%u  align=%d  dma=%d\n",
           LN_DTS_NPU_V1_BASE, LN_DTS_NPU_V1_SIZE,
           LN_DTS_NPU_V1_ALIGN, LN_DTS_NPU_V1_DMA_CHANNEL);
    printf("  NPUv2:   base=0x%08X  size=%u  align=%d  dma=%d\n",
           LN_DTS_NPU_V2_BASE, LN_DTS_NPU_V2_SIZE,
           LN_DTS_NPU_V2_ALIGN, LN_DTS_NPU_V2_DMA_CHANNEL);
    printf("  DDR:     base=0x%08X  size=%u  align=%d\n",
           LN_DTS_DDR_BASE, LN_DTS_DDR_SIZE, LN_DTS_DDR_ALIGN);

    /* 打印 DTS 生成的能力表 */
    printf("\n  Operator→Device capability (from DTS op_caps node):\n");
    ln_dts_cap_entry_t cap_table[] = LN_DTS_CAP_TABLE;
    for (int i = 0; i < LN_DTS_CAPS_COUNT; i++) {
        printf("    op=%3d: candidates=[", cap_table[i].opcode);
        for (int d = 0; d < cap_table[i].count; d++) {
            const char* name = (cap_table[i].devs[d] == 0) ? "CPU" :
                               (cap_table[i].devs[d] == 1) ? "NPUv1" : "NPUv2";
            printf("%s%s", name, d + 1 < cap_table[i].count ? "," : "");
        }
        printf("]\n");
    }
    printf("========================================\n\n");
}

/* =========================================================
 * 主流程
 * ========================================================= */
int main(void)
{
    /* ----- 0. DTS 信息 ----- */
    print_dts_info();

    /* ----- 1. 构建图 ----- */
    LnIRGraph* g = build_demo_graph();
    ln_graph_topo_sort(g);
    ln_graph_shape_infer(g);

    printf("--- Original graph (%d nodes) ---\n", g->num_nodes);
    for (int i = 0; i < g->num_nodes; i++) {
        LnIRNode* n = &g->nodes[i];
        printf("  [%d] %-16s op=%-3d in=[%d,%d,%d] out=[%d]\n",
               i, n->name, n->op,
               n->input_ids[0], n->input_ids[1], n->input_ids[2],
               n->output_ids[0]);
    }

    /* ----- 2. 自定义 Pass ----- */
    printf("\n--- Custom Pass: fuse_conv_prelu ---\n");
    ln_pass_init();
    ln_pass_register("fuse_conv_prelu",
                     "Fuse Conv2D+PReLU → native ConvPReLU (NPUv2)",
                     pass_fuse_conv_prelu, 0, 1, 1);
    pass_fuse_conv_prelu(g, NULL);

    /* ----- 3. DTS 驱动设备分配 ----- */
    printf("\n--- DTS-driven Device Assign ---\n");
    printf("  (using LN_DTS_CAP_TABLE from generated ln_dts_gen.h)\n");
    ln_pass_assign_devices(g, NULL);

    /* ----- 4. DCE ----- */
    ln_pass_eliminate_dead_code(g, NULL);
    printf("  After DCE: %d nodes\n", g->num_nodes);

    /* ----- 5. 内存复用 ----- */
    ln_pass_memory_reuse(g, NULL);

    /* ----- 6. 优化后图 ----- */
    printf("\n--- Optimized graph ---\n");
    for (int i = 0; i < g->num_nodes; i++) {
        LnIRNode* n = &g->nodes[i];
        const char* dev = (n->target_device == 1) ? "NPUv1" :
                          (n->target_device == 2) ? "NPUv2" : "CPU";
        printf("  [%d] %-20s op=%-3d dev=%-5s in=[%d,%d,%d] out=[%d]\n",
               i, n->name, n->op, dev,
               n->input_ids[0], n->input_ids[1], n->input_ids[2],
               n->output_ids[0]);
    }

    /* ----- 7. 张量布局 ----- */
    printf("\n--- Tensor Memory Layout ---\n");
    printf("  %-4s %-14s %8s %6s %-6s %s\n",
           "TID", "Name", "Size", "Device", "Const", "Compile-time Hint");
    for (int i = 0; i < g->num_tensors; i++) {
        LnIRTensor* t = &g->tensors[i];
        const char* dev = (t->mem_space == MEM_NPU_RAM) ? "NPU" : "CPU";
        printf("  %-4d %-14s %8u %6s %-6s ",
               i, t->name, t->required_bytes, dev,
               t->is_constant ? "YES" : "no");
        if (t->is_constant)
            printf("Flash+%u\n", t->const_offset);
        else
            printf("→ arena[%d]: base+offset (runtime alloc)\n",
                   t->mem_space == MEM_NPU_RAM ? 1 : 0);
    }

    /* ----- 8. Codegen ----- */
    ln_codegen_result_t* r = ln_codegen_compile(g);
    printf("\n--- Codegen: %u bytes ---\n", r ? r->size : 0);
    if (r) {
        ln_codegen_write_file(r, "build/demo.ln");
        const ln_model_header_t* hdr = (const ln_model_header_t*)r->data;
        printf("  model v%d, %d steps, %d tensors\n",
               hdr->version, hdr->num_steps, hdr->num_tensors);
        printf("  devices in model: %d\n", hdr->num_devices);
        printf("  plan_offset: %u (%s)\n", hdr->plan_offset,
               hdr->plan_offset ? "pre-computed reuse" : "sequential");
        if (hdr->num_devices > 0) {
            const ln_device_info_t* devs =
                (const ln_device_info_t*)(r->data + hdr->devices_offset);
            for (int d = 0; d < hdr->num_devices; d++) {
                printf("    device[%d]: id=%d mem=%d base=0x%X size=%u align=%d\n",
                       d, devs[d].device_id, devs[d].mem_space,
                       devs[d].mem_base, devs[d].mem_size, devs[d].alignment);
            }
        }
        ln_codegen_result_free(r);
    }

    /* ----- 9. Summary ----- */
    printf("\n========================================\n");
    printf(" APIs demonstrated:\n");
    printf("   1. DTS → parser → ln_dts_gen.h → #include\n");
    printf("   2. Custom op: OP_CUSTOM + custom_name='ConvPReLU'\n");
    printf("   3. Custom pass: ln_pass_register + pass callback\n");
    printf("   4. DTS-driven device assign: LN_DTS_CAP_TABLE lookup\n");
    printf("   5. Memory reuse: ln_pass_memory_reuse\n");
    printf("   6. Codegen: ln_codegen_compile → .ln\n");
    printf("========================================\n");

    ln_graph_free(g);
    return 0;
}
