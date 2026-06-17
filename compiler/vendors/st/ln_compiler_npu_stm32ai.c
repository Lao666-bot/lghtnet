/**
 * ln_compiler_npu_stm32ai.c — STM32CubeAI NPU 编译器（stub）
 *
 * 完整实现需要：
 *   1. 将 LnIRGraph 子图序列化为 STM32CubeAI 接受的格式
 *   2. 调用 stm32ai 命令行工具
 *   3. 解析输出得到编译后的 blob（stai 格式）
 *
 * 当前为 stub：生成带元数据标记的占位 blob。
 *
 * 兼容：st,stm32ai
 */

#include "ln_compiler_npu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================
 * STM32CubeAI 编译器上下文
 * ========================================================= */

typedef struct {
    const char* stm32ai_path;  /* 外部工具路径，如 "stm32ai" */
    const char* target_mcu;    /* 目标 MCU，如 "STM32N6" */
} stm32ai_ctx_t;

static stm32ai_ctx_t s_stm32ai_ctx = {
    .stm32ai_path = "stm32ai",
    .target_mcu   = "STM32N6",
};

/* =========================================================
 * compile 回调（stub 实现）
 * ========================================================= */

static ln_status_t stm32ai_compile(
    void*                 ctx,
    const LnIRGraph*      graph,
    const int*            node_ids,
    int                   num_nodes,
    const ln_dts_node_t*  dts_node,
    uint8_t**             out_blob,
    size_t*               out_size)
{
    stm32ai_ctx_t* c = (stm32ai_ctx_t*)ctx;
    (void)graph;

    if (!out_blob || !out_size) return LN_ERR_NULL_PTR;
    if (num_nodes <= 0) return LN_ERR_RANGE;

    /*
     * STM32CubeAI 编译器从 DTS 节点提取所需参数：
     *   - dts_node->compatible  → 确认是 st,stm32ai
     *   - dts_node->mem_size    → 目标 SRAM 大小
     *   - dts_node->alignment   → 权重对齐要求
     *   - dts_node->clock_id    → 决定 NPU 时钟配置
     *
     * 这些是 STM32AI 特有的参数 —— Ethos-U 编译器用的是不同的字段组合。
     * 这就是为什么直接传 DTS 节点：每个编译器各取所需。
     */
    printf("[stm32ai] DTS: compatible=%s, mem=%uKB, align=%uB, clk=%u\n",
           dts_node->compatible,
           dts_node->mem_size / 1024,
           dts_node->alignment,
           dts_node->clock_id);

    printf("[stm32ai] compiling %d NPU nodes (target=%s)...\n",
           num_nodes, c ? c->target_mcu : "unknown");

    /* 打印节点概览 */
    for (int i = 0; i < num_nodes && i < 8; i++) {
        LnIRNode* node = &graph->nodes[node_ids[i]];
        printf("  [%d] %s (op=%d)\n", i, node->name, (int)node->op);
    }

    /*
     * TODO: 完整实现
     *
     * 步骤：
     *   1. 导出子图为 ONNX 或 TFLite
     *   2. 调用 stm32ai 工具：
     *      system("stm32ai generate -m subgraph.onnx --target STM32N6")
     *   3. 解析输出文件（.c/.h 中的 blob 数组）
     *   4. 返回 blob 数据
     */

    /* Stub: 生成占位 blob */
    size_t blob_size = 64 + num_nodes * 4;  /* header + per-node opcode */
    uint8_t* blob = (uint8_t*)malloc(blob_size);
    if (!blob) return LN_ERR_OOM;
    memset(blob, 0, blob_size);

    /* 写入标记 */
    const char marker[] = "STAI_BLOB_V1";
    memcpy(blob, marker, sizeof(marker));

    /* 写入目标 MCU */
    if (c && c->target_mcu) {
        memcpy(blob + 16, c->target_mcu, strlen(c->target_mcu));
    }

    /* 写入节点数 */
    blob[32] = (uint8_t)(num_nodes & 0xFF);

    /* 写入每个节点的 opcode */
    for (int i = 0; i < num_nodes; i++) {
        blob[64 + i * 4] = (uint8_t)graph->nodes[node_ids[i]].op;
    }

    *out_blob = blob;
    *out_size = blob_size;

    printf("[stm32ai] stub blob generated: %zu bytes\n", blob_size);
    return LN_OK;
}

/* =========================================================
 * 编译器实例（注册到框架）
 * ========================================================= */

ln_npu_compiler_t ln_compiler_stm32ai = {
    .name       = "STM32CubeAI Compiler",
    .compatible = "st,stm32ai",
    .compile    = stm32ai_compile,
    .ctx        = &s_stm32ai_ctx,
    .initialized = 0,
};
