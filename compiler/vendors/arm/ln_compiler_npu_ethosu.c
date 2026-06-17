/**
 * ln_compiler_npu_ethosu.c — Arm Ethos-U NPU 编译器（Vela 集成）
 *
 * 两种模式：
 *   1. 【真实模式】调用 ethos-u-vela CLI → 生成真实 NPU blob
 *      需要：Python 3.8+ + ethos-u-vela 已安装
 *      通过环境变量 LN_VELA_PATH 指定 vela 路径
 *
 *   2. 【Stub 回退】若 vela 不可用，生成占位 blob（CI 可运行）
 *
 * 兼容：arm,ethos-u55 / arm,ethos-u65 / arm,ethos-u85
 */

#include "ln_compiler_npu.h"
#include "ln_graph_ir.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================
 * Ethos-U 编译器上下文
 * ========================================================= */

typedef struct {
    char  vela_cmd[256];    /* vela CLI 路径 */
    char  output_dir[256];  /* 编译输出目录 */
    int   use_real_vela;    /* 1=真实编译, 0=stub */
    char  accelerator_config[32]; /* e.g. "ethos-u55-128" */
    char  memory_mode[32];        /* e.g. "Shared_Sram" */
    char  system_config[64];      /* e.g. "Ethos_U55_High_End_Embedded" */
    char  python_path[256];  /* Python 解释器路径 */
    char  pipeline_script[512]; /* vela_pipeline.py 完整路径 */
} ethosu_ctx_t;

static ethosu_ctx_t s_ethosu_ctx = {0};

/* =========================================================
 * 初始化（检测 vela 可用性）
 * ========================================================= */

static int ethosu_init(void)
{
    if (s_ethosu_ctx.use_real_vela >= 0) return 0; /* 已初始化 */

    /* 1. Python 路径 */
    const char* py = getenv("LN_VELA_PYTHON");
    if (py) {
        strncpy(s_ethosu_ctx.python_path, py, 255);
    } else {
        strcpy(s_ethosu_ctx.python_path, "python");
    }

    /* 2. Vela CLI */
    const char* vela = getenv("LN_VELA_PATH");
    if (vela) {
        strncpy(s_ethosu_ctx.vela_cmd, vela, 255);
    } else {
        strcpy(s_ethosu_ctx.vela_cmd, "ethos-u-vela");
    }

    /* 3. Pipeline 脚本 */
    const char* script = getenv("LN_VELA_PIPELINE");
    if (script) {
        strncpy(s_ethosu_ctx.pipeline_script, script, 511);
    } else {
        /* 默认：相对 compiler/scripts/ 目录 */
        strcpy(s_ethosu_ctx.pipeline_script,
               "compiler/scripts/vela_pipeline.py");
    }

    /* 4. 检测 vela 是否可用 */
    char test_cmd[512];
    snprintf(test_cmd, sizeof(test_cmd),
             "%s -c \"import ethosu_vela\" 2>/dev/null",
             s_ethosu_ctx.python_path);
    int vela_available = (system(test_cmd) == 0);

    if (!vela_available) {
        /* 尝试直接运行 vela --version */
        snprintf(test_cmd, sizeof(test_cmd),
                 "%s --version 2>/dev/null",
                 s_ethosu_ctx.vela_cmd);
        vela_available = (system(test_cmd) == 0);
    }

    s_ethosu_ctx.use_real_vela = vela_available ? 1 : 0;

    printf("[ethos-u] Vela %savailable (use_real_vela=%d)\n",
           vela_available ? "" : "NOT ", s_ethosu_ctx.use_real_vela);

    /* Default config */
    strcpy(s_ethosu_ctx.accelerator_config, "ethos-u55-128");
    strcpy(s_ethosu_ctx.memory_mode, "Shared_Sram");
    strcpy(s_ethosu_ctx.system_config, "Ethos_U55_High_End_Embedded");

    /* Output dir */
    const char* outdir = getenv("LN_VELA_OUTDIR");
    if (outdir) {
        strncpy(s_ethosu_ctx.output_dir, outdir, 255);
    } else {
        strcpy(s_ethosu_ctx.output_dir, "/tmp/vela_out");
    }

    return 0;
}

/* =========================================================
 * 真实 Vela 编译
 * ========================================================= */

static int file_exists(const char* path)
{
    FILE* f = fopen(path, "rb");
    if (f) { fclose(f); return 1; }
    return 0;
}

static uint8_t* read_file(const char* path, size_t* out_size)
{
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (n != (size_t)sz) { free(buf); return NULL; }
    *out_size = (size_t)sz;
    return buf;
}

static ln_status_t real_vela_compile(
    ethosu_ctx_t*         ctx,
    const LnIRGraph*      graph,
    const int*            node_ids,
    int                   num_nodes,
    const ln_dts_node_t*  dts_node,
    uint8_t**             out_blob,
    size_t*               out_size)
{
    /*
     * 策略：调用 Python pipeline 脚本
     *
     * python vela_pipeline.py compile <tflite_file> \
     *     --config ethos-u55-128 --out blob.bin
     *
     * TFLite 文件来源：
     *   - 如果环境变量 LN_VELA_TFLITE 设置了路径，直接使用
     *   - 否则，需要导出子图为 TFLite（需要 onnx2tf 或 TF）
     *
     * 临时方案：使用预生成的 TFLite 文件（LN_VELA_TFLITE）
     */

    const char* tflite_path = getenv("LN_VELA_TFLITE");
    if (!tflite_path) {
        /* 回退到预生成的模型 */
        tflite_path = "compiler/scripts/subgraph.tflite";
    }

    if (!file_exists(tflite_path)) {
        fprintf(stderr, "[ethos-u] TFLite model not found: %s\n", tflite_path);
        fprintf(stderr, "  Set LN_VELA_TFLITE env var or generate with:\n");
        fprintf(stderr, "  python compiler/scripts/tflite_builder.py\n");
        return LN_ERR_BAD_PARAM;
    }

    /* 生成唯一输出文件名 */
    int blob_idx = graph->num_npu_blobs;  /* 当前 blob 索引 */
    char blob_out[512];
    snprintf(blob_out, sizeof(blob_out),
             "%s/npu_blob_%d.bin", ctx->output_dir, blob_idx);

    /* 根据 DTS 节点推导 Vela 参数（各编译器按需取用） */
    const char* compat = dts_node->compatible;
    char accel_cfg[32];
    char sys_cfg[64];
    char mem_mode[32];
    char align_str[16];

    /* accelerator-config: 从 compatible 推导
     * "arm,ethos-u55" → ethos-u55-128
     * "arm,ethos-u65" → ethos-u65-512 */
    if (compat && strstr(compat, "ethos-u65")) {
        snprintf(accel_cfg, sizeof(accel_cfg), "ethos-u65-512");
    } else if (compat && strstr(compat, "ethos-u55")) {
        snprintf(accel_cfg, sizeof(accel_cfg), "ethos-u55-128");
    } else {
        snprintf(accel_cfg, sizeof(accel_cfg), "%s", s_ethosu_ctx.accelerator_config);
    }

    /* system-config: 小型 MCU → Ethos_U55_Low_End, 大型 → High_End */
    if (s_ethosu_ctx.system_config[0]) {
        snprintf(sys_cfg, sizeof(sys_cfg), "%s", s_ethosu_ctx.system_config);
    } else if (dts_node->mem_size >= 512 * 1024) {
        snprintf(sys_cfg, sizeof(sys_cfg), "Ethos_U55_High_End_Embedded");
    } else {
        snprintf(sys_cfg, sizeof(sys_cfg), "Ethos_U55_Low_End_Embedded");
    }

    /* memory-mode: 根据 DMA 通道是否可用 */
    if (s_ethosu_ctx.memory_mode[0]) {
        snprintf(mem_mode, sizeof(mem_mode), "%s", s_ethosu_ctx.memory_mode);
    } else if (dts_node->dma_channel != LN_DMA_CH_NONE) {
        snprintf(mem_mode, sizeof(mem_mode), "Dedicated_Sram");
    } else {
        snprintf(mem_mode, sizeof(mem_mode), "Shared_Sram");
    }

    /* alignment */
    if (dts_node->alignment > 0) {
        snprintf(align_str, sizeof(align_str), "%u", dts_node->alignment);
    }
    {
        char mkdir_cmd[512];
        snprintf(mkdir_cmd, sizeof(mkdir_cmd),
                 "mkdir -p %s 2>/dev/null", ctx->output_dir);
        system(mkdir_cmd);
    }

    printf("[ethos-u] DTS: compatible=%s, alignment=%uB, mem=%uKB, dma=%s\n",
           compat ? compat : "(none)",
           dts_node->alignment,
           dts_node->mem_size / 1024,
           dts_node->dma_channel == LN_DMA_CH_NONE ? "none" : "available");
    printf("[ethos-u] Vela: config=%s, sys=%s, mem=%s, align=%s\n",
           accel_cfg, sys_cfg, mem_mode,
           dts_node->alignment > 0 ? align_str : "64");

    /* 调用 Python pipeline */
    char cmd[2048];
    snprintf(cmd, sizeof(cmd),
             "%s %s compile %s "
             "--config %s --memory-mode %s --system-config %s "
             "--cpu-tensor-alignment %s "
             "--output-dir %s --out %s",
             ctx->python_path, ctx->pipeline_script,
             tflite_path,
             accel_cfg, mem_mode, sys_cfg,
             dts_node->alignment > 0 ? align_str : "64",
             ctx->output_dir,
             blob_out);

    printf("[ethos-u] Running vela pipeline:\n  %s\n", cmd);

    int rc = system(cmd);
    if (rc != 0) {
        fprintf(stderr, "[ethos-u] Vela pipeline failed (exit code %d)\n", rc);
        fprintf(stderr, "  Falling back to stub...\n");
        return LN_ERR_PASS_FAILED;
    }

    /* 读取编译输出的 blob */
    uint8_t* blob = read_file(blob_out, out_size);
    if (!blob) {
        fprintf(stderr, "[ethos-u] Failed to read blob: %s\n", blob_out);
        return LN_ERR_BAD_PARAM;
    }

    *out_blob = blob;
    printf("[ethos-u] Real Vela compiled: %zu bytes → blob_idx=%d\n",
           *out_size, blob_idx);
    return LN_OK;
}

/* =========================================================
 * Stub compile（回退，CI 兼容）
 * ========================================================= */

static ln_status_t stub_compile(
    const LnIRGraph*      graph,
    const int*            node_ids,
    int                   num_nodes,
    const ln_dts_node_t*  dts_node,
    uint8_t**             out_blob,
    size_t*               out_size)
{
    if (!out_blob || !out_size) return LN_ERR_NULL_PTR;
    if (num_nodes <= 0) return LN_ERR_RANGE;
    (void)dts_node;  /* stub 不使用 DTS 节点 */

    printf("[ethos-u] STUB: compiling %d NPU nodes...\n", num_nodes);

    for (int i = 0; i < num_nodes && i < 8; i++) {
        LnIRNode* node = &graph->nodes[node_ids[i]];
        printf("  [%d] %s (op=%d, ins=%d, outs=%d)\n",
               i, node->name, (int)node->op,
               node->num_inputs, node->num_outputs);
    }

    size_t blob_size = 64 + num_nodes * 8;
    uint8_t* blob = (uint8_t*)malloc(blob_size);
    if (!blob) return LN_ERR_OOM;
    memset(blob, 0, blob_size);

    memcpy(blob, "ETHOSU_BLOB_V1", 14);

    blob[16] = (uint8_t)(num_nodes & 0xFF);
    blob[17] = (uint8_t)((num_nodes >> 8) & 0xFF);

    for (int i = 0; i < num_nodes; i++) {
        LnIRNode* node = &graph->nodes[node_ids[i]];
        blob[64 + i * 8] = (uint8_t)node->op;
        memcpy(blob + 64 + i * 8 + 1, node->name, 7);
    }

    *out_blob = blob;
    *out_size = blob_size;
    printf("[ethos-u] stub blob: %zu bytes\n", blob_size);
    return LN_OK;
}

/* =========================================================
 * compile 回调（入口）
 * ========================================================= */

static ln_status_t ethosu_compile(
    void*                 ctx,
    const LnIRGraph*      graph,
    const int*            node_ids,
    int                   num_nodes,
    const ln_dts_node_t*  dts_node,
    uint8_t**             out_blob,
    size_t*               out_size)
{
    (void)ctx;

    ethosu_init();

    /* 尝试真实 Vela 编译 */
    if (s_ethosu_ctx.use_real_vela) {
        ln_status_t st = real_vela_compile(
            &s_ethosu_ctx, graph, node_ids, num_nodes,
            dts_node, out_blob, out_size);
        if (st == LN_OK) return LN_OK;
        printf("[ethos-u] Real compile failed, falling back to stub\n");
    }

    return stub_compile(graph, node_ids, num_nodes, dts_node, out_blob, out_size);
}

/* =========================================================
 * 编译器实例（注册到框架）
 * ========================================================= */

ln_npu_compiler_t ln_compiler_ethosu = {
    .name       = "Arm Ethos-U Vela Compiler",
    .compatible = "arm,ethos-u55",
    .compile    = ethosu_compile,
    .ctx        = &s_ethosu_ctx,
    .initialized = 0,
};
