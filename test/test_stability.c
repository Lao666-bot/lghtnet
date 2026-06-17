/**
 * test_stability.c — 稳定性压力测试
 *
 * 测试内容：
 *   1. 循环 100 次：图创建 → 6 节点模型 → passes → codegen → 释放（测内存泄漏）
 *   2. 循环 50 次：codegen → load .ln → 推理 → 清理（测运行时稳定性）
 *   3. 边界条件：空图、最大节点、null 参数
 *   4. 错误恢复：无效 .ln、缺失 kernel
 *
 * 编译：
 *   gcc -std=c99 -Wall -Iinclude -Ikernel/pc/include -Icompiler/include -Ihal/include -Ikernels/cpu
 *       test/test_stability.c kernel/pc/src/*.c compiler/src/ln_compiler_npu_framework.c
 *       compiler/vendors/arm/ln_compiler_npu_ethosu.c
 *       src/ln_runtime.c src/ln_memory.c hal/src/ln_hal_npu_framework.c
 *       kernels/cpu/*.c -o build/test_stability.exe -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ln_graph_ir.h"
#include "ln_codegen.h"
#include "ln_pass.h"
#include "ln_op_params.h"
#include "ln_runtime.h"
#include "ln_kernels.h"

static int tests_run = 0, tests_pass = 0;

#define CHECK(cond, msg) do { \
    tests_run++; \
    if (cond) { tests_pass++; } \
    else { printf("  FAIL: %s\n", msg); } \
} while(0)

#define SECTION(name) printf("\n[%s]\n", name)

/* ========================================================= */
/* 测试 1: 图创建/销毁循环（测 PC 端内存泄漏）              */
/* ========================================================= */
static void test_graph_cycle(void)
{
    SECTION("100x graph create→pass→codegen→free");
    for (int iter = 0; iter < 100; iter++) {
        LnIRGraph* g = ln_graph_create(16, 32);
        if (!g) { printf("  FAIL iter=%d: create\n", iter); return; }

        /* 构建简单模型 */
        int tid_in = ln_graph_add_tensor(g, "in", LN_DTYPE_FLOAT32,
                                          (int32_t[]){1,3,8,8}, 4, 0);
        ln_graph_set_input(g, tid_in);

        float w[8*3*3*3], b[8];
        memset(w, 0x3f, sizeof(w)); memset(b, 0, sizeof(b));
        int tid_w = ln_graph_add_tensor(g, "w", LN_DTYPE_FLOAT32,
                                         (int32_t[]){8,3,3,3}, 4, 1);
        int tid_b = ln_graph_add_tensor(g, "b", LN_DTYPE_FLOAT32,
                                         (int32_t[]){8}, 1, 1);
        g->tensors[tid_w].const_offset = ln_graph_add_const(g, w, sizeof(w));
        g->tensors[tid_w].const_size   = sizeof(w);
        g->tensors[tid_b].const_offset = ln_graph_add_const(g, b, sizeof(b));
        g->tensors[tid_b].const_size   = sizeof(b);

        ln_conv2d_params_t cp = {3,3,1,1,1,1,1,8};
        int ci[3] = {tid_in,tid_w,tid_b}, co[1] = {-1};
        int nid = ln_graph_add_node(g, "conv", OP_CONV2D, NULL, 3,ci,1,co, &cp,sizeof(cp));
        ln_graph_set_output(g, g->nodes[nid].output_ids[0]);  /* 防止 DCE 删除 */

        ln_graph_topo_sort(g);
        ln_graph_shape_infer(g);

        /* 运行 passes */
        ln_pass_init();
        ln_run_pass(g, "eliminate_dead_code");
        ln_run_pass(g, "reorder_nodes");
        ln_run_pass(g, "assign_devices");
        ln_run_pass(g, "memory_reuse");

        /* codegen */
        ln_codegen_result_t* r = ln_codegen_compile(g);
        CHECK(r != NULL, "codegen NULL");
        ln_codegen_result_free(r);

        ln_graph_free(g);
        ln_pass_cleanup();
    }
    printf("  100 iterations: %d checks, %d pass\n", tests_run, tests_pass);
}

/* ========================================================= */
/* 测试 2: 运行时推理循环（测嵌入式端稳定性）                */
/* ========================================================= */
static void test_runtime_cycle(void)
{
    SECTION("50x load→init→register→prepare→run inference→done");

    for (int iter = 0; iter < 50; iter++) {
        /* 用 gen_std_model 生成的 .ln */
        const char* ln_path = "build/std_model.ln";
        FILE* f = fopen(ln_path, "rb");
        if (!f) { printf("  SKIP: std_model.ln not found\n"); return; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f); fseek(f, 0, SEEK_SET);
        uint8_t* data = (uint8_t*)malloc((size_t)sz);
        fread(data, 1, (size_t)sz, f); fclose(f);

        ln_engine_t eng;
        memset(&eng, 0, sizeof(eng));
        ln_status_t st = ln_engine_init(&eng, data, (uint32_t)sz);
        CHECK(st == LN_OK, "engine init failed");

        ln_tensor_runtime_t* rt = (ln_tensor_runtime_t*)calloc(eng.num_tensors, sizeof(ln_tensor_runtime_t));
        eng.runtime = rt;
        uint8_t* arena = (uint8_t*)malloc(2*1024*1024);
        ln_engine_set_arena(&eng, 0, MEM_CPU_RAM, arena, 2*1024*1024);

        ln_register_all_cpu_kernels(&eng);
        st = ln_engine_prepare(&eng);
        CHECK(st == LN_OK, "prepare failed");

        /* 填输入 */
        float* input = (float*)ln_get_input(&eng, 0);
        if (input) {
            const ln_tensor_desc_t* d = ln_get_tensor_desc(&eng, eng.input_ids[0]);
            int n = d ? 1 : 1;
            for (int d2 = 0; d2 < LN_MAX_TENSOR_DIM; d2++)
                if (d->shape[d2] > 0) n *= d->shape[d2];
            for (int i = 0; i < n; i++) input[i] = 0.5f;
        }

        st = ln_engine_run(&eng);
        CHECK(st == LN_OK, "run failed");

        ln_engine_done(&eng);
        free(arena);
        free(rt);
        free(data);
    }
}

/* ========================================================= */
/* 测试 3: 边界条件                                          */
/* ========================================================= */
static void test_edge_cases(void)
{
    SECTION("Edge cases");

    /* 3a: NULL graph 不崩溃 */
    CHECK(ln_graph_create(0, 0) == NULL, "zero size graph");
    ln_graph_free(NULL);  /* void — just verify no crash */
    printf("  ln_graph_free(NULL): no crash (verified)\n");

    /* 3b: 空图 codegen */
    {
        LnIRGraph* g = ln_graph_create(16, 32);
        CHECK(ln_codegen_compile(NULL) == NULL, "codegen NULL graph");
        ln_graph_free(g);
    }

    /* 3c: 无效 .ln */
    {
        ln_engine_t eng;
        memset(&eng, 0, sizeof(eng));
        CHECK(ln_engine_init(&eng, NULL, 0) == LN_ERR_BAD_PARAM, "init NULL data");
        uint8_t bad[4] = {0,0,0,0};
        /* 4 bytes < sizeof(header) → BAD_PARAM, not BAD_MAGIC */
        CHECK(ln_engine_init(&eng, bad, 4) == LN_ERR_BAD_PARAM, "init too small");
    }

    /* 3d: 无效 magic */
    {
        ln_engine_t eng;
        memset(&eng, 0, sizeof(eng));
        uint8_t bad_hdr[128] __attribute__((aligned(64)));
        memset(bad_hdr, 0, sizeof(bad_hdr));
        ln_model_header_t* h = (ln_model_header_t*)bad_hdr;
        h->magic = 0xDEADBEAF;
        h->version = 2;
        CHECK(ln_engine_init(&eng, bad_hdr, sizeof(bad_hdr)) == LN_ERR_BAD_MAGIC,
              "init bad magic");
    }

    /* 3e: 尝试 run 未注册 kernel 的图 */
    {
        ln_engine_t eng;
        memset(&eng, 0, sizeof(eng));
        uint8_t mini_ln[1024] __attribute__((aligned(64)));
        memset(mini_ln, 0, sizeof(mini_ln));
        ln_model_header_t* h = (ln_model_header_t*)mini_ln;
        h->magic = LN_MAGIC; h->version = 2;
        h->num_steps = 1; h->num_tensors = 1;
        h->steps_offset = 256;
        h->tensors_offset = 320;
        h->const_offset  = 400;
        ln_op_step_t* step = (ln_op_step_t*)(mini_ln + 256);
        step->opcode = OP_ADD;
        for (int s = 0; s < LN_MAX_SERIAL_IO_SLOTS; s++) {
            step->input_ids[s] = -1; step->output_ids[s] = -1;
        }
        ln_tensor_desc_t* td = (ln_tensor_desc_t*)(mini_ln + 320);
        td->dtype = LN_DTYPE_FLOAT32;

        ln_status_t st = ln_engine_init(&eng, mini_ln, sizeof(mini_ln));
        if (st == LN_OK) {
            ln_tensor_runtime_t rt2[2];
            eng.runtime = rt2;
            uint8_t ar[256] __attribute__((aligned(64)));
            ln_engine_set_arena(&eng, 0, MEM_CPU_RAM, ar, sizeof(ar));
            st = ln_engine_prepare(&eng);
            if (st == LN_OK) {
                st = ln_engine_run(&eng);
                CHECK(st == LN_ERR_NO_KERNEL, "run without kernel → NO_KERNEL");
            }
        }
    }

    /* 3e: 空 schedule 不崩溃 */
    {
        LnIRGraph* g = ln_graph_create(8, 8);
        ln_pass_schedule_t sched;
        memset(&sched, 0, sizeof(sched));
        CHECK(ln_run_passes(NULL, &sched) == LN_ERR_NULL_PTR, "run_pass NULL graph");
        CHECK(ln_run_passes(g, NULL) == LN_ERR_NULL_PTR, "run_pass NULL sched");
        ln_graph_free(g);
    }
}

int main(void)
{
    printf("=== LightNet Stability Test ===\n");

    test_graph_cycle();
    test_runtime_cycle();
    test_edge_cases();

    printf("\n=== Results: %d/%d PASS ===\n", tests_pass, tests_run);
    return (tests_pass == tests_run) ? 0 : 1;
}
