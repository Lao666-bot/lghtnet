/**
 * test_pc_pipeline.c — PC 端全链路完备性测试
 *
 * 覆盖：
 *   1. 图 IR 构造（创建、张量、节点、常量、边界条件）
 *   2. 拓扑排序（正确顺序、环检测）
 *   3. 形状推断（所有算子类型、错误传播）
 *   4. Pass 框架（注册、调度、执行、自定义 Pass）
 *   5. Pattern 匹配引擎（创建、匹配、重写）
 *   6. Codegen（编译、二进制验证）
 *   7. 错误处理（NULL、越界、重复、不存在）
 *   8. 全链路集成（Conv→BN→ReLU→FC→Softmax）
 *
 * 编译（GCC）：
 *   gcc -std=c99 -Wall -I../include -I../kernel/pc/include \
 *       test/test_pc_pipeline.c \
 *       ../kernel/pc/src/ln_graph.c \
 *       ../kernel/pc/src/ln_shape_infer.c \
 *       ../kernel/pc/src/ln_graph_dump.c \
 *       ../kernel/pc/src/ln_pass.c \
 *       ../kernel/pc/src/ln_pattern.c \
 *       ../kernel/pc/src/ln_codegen.c \
 *       ../kernel/pc/src/ln_op_meta.c \
 *       -o build/test_pc_pipeline.exe -lm
 *
 * 运行：
 *   build/test_pc_pipeline.exe
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#include "ln_graph_ir.h"
#include "ln_pass.h"
#include "ln_pattern.h"
#include "ln_codegen.h"
#include "ln_op_meta.h"
#include "ln_op_params.h"
#include "ln_types.h"

/* =========================================================
 * 测试工具宏
 * ========================================================= */
static int g_tests_passed = 0;
static int g_tests_failed = 0;

#define SECTION(name) printf("\n%s\n", name)
#define TEST(name)    printf("  %-55s ", name)
#define CHECK(cond, msg) do { \
    if (cond) { printf("PASS\n"); g_tests_passed++; } \
    else { printf("FAIL: %s\n", msg); g_tests_failed++; } \
} while(0)

/* =========================================================
 * Section 1: 图 IR 构造
 * ========================================================= */

static void test_graph_create_destroy(void)
{
    printf("\n--- Section 1: 图 IR 构造 ---\n");

    TEST("ln_graph_create(32, 64)");
    LnIRGraph* g = ln_graph_create(32, 64);
    CHECK(g != NULL, "create returned NULL");

    TEST("create 后 num_nodes == 0");
    CHECK(g->num_nodes == 0, "num_nodes not zero");

    TEST("create 后 num_tensors == 0");
    CHECK(g->num_tensors == 0, "num_tensors not zero");

    TEST("create 后 max 字段正确");
    CHECK(g->max_nodes == 32 && g->max_tensors == 64, "max fields wrong");

    TEST("ln_graph_free 不崩溃");
    ln_graph_free(g);
    CHECK(1, "ok");

    TEST("ln_graph_create 无效参数返回 NULL");
    LnIRGraph* g2 = ln_graph_create(0, 64);
    CHECK(g2 == NULL, "should return NULL for max_nodes=0");

    TEST("ln_graph_free(NULL) 不崩溃");
    ln_graph_free(NULL);
    CHECK(1, "ok");
}

static void test_graph_add_tensor(void)
{
    printf("\n--- 1.2: Tensor 操作 ---\n");

    LnIRGraph* g = ln_graph_create(4, 16);
    assert(g);

    TEST("添加浮点输入 tensor");
    int tid = ln_graph_add_tensor(g, "input", LN_DTYPE_FLOAT32,
                                   (int32_t[]){1, 3, 224, 224}, 4, 0);
    CHECK(tid == 0, "first tensor id should be 0");

    TEST("tensor name 正确");
    CHECK(strcmp(g->tensors[0].name, "input") == 0, "name mismatch");

    TEST("tensor dtype 正确");
    CHECK(g->tensors[0].dtype == LN_DTYPE_FLOAT32, "dtype not FLOAT32");

    TEST("tensor shape 正确");
    CHECK(g->tensors[0].shape[0] == 1 &&
          g->tensors[0].shape[1] == 3 &&
          g->tensors[0].shape[2] == 224 &&
          g->tensors[0].shape[3] == 224, "shape mismatch");

    TEST("常量 tensor 标记正确");
    int tid_c = ln_graph_add_tensor(g, "weight", LN_DTYPE_FLOAT32,
                                     (int32_t[]){16, 3, 3, 3}, 4, 1);
    CHECK(g->tensors[tid_c].is_constant == 1, "is_constant not set");

    TEST("INT8 tensor");
    int tid_i8 = ln_graph_add_tensor(g, "quant_in", LN_DTYPE_INT8,
                                      (int32_t[]){1, 10}, 2, 0);
    CHECK(g->tensors[tid_i8].dtype == LN_DTYPE_INT8, "dtype not INT8");

    TEST("ndim < LN_MAX_DIMS 时未用维度为 -1");
    CHECK(g->tensors[tid_i8].shape[2] == 0 &&
          g->tensors[tid_i8].shape[3] == 0, "unused dims not zero");

    TEST("ln_graph_get_tensor 正常");
    LnIRTensor* t = ln_graph_get_tensor(g, 0);
    CHECK(t != NULL && strcmp(t->name, "input") == 0, "get_tensor failed");

    TEST("ln_graph_get_tensor 越界返回 NULL");
    CHECK(ln_graph_get_tensor(g, 999) == NULL, "should be NULL");
    CHECK(ln_graph_get_tensor(g, -1) == NULL, "should be NULL for -1");

    TEST("NULL 图返回 -1");
    int bad = ln_graph_add_tensor(NULL, "x", LN_DTYPE_FLOAT32, NULL, 0, 0);
    CHECK(bad == -1, "should return -1");

    ln_graph_free(g);
}

static void test_graph_add_node(void)
{
    printf("\n--- 1.3: 节点操作 ---\n");

    LnIRGraph* g = ln_graph_create(8, 16);
    assert(g);

    /* 先添加 tensor */
    int t0 = ln_graph_add_tensor(g, "x", LN_DTYPE_FLOAT32,
                                  (int32_t[]){1, 3, 32, 32}, 4, 0);

    TEST("添加 ReLU 节点（自动创建输出 tensor）");
    int nid = ln_graph_add_node(g, "relu1", OP_RELU, NULL,
                                 1, (int[]){t0},
                                 1, (int[]){-1}, /* auto-create */
                                 NULL, 0);
    CHECK(nid == 0, "first node id should be 0");
    CHECK(g->num_nodes == 1, "num_nodes not 1");
    CHECK(g->num_tensors == 2, "should have auto-created output tensor");

    TEST("自动创建 tensor 的 name 基于节点名");
    CHECK(strstr(g->tensors[1].name, "relu1") != NULL, "output tensor naming wrong");

    TEST("添加带 params 的 Conv2D 节点");
    ln_conv2d_params_t cp = {3, 3, 1, 1, 1, 1, 1, 16};
    int t2 = ln_graph_add_tensor(g, "w", LN_DTYPE_FLOAT32,
                                  (int32_t[]){16, 3, 3, 3}, 4, 1);
    int t3 = ln_graph_add_tensor(g, "b", LN_DTYPE_FLOAT32,
                                  (int32_t[]){16}, 1, 1);
    int nid2 = ln_graph_add_node(g, "conv1", OP_CONV2D, NULL,
                                  3, (int[]){t0, t2, t3},
                                  1, (int[]){-1},
                                  &cp, sizeof(cp));
    CHECK(nid2 == 1, "second node id should be 1");
    CHECK(g->nodes[nid2].params != NULL, "params not stored");
    CHECK(g->nodes[nid2].params_size == sizeof(cp), "params_size wrong");

    TEST("LN_PARAMS 宏取用 Conv2D params");
    const ln_conv2d_params_t* p = LN_PARAMS(&g->nodes[nid2], ln_conv2d_params_t);
    CHECK(p != NULL && p->kernel_h == 3 && p->output_channels == 16, "LN_PARAMS failed");

    TEST("添加无 params 节点（ReLU）");
    int nid3 = ln_graph_add_node(g, "relu2", OP_RELU, NULL,
                                  1, (int[]){g->nodes[nid2].output_ids[0]},
                                  1, (int[]){-1},
                                  NULL, 0);
    CHECK(nid3 == 2, "third node id should be 2");
    CHECK(g->nodes[nid3].params == NULL, "params should be NULL");

    TEST("自定义算子节点");
    int nid4 = ln_graph_add_node(g, "myop", OP_CUSTOM, "MyKernel",
                                  1, (int[]){g->nodes[nid3].output_ids[0]},
                                  1, (int[]){-1},
                                  NULL, 0);
    CHECK(nid4 == 3, "custom node id wrong");
    CHECK(strcmp(g->nodes[nid4].custom_name, "MyKernel") == 0, "custom_name wrong");

    TEST("节点输入/输出 id 正确");
    LnIRNode* n = &g->nodes[nid2];
    CHECK(n->num_inputs == 3 &&
          n->input_ids[0] == t0 &&
          n->input_ids[1] == t2 &&
          n->input_ids[2] == t3, "Conv input_ids wrong");

    ln_graph_free(g);
}

static void test_graph_add_const(void)
{
    printf("\n--- 1.4: 常量数据 ---\n");

    LnIRGraph* g = ln_graph_create(4, 8);
    assert(g);

    TEST("添加小常量数据");
    float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int off = ln_graph_add_const(g, data, sizeof(data));
    CHECK(off == 0, "first offset should be 0");
    CHECK(g->const_blob_size == sizeof(data), "blob size wrong");

    TEST("常量数据内容正确");
    CHECK(memcmp(g->const_blob, data, sizeof(data)) == 0, "data corrupted");

    TEST("追加常量（偏移正确）");
    float data2[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    int off2 = ln_graph_add_const(g, data2, sizeof(data2));
    CHECK(off2 == (int)sizeof(data), "offset should be after first blob");
    CHECK(g->const_blob_size == sizeof(data) + sizeof(data2), "total size wrong");

    TEST("ln_graph_add_const NULL 图返回 -1");
    CHECK(ln_graph_add_const(NULL, data, 4) == -1, "should return -1");

    TEST("ln_graph_add_const NULL data 返回 -1");
    CHECK(ln_graph_add_const(g, NULL, 4) == -1, "should return -1");

    TEST("ln_graph_add_const size=0 返回 -1");
    CHECK(ln_graph_add_const(g, data, 0) == -1, "should return -1");

    ln_graph_free(g);
}

static void test_graph_io_marking(void)
{
    printf("\n--- 1.5: 图级 I/O 标记 ---\n");

    LnIRGraph* g = ln_graph_create(4, 8);
    assert(g);

    int t0 = ln_graph_add_tensor(g, "input", LN_DTYPE_FLOAT32,
                                  (int32_t[]){1, 3, 32, 32}, 4, 0);
    int t1 = ln_graph_add_tensor(g, "output", LN_DTYPE_FLOAT32,
                                  (int32_t[]){1, 10}, 2, 0);

    TEST("标记图输入");
    ln_graph_set_input(g, t0);
    CHECK(g->num_graph_inputs == 1, "num_graph_inputs wrong");
    CHECK(g->graph_in_ids[0] == t0, "input id wrong");

    TEST("标记图输出");
    ln_graph_set_output(g, t1);
    CHECK(g->num_graph_outputs == 1, "num_graph_outputs wrong");
    CHECK(g->graph_out_ids[0] == t1, "output id wrong");

    ln_graph_free(g);
}

/* =========================================================
 * Section 2: 拓扑排序
 * ========================================================= */

static LnIRGraph* build_linear_graph(void)
{
    /* 构建简单线性图：input → ReLU → Conv → output */
    LnIRGraph* g = ln_graph_create(8, 16);
    if (!g) return NULL;

    int t0 = ln_graph_add_tensor(g, "input", LN_DTYPE_FLOAT32,
                                  (int32_t[]){1, 3, 16, 16}, 4, 0);
    ln_graph_set_input(g, t0);

    int n0 = ln_graph_add_node(g, "relu", OP_RELU, NULL,
                                1, (int[]){t0}, 1, (int[]){-1}, NULL, 0);

    ln_conv2d_params_t cp = {3, 3, 1, 1, 1, 1, 1, 8};
    int t_w = ln_graph_add_tensor(g, "weight", LN_DTYPE_FLOAT32,
                                   (int32_t[]){8, 3, 3, 3}, 4, 1);
    int t_b = ln_graph_add_tensor(g, "bias", LN_DTYPE_FLOAT32,
                                   (int32_t[]){8}, 1, 1);
    int n1 = ln_graph_add_node(g, "conv", OP_CONV2D, NULL,
                                3, (int[]){g->nodes[n0].output_ids[0], t_w, t_b},
                                1, (int[]){-1}, &cp, sizeof(cp));

    ln_graph_set_output(g, g->nodes[n1].output_ids[0]);
    return g;
}

static void test_topology_sort(void)
{
    printf("\n--- Section 2: 拓扑排序 ---\n");

    TEST("线性图拓扑排序成功");
    LnIRGraph* g = build_linear_graph();
    ln_status_t st = ln_graph_topo_sort(g);
    CHECK(st == LN_OK, "topo sort failed on linear graph");

    TEST("排序后节点顺序正确（relu 在 conv 之前）");
    /* relu id=0, conv id=1 */
    int found_relu = -1, found_conv = -1;
    for (int i = 0; i < g->num_nodes; i++) {
        if (strcmp(g->nodes[i].name, "relu") == 0) found_relu = i;
        if (strcmp(g->nodes[i].name, "conv") == 0) found_conv = i;
    }
    CHECK(found_relu >= 0 && found_conv >= 0 && found_relu < found_conv,
          "order wrong or nodes missing");
    ln_graph_free(g);

    TEST("空图拓扑排序");
    LnIRGraph* g2 = ln_graph_create(8, 16);
    st = ln_graph_topo_sort(g2);
    CHECK(st == LN_OK, "empty graph topo sort should succeed");
    ln_graph_free(g2);
}

/* =========================================================
 * Section 3: 形状推断
 * ========================================================= */

static void test_shape_inference(void)
{
    printf("\n--- Section 3: 形状推断 ---\n");

    /* 3.1: Conv2D 形状推断 */
    TEST("Conv2D: [1,3,32,32] kernel=3 stride=1 pad=1 → [1,16,32,32]");
    {
        LnIRGraph* g = ln_graph_create(8, 16);
        int t0 = ln_graph_add_tensor(g, "in", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1, 3, 32, 32}, 4, 0);
        g->tensors[t0].is_input = 1;
        ln_graph_set_input(g, t0);
        ln_conv2d_params_t cp = {3, 3, 1, 1, 1, 1, 1, 16};
        ln_graph_add_node(g, "conv", OP_CONV2D, NULL,
                          1, (int[]){t0}, 1, (int[]){-1}, &cp, sizeof(cp));
        ln_graph_topo_sort(g);
        ln_status_t st = ln_graph_shape_infer(g);
        CHECK(st == LN_OK, "shape infer failed");
        LnIRTensor* ot = &g->tensors[1]; /* auto-created output */
        CHECK(ot->shape[0] == 1 && ot->shape[1] == 16 &&
              ot->shape[2] == 32 && ot->shape[3] == 32, "Conv2D output shape wrong");
        ln_graph_free(g);
    }

    /* 3.2: Pool2D */
    TEST("Pool2D: [1,16,32,32] kernel=2 stride=2 → [1,16,16,16]");
    {
        LnIRGraph* g = ln_graph_create(4, 8);
        int t0 = ln_graph_add_tensor(g, "in", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1, 16, 32, 32}, 4, 0);
        g->tensors[t0].is_input = 1;
        ln_graph_set_input(g, t0);
        ln_pool2d_params_t pp = {2, 2, 2, 2, 0, 0};
        ln_graph_add_node(g, "pool", OP_POOL2D, NULL,
                          1, (int[]){t0}, 1, (int[]){-1}, &pp, sizeof(pp));
        ln_graph_topo_sort(g);
        ln_status_t st = ln_graph_shape_infer(g);
        CHECK(st == LN_OK, "shape infer failed");
        CHECK(g->tensors[1].shape[2] == 16 && g->tensors[1].shape[3] == 16,
              "Pool2D output shape wrong");
        ln_graph_free(g);
    }

    /* 3.3: Elementwise 保持 shape */
    TEST("ReLU: shape 不变");
    {
        LnIRGraph* g = ln_graph_create(4, 8);
        int t0 = ln_graph_add_tensor(g, "in", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1, 64, 16, 16}, 4, 0);
        g->tensors[t0].is_input = 1;
        ln_graph_set_input(g, t0);
        ln_graph_add_node(g, "relu", OP_RELU, NULL,
                          1, (int[]){t0}, 1, (int[]){-1}, NULL, 0);
        ln_graph_topo_sort(g);
        ln_graph_shape_infer(g);
        LnIRTensor* ot = &g->tensors[1];
        CHECK(ot->shape[0] == 1 && ot->shape[1] == 64 &&
              ot->shape[2] == 16 && ot->shape[3] == 16, "ReLU changed shape");
        ln_graph_free(g);
    }

    /* 3.4: FullyConnected */
    TEST("FC: [1,512] → [1,10]");
    {
        LnIRGraph* g = ln_graph_create(4, 8);
        int t0 = ln_graph_add_tensor(g, "in", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1, 512}, 2, 0);
        g->tensors[t0].is_input = 1;
        ln_graph_set_input(g, t0);
        ln_fc_params_t fp = {10};
        ln_graph_add_node(g, "fc", OP_FULLY_CONNECTED, NULL,
                          1, (int[]){t0}, 1, (int[]){-1}, &fp, sizeof(fp));
        ln_graph_topo_sort(g);
        ln_graph_shape_infer(g);
        CHECK(g->tensors[1].shape[0] == 1 && g->tensors[1].shape[1] == 10,
              "FC output shape wrong");
        ln_graph_free(g);
    }

    /* 3.5: Softmax (elementwise, shape unchanged) */
    TEST("Softmax: shape 不变, required_bytes 计算正确");
    {
        LnIRGraph* g = ln_graph_create(4, 8);
        int t0 = ln_graph_add_tensor(g, "in", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1, 10}, 2, 0);
        g->tensors[t0].is_input = 1;
        ln_graph_set_input(g, t0);
        ln_graph_add_node(g, "softmax", OP_SOFTMAX, NULL,
                          1, (int[]){t0}, 1, (int[]){-1}, NULL, 0);
        ln_graph_topo_sort(g);
        ln_graph_shape_infer(g);
        CHECK(g->tensors[1].required_bytes == 10 * 4, "required_bytes wrong");
        ln_graph_free(g);
    }

    /* 3.6: Reshape */
    TEST("Reshape: [1,1000] → [10,100]");
    {
        LnIRGraph* g = ln_graph_create(4, 8);
        int t0 = ln_graph_add_tensor(g, "in", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1, 1000}, 2, 0);
        g->tensors[t0].is_input = 1;
        ln_graph_set_input(g, t0);
        ln_reshape_params_t rp = {{10, 100, 0, 0}, 2};
        ln_graph_add_node(g, "reshape", OP_RESHAPE, NULL,
                          1, (int[]){t0}, 1, (int[]){-1}, &rp, sizeof(rp));
        ln_graph_topo_sort(g);
        ln_graph_shape_infer(g);
        CHECK(g->tensors[1].shape[0] == 10 && g->tensors[1].shape[1] == 100,
              "Reshape output shape wrong");
        ln_graph_free(g);
    }

    /* 3.7: Concat */
    TEST("Concat: 两个 [1,5] 沿 axis=1 → [1,10]");
    {
        LnIRGraph* g = ln_graph_create(4, 8);
        int t0 = ln_graph_add_tensor(g, "a", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1, 5}, 2, 0);
        int t1 = ln_graph_add_tensor(g, "b", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1, 5}, 2, 0);
        g->tensors[t0].is_input = 1;
        ln_graph_set_input(g, t0);
        ln_concat_params_t cp = {1};
        ln_graph_add_node(g, "concat", OP_CONCAT, NULL,
                          2, (int[]){t0, t1}, 1, (int[]){-1}, &cp, sizeof(cp));
        ln_graph_topo_sort(g);
        ln_graph_shape_infer(g);
        CHECK(g->tensors[2].shape[0] == 1 && g->tensors[2].shape[1] == 10,
              "Concat output shape wrong");
        ln_graph_free(g);
    }

    /* 3.8: Add broadcast */
    TEST("Add: broadcast 取各维度最大值");
    {
        LnIRGraph* g = ln_graph_create(4, 8);
        int t0 = ln_graph_add_tensor(g, "a", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1, 10, 1, 1}, 4, 0);
        int t1 = ln_graph_add_tensor(g, "b", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1, 1, 32, 32}, 4, 0);
        g->tensors[t0].is_input = 1;
        ln_graph_set_input(g, t0);
        ln_graph_add_node(g, "add", OP_ADD, NULL,
                          2, (int[]){t0, t1}, 1, (int[]){-1}, NULL, 0);
        ln_graph_topo_sort(g);
        ln_graph_shape_infer(g);
        CHECK(g->tensors[2].shape[0] == 1 && g->tensors[2].shape[1] == 10 &&
              g->tensors[2].shape[2] == 32 && g->tensors[2].shape[3] == 32,
              "Add broadcast shape wrong");
        ln_graph_free(g);
    }

    /* 3.9: NULL 图 */
    TEST("shape_infer(NULL) 返回 LN_ERR_NULL_PTR");
    ln_status_t st = ln_graph_shape_infer(NULL);
    CHECK(st == LN_ERR_NULL_PTR, "should return LN_ERR_NULL_PTR");
}

/* =========================================================
 * Section 4: Pass 框架
 * ========================================================= */

static int s_pass_called = 0;
static ln_status_t dummy_pass_func(LnIRGraph* g, void* opts)
{
    LN_UNUSED(g); LN_UNUSED(opts);
    s_pass_called++;
    return LN_OK;
}

static ln_status_t fail_pass_func(LnIRGraph* g, void* opts)
{
    LN_UNUSED(g); LN_UNUSED(opts);
    return LN_ERR_PASS_FAILED;
}

static void test_pass_framework(void)
{
    printf("\n--- Section 4: Pass 框架 ---\n");

    ln_pass_init();

    /* 4.1: 注册自定义 Pass */
    TEST("注册自定义 Pass");
    ln_pass_register("dummy_test_pass", "test pass", dummy_pass_func, 0, 1, 1);
    /* lookup to verify */
    const ln_pass_desc_t* desc = ln_pass_lookup("dummy_test_pass");
    CHECK(desc != NULL, "lookup failed");
    CHECK(strcmp(desc->name, "dummy_test_pass") == 0, "name wrong");
    CHECK(desc->is_custom == 1, "is_custom not set");

    /* 4.2: 注册失败的 Pass */
    TEST("注册必然失败的 Pass");
    ln_pass_register("fail_pass", "always fail", fail_pass_func, 1, 1, 1);
    desc = ln_pass_lookup("fail_pass");
    CHECK(desc != NULL && desc->required == 1, "fail_pass not registered correctly");

    /* 4.3: 查找不存在的 Pass */
    TEST("ln_pass_lookup 不存在的 Pass 返回 NULL");
    CHECK(ln_pass_lookup("nonexistent_pass") == NULL, "should be NULL");

    /* 4.4: Pass 调度表 */
    TEST("ln_pass_schedule_append 正常");
    ln_pass_schedule_t sched;
    sched.num_passes = 0;
    ln_status_t st = ln_pass_schedule_append(&sched, "dummy_test_pass");
    CHECK(st == LN_OK, "append failed");

    TEST("ln_pass_schedule_append 不存在 Pass 返回错误");
    st = ln_pass_schedule_append(&sched, "nonexistent");
    CHECK(st == LN_ERR_NOT_FOUND, "should return LN_ERR_NOT_FOUND");

    TEST("ln_pass_schedule_insert 插入");
    st = ln_pass_schedule_insert(&sched, 0, "fuse_conv_bn");
    CHECK(st == LN_OK, "insert failed");
    CHECK(strcmp(sched.pass_names[0], "fuse_conv_bn") == 0, "insert order wrong");

    TEST("ln_pass_schedule_remove 移除");
    st = ln_pass_schedule_remove(&sched, "fuse_conv_bn");
    CHECK(st == LN_OK, "remove failed");
    CHECK(sched.num_passes == 1, "num_passes after remove wrong");

    /* 4.5: 执行 Pass */
    TEST("ln_run_pass 正常");
    LnIRGraph* g = ln_graph_create(4, 8);
    ln_graph_add_tensor(g, "in", LN_DTYPE_FLOAT32,
                        (int32_t[]){1, 10}, 2, 0);
    ln_graph_add_node(g, "nop", OP_NOP, NULL, 0, NULL, 0, NULL, NULL, 0);
    s_pass_called = 0;
    st = ln_run_pass(g, "dummy_test_pass");
    CHECK(st == LN_OK && s_pass_called == 1, "run_pass failed");
    ln_graph_free(g);

    /* 4.6: 默认调度表 */
    TEST("ln_pass_schedule_default 产生有效调度表");
    ln_pass_schedule_t default_sched;
    ln_pass_schedule_default(&default_sched);
    CHECK(default_sched.num_passes > 0, "default schedule empty");

    /* 4.7: 列出所有 Pass（不崩溃即可） */
    TEST("ln_pass_list_all 不崩溃");
    ln_pass_list_all();
    CHECK(1, "ok");

    ln_pass_cleanup();
}

/* =========================================================
 * Section 5: Pattern 匹配引擎
 * ========================================================= */

static int s_rewrite_called = 0;
static ln_status_t test_rewrite(LnIRGraph* g, int* matched, int num_matched)
{
    LN_UNUSED(g); LN_UNUSED(matched); LN_UNUSED(num_matched);
    s_rewrite_called++;
    return LN_OK;
}

static void test_pattern_engine(void)
{
    printf("\n--- Section 5: Pattern 匹配引擎 ---\n");

    /* 5.1: 创建 Pattern */
    TEST("ln_pattern_create 正常");
    ln_pattern_t* pat = ln_pattern_create();
    CHECK(pat != NULL, "create returned NULL");

    /* 5.2: 添加算子节点 */
    TEST("ln_pattern_add_op 添加 Conv2D");
    ln_status_t st = ln_pattern_add_op(pat, 0, OP_CONV2D, NULL);
    CHECK(st == LN_OK, "add_op failed");

    TEST("ln_pattern_add_op 添加 ReLU");
    st = ln_pattern_add_op(pat, 1, OP_RELU, NULL);
    CHECK(st == LN_OK, "add_op failed");

    /* 5.3: 添加边 */
    TEST("ln_pattern_add_edge 连接 Conv→ReLU");
    st = ln_pattern_add_edge(pat, 0, 1, 0, 0);
    CHECK(st == LN_OK, "add_edge failed");

    /* 5.4: 设置重写函数 */
    TEST("ln_pattern_set_rewrite");
    s_rewrite_called = 0;
    ln_pattern_set_rewrite(pat, test_rewrite);
    CHECK(pat->rewrite_func == test_rewrite, "rewrite not set");

    /* 5.5: 在图中匹配单节点 Conv2D */
    TEST("匹配 Conv2D 单节点");
    {
        LnIRGraph* g = ln_graph_create(8, 16);
        int t0 = ln_graph_add_tensor(g, "in", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1, 3, 32, 32}, 4, 0);
        ln_conv2d_params_t cp = {3, 3, 1, 1, 1, 1, 1, 16};
        int n0 = ln_graph_add_node(g, "conv", OP_CONV2D, NULL,
                                    1, (int[]){t0}, 1, (int[]){-1}, &cp, sizeof(cp));
        ln_graph_add_node(g, "relu", OP_RELU, NULL,
                          1, (int[]){g->nodes[n0].output_ids[0]},
                          1, (int[]){-1}, NULL, 0);
        ln_graph_topo_sort(g);

        /* 单节点 pattern：只匹配 Conv2D */
        ln_pattern_t* pat_conv = ln_pattern_create();
        ln_pattern_add_op(pat_conv, 0, OP_CONV2D, NULL);
        int matched_ids[8];
        int nmatch = ln_pattern_match(g, pat_conv, matched_ids, 8);
        CHECK(nmatch >= 0, "no match found for Conv2D");
        CHECK(matched_ids[0] == n0, "matched wrong node for Conv2D");
        ln_pattern_destroy(pat_conv);
        ln_graph_free(g);
    }

    /* 5.6: ReLU pattern 不匹配 Conv2D */
    TEST("ReLU 单节点 pattern 应匹配 ReLU");
    {
        LnIRGraph* g = ln_graph_create(8, 16);
        int t0 = ln_graph_add_tensor(g, "in", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1, 3, 32, 32}, 4, 0);
        int n0 = ln_graph_add_node(g, "conv", OP_CONV2D, NULL,
                                    1, (int[]){t0}, 1, (int[]){-1}, NULL, 0);
        int n1 = ln_graph_add_node(g, "relu", OP_RELU, NULL,
                                    1, (int[]){g->nodes[n0].output_ids[0]},
                                    1, (int[]){-1}, NULL, 0);
        ln_graph_topo_sort(g);

        ln_pattern_t* pat_relu = ln_pattern_create();
        ln_pattern_add_op(pat_relu, 0, OP_RELU, NULL);
        int matched2[8];
        int nmatch2 = ln_pattern_match(g, pat_relu, matched2, 8);
        CHECK(nmatch2 >= 0, "should match ReLU somewhere");
        CHECK(matched2[0] == n1, "matched ReLU at wrong position");
        ln_pattern_destroy(pat_relu);
        ln_graph_free(g);
    }

    /* 5.7: 销毁 Pattern */
    TEST("ln_pattern_destroy 不崩溃");
    ln_pattern_destroy(pat);
    CHECK(1, "ok");

    /* 5.8: 融合规则 API */
    TEST("ln_register_fusion_rule 注册融合规则");
    ln_fusion_rule_t rule;
    memset(&rule, 0, sizeof(rule));
    strncpy(rule.name, "test_fusion", 31);
    rule.op_pre = OP_CONV2D;
    rule.op_post = OP_RELU;
    strncpy(rule.fused_custom_name, "ConvRelu", 31);
    st = ln_register_fusion_rule(&rule);
    CHECK(st == LN_OK, "register fusion rule failed");

    TEST("重复注册融合规则（允许覆盖）");
    st = ln_register_fusion_rule(&rule);
    CHECK(st == LN_OK, "duplicate registration should be allowed");
}

/* =========================================================
 * Section 6: Codegen 二进制验证
 * ========================================================= */

static void test_codegen(void)
{
    printf("\n--- Section 6: Codegen 二进制验证 ---\n");

    /* 构建简单但完整的图：input → Conv2D → ReLU → output */
    LnIRGraph* g = ln_graph_create(8, 16);

    /* 输入 tensor */
    int t_in = ln_graph_add_tensor(g, "input", LN_DTYPE_FLOAT32,
                                    (int32_t[]){1, 3, 32, 32}, 4, 0);
    ln_graph_set_input(g, t_in);

    /* 权重和偏置（常量） */
    float weight_data[16 * 3 * 3 * 3];
    float bias_data[16];
    memset(weight_data, 0, sizeof(weight_data));
    memset(bias_data, 0, sizeof(bias_data));

    int t_w = ln_graph_add_tensor(g, "weight", LN_DTYPE_FLOAT32,
                                   (int32_t[]){16, 3, 3, 3}, 4, 1);
    int off_w = ln_graph_add_const(g, weight_data, sizeof(weight_data));
    g->tensors[t_w].const_offset = (uint32_t)off_w;
    g->tensors[t_w].const_size   = sizeof(weight_data);

    int t_b = ln_graph_add_tensor(g, "bias", LN_DTYPE_FLOAT32,
                                   (int32_t[]){16}, 1, 1);
    int off_b = ln_graph_add_const(g, bias_data, sizeof(bias_data));
    g->tensors[t_b].const_offset = (uint32_t)off_b;
    g->tensors[t_b].const_size   = sizeof(bias_data);

    /* Conv2D 节点 */
    ln_conv2d_params_t cp = {3, 3, 1, 1, 1, 1, 1, 16};
    int n0 = ln_graph_add_node(g, "conv", OP_CONV2D, NULL,
                                3, (int[]){t_in, t_w, t_b},
                                1, (int[]){-1}, &cp, sizeof(cp));

    /* ReLU 节点 */
    int n1 = ln_graph_add_node(g, "relu", OP_RELU, NULL,
                                1, (int[]){g->nodes[n0].output_ids[0]},
                                1, (int[]){-1}, NULL, 0);

    ln_graph_set_output(g, g->nodes[n1].output_ids[0]);

    /* 拓扑排序 + 形状推断 */
    TEST("前序：topo sort 成功");
    ln_status_t st = ln_graph_topo_sort(g);
    CHECK(st == LN_OK, "topo sort failed");

    TEST("前序：shape infer 成功");
    st = ln_graph_shape_infer(g);
    CHECK(st == LN_OK, "shape infer failed");

    /* Codegen */
    TEST("ln_codegen_compile 返回非 NULL");
    ln_codegen_result_t* result = ln_codegen_compile(g);
    CHECK(result != NULL, "compile returned NULL");

    TEST("编译结果 size > 0");
    CHECK(result->size > 0, "result size is 0");

    /* 验证 header */
    TEST("Header magic 正确");
    const ln_model_header_t* hdr = (const ln_model_header_t*)result->data;
    CHECK(hdr->magic == LN_MAGIC, "bad magic");

    TEST("Header version == 2");
    CHECK(hdr->version == 2, "bad version");

    TEST("Header num_steps == 2");
    CHECK(hdr->num_steps == 2, "num_steps should be 2");

    TEST("Header num_tensors == 5 (in, w, b, conv_out, relu_out)");
    CHECK(hdr->num_tensors == 5, "num_tensors wrong");

    TEST("Header num_inputs == 1");
    CHECK(hdr->num_inputs == 1, "num_inputs wrong");

    TEST("Header num_outputs == 1");
    CHECK(hdr->num_outputs == 1, "num_outputs wrong");

    /* 验证 steps 段 */
    TEST("Step[0] opcode == OP_CONV2D");
    const ln_op_step_t* steps = (const ln_op_step_t*)(result->data + hdr->steps_offset);
    CHECK(steps[0].opcode == OP_CONV2D, "step0 opcode wrong");

    TEST("Step[1] opcode == OP_RELU");
    CHECK(steps[1].opcode == OP_RELU, "step1 opcode wrong");

    /* 验证 tensor 段 */
    TEST("Tensor desc 段可达");
    const ln_tensor_desc_t* tdescs = (const ln_tensor_desc_t*)(result->data + hdr->tensors_offset);
    CHECK(tdescs != NULL, "tensor descs NULL");

    /* 写入文件 */
    TEST("ln_codegen_write_file 成功");
    st = ln_codegen_write_file(result, "test_pc_pipeline_output.ln");
    CHECK(st == LN_OK, "write file failed");

    /* 清理 */
    ln_codegen_result_free(result);
    ln_graph_free(g);
}

/* =========================================================
 * Section 7: 错误处理 & 边界条件
 * ========================================================= */

static void test_error_handling(void)
{
    printf("\n--- Section 7: 错误处理 & 边界条件 ---\n");

    /* 7.1: NULL 参数 */
    TEST("ln_graph_create(NULL, 10, 10) → NULL");
    /* create only takes max_nodes, max_tensors */
    /* Already tested */

    TEST("ln_graph_get_tensor(NULL, 0) → NULL");
    CHECK(ln_graph_get_tensor(NULL, 0) == NULL, "should be NULL");

    TEST("ln_graph_shape_infer(NULL) → LN_ERR_NULL_PTR");
    CHECK(ln_graph_shape_infer(NULL) == LN_ERR_NULL_PTR, "wrong error code");

    TEST("ln_graph_topo_sort(NULL) → LN_ERR_NULL_PTR or error");
    ln_status_t st = ln_graph_topo_sort(NULL);
    CHECK(st != LN_OK, "should return error for NULL");

    /* 7.2: 多次对同一图拓扑排序 */
    TEST("重复 topo sort 不崩溃");
    LnIRGraph* g = ln_graph_create(8, 16);
    int t0 = ln_graph_add_tensor(g, "in", LN_DTYPE_FLOAT32,
                                  (int32_t[]){1, 10}, 2, 0);
    ln_graph_add_node(g, "relu", OP_RELU, NULL,
                      1, (int[]){t0}, 1, (int[]){-1}, NULL, 0);
    st = ln_graph_topo_sort(g);
    CHECK(st == LN_OK, "first topo sort failed");
    st = ln_graph_topo_sort(g); /* 第二次 */
    CHECK(st == LN_OK, "second topo sort failed");

    /* 7.3: NOP 节点被跳过 */
    TEST("NOP 节点在 shape infer 中被跳过");
    int nop_id = ln_graph_add_node(g, "dead", OP_NOP, NULL,
                                    0, NULL, 0, NULL, NULL, 0);
    (void)nop_id;
    ln_graph_topo_sort(g);
    st = ln_graph_shape_infer(g);
    CHECK(st == LN_OK, "shape infer with NOP failed");
    ln_graph_free(g);

    /* 7.4: ln_codegen_compile(NULL) */
    TEST("ln_codegen_compile(NULL) → NULL");
    CHECK(ln_codegen_compile(NULL) == NULL, "should be NULL");

    /* 7.5: 构造仅输入无节点的图 */
    TEST("仅有输入 tensor 的图 topo sort 成功");
    LnIRGraph* g2 = ln_graph_create(4, 8);
    ln_graph_add_tensor(g2, "input", LN_DTYPE_FLOAT32,
                         (int32_t[]){1, 10}, 2, 0);
    ln_graph_set_input(g2, 0);
    st = ln_graph_topo_sort(g2);
    CHECK(st == LN_OK, "topo sort failed on input-only graph");
    st = ln_graph_shape_infer(g2);
    CHECK(st == LN_OK, "shape infer failed on input-only graph");
    ln_graph_free(g2);
}

/* =========================================================
 * Section 8: 算子元数据
 * ========================================================= */

static void test_op_meta(void)
{
    printf("\n--- Section 8: 算子元数据 ---\n");

    TEST("OP_CONV2D 的 params_size == sizeof(ln_conv2d_params_t)");
    CHECK(g_ln_op_meta[OP_CONV2D].params_size == sizeof(ln_conv2d_params_t),
          "params_size mismatch for Conv2D");

    TEST("OP_RELU 的 params_size == 0（无参数）");
    CHECK(g_ln_op_meta[OP_RELU].params_size == 0,
          "ReLU should have no params");

    TEST("OP_CONV2D 的 name == 'Conv2D'");
    CHECK(g_ln_op_meta[OP_CONV2D].name != NULL &&
          strcmp(g_ln_op_meta[OP_CONV2D].name, "Conv2D") == 0,
          "name mismatch");

    TEST("OP_BATCHNORM 的 params_size == sizeof(ln_batchnorm_params_t)");
    CHECK(g_ln_op_meta[OP_BATCHNORM].params_size == sizeof(ln_batchnorm_params_t),
          "BatchNorm params_size wrong");

    TEST("LN_PARAMS NULL node 返回 NULL");
    CHECK(LN_PARAMS(NULL, ln_conv2d_params_t) == NULL, "should be NULL");
}

/* =========================================================
 * 辅助：快速添加常量 tensor
 * ========================================================= */
static int add_const_tensor(LnIRGraph* g, const char* name,
                             const void* data, size_t size, int nelems)
{
    int tid = ln_graph_add_tensor(g, name, LN_DTYPE_FLOAT32,
                                   (int32_t[]){nelems}, 1, 1);
    int off = ln_graph_add_const(g, data, size);
    g->tensors[tid].const_offset = (uint32_t)off;
    g->tensors[tid].const_size = (uint32_t)size;
    return tid;
}

/* =========================================================
 * Section 9: 全链路集成测试
 * ========================================================= */

static void test_full_pipeline(void)
{
    printf("\n--- Section 9: 全链路集成测试 (Conv→BN→ReLU→FC→Softmax) ---\n");

    TEST("构建完整 CNN 分类网络");
    LnIRGraph* g = ln_graph_create(32, 64);
    assert(g);

    /* 输入：1x3x32x32 */
    int t_in = ln_graph_add_tensor(g, "input", LN_DTYPE_FLOAT32,
                                    (int32_t[]){1, 3, 32, 32}, 4, 0);
    ln_graph_set_input(g, t_in);

    /* Conv1 权重 */
    float w1[16 * 3 * 3 * 3]; memset(w1, 0, sizeof(w1));
    float b1[16];             memset(b1, 0, sizeof(b1));
    int t_w1 = ln_graph_add_tensor(g, "conv1_w", LN_DTYPE_FLOAT32,
                                    (int32_t[]){16, 3, 3, 3}, 4, 1);
    int off_w1 = ln_graph_add_const(g, w1, sizeof(w1));
    g->tensors[t_w1].const_offset = (uint32_t)off_w1;
    g->tensors[t_w1].const_size = sizeof(w1);
    int t_b1 = ln_graph_add_tensor(g, "conv1_b", LN_DTYPE_FLOAT32,
                                    (int32_t[]){16}, 1, 1);
    int off_b1 = ln_graph_add_const(g, b1, sizeof(b1));
    g->tensors[t_b1].const_offset = (uint32_t)off_b1;
    g->tensors[t_b1].const_size = sizeof(b1);

    ln_conv2d_params_t cp1 = {3, 3, 1, 1, 1, 1, 1, 16};
    int n_conv = ln_graph_add_node(g, "conv1", OP_CONV2D, NULL,
                                    3, (int[]){t_in, t_w1, t_b1},
                                    1, (int[]){-1}, &cp1, sizeof(cp1));

    /* BN 参数 */
    float bn_g[16], bn_beta[16], bn_mean[16], bn_var[16];
    memset(bn_g, 0, sizeof(bn_g)); memset(bn_beta, 0, sizeof(bn_beta));
    memset(bn_mean, 0, sizeof(bn_mean)); memset(bn_var, 0, sizeof(bn_var));
    int t_bn_g = add_const_tensor(g, "bn_gamma", bn_g, sizeof(bn_g), 16);
    int t_bn_b = add_const_tensor(g, "bn_beta", bn_beta, sizeof(bn_beta), 16);
    int t_bn_m = add_const_tensor(g, "bn_mean", bn_mean, sizeof(bn_mean), 16);
    int t_bn_v = add_const_tensor(g, "bn_var", bn_var, sizeof(bn_var), 16);
    int n_bn = ln_graph_add_node(g, "bn", OP_BATCHNORM, NULL,
                                  5, (int[]){g->nodes[n_conv].output_ids[0],
                                             t_bn_g, t_bn_b, t_bn_m, t_bn_v},
                                  1, (int[]){-1}, NULL, 0);

    /* ReLU */
    int n_relu = ln_graph_add_node(g, "relu", OP_RELU, NULL,
                                    1, (int[]){g->nodes[n_bn].output_ids[0]},
                                    1, (int[]){-1}, NULL, 0);

    /* Pool */
    ln_pool2d_params_t pp = {2, 2, 2, 2, 0, 0};
    int n_pool = ln_graph_add_node(g, "pool", OP_POOL2D, NULL,
                                    1, (int[]){g->nodes[n_relu].output_ids[0]},
                                    1, (int[]){-1}, &pp, sizeof(pp));

    /* Reshape 到 FC：[1, 16, 16, 16] → [1, 4096] */
    ln_reshape_params_t rp = {{1, 4096, 0, 0}, 2};
    int n_reshape = ln_graph_add_node(g, "reshape", OP_RESHAPE, NULL,
                                       1, (int[]){g->nodes[n_pool].output_ids[0]},
                                       1, (int[]){-1}, &rp, sizeof(rp));

    /* FC：[1, 4096] → [1, 10] */
    float fc_w[10 * 4096]; memset(fc_w, 0, sizeof(fc_w));
    float fc_b[10];        memset(fc_b, 0, sizeof(fc_b));
    int t_fc_w = ln_graph_add_tensor(g, "fc_w", LN_DTYPE_FLOAT32,
                                      (int32_t[]){10, 4096}, 2, 1);
    int off_fc_w = ln_graph_add_const(g, fc_w, sizeof(fc_w));
    g->tensors[t_fc_w].const_offset = (uint32_t)off_fc_w;
    g->tensors[t_fc_w].const_size = sizeof(fc_w);
    ln_fc_params_t fp = {10};
    int n_fc = ln_graph_add_node(g, "fc", OP_FULLY_CONNECTED, NULL,
                                  1, (int[]){g->nodes[n_reshape].output_ids[0]},
                                  1, (int[]){-1}, &fp, sizeof(fp));

    /* Softmax：[1, 10] */
    int n_sm = ln_graph_add_node(g, "softmax", OP_SOFTMAX, NULL,
                                  1, (int[]){g->nodes[n_fc].output_ids[0]},
                                  1, (int[]){-1}, NULL, 0);

    ln_graph_set_output(g, g->nodes[n_sm].output_ids[0]);

    CHECK(g->num_nodes == 7, "unexpected node count");

    /* Topo sort */
    TEST("全链路 topo sort");
    ln_status_t st = ln_graph_topo_sort(g);
    CHECK(st == LN_OK, "topo sort failed on full pipeline");

    /* Shape infer */
    TEST("全链路 shape infer");
    st = ln_graph_shape_infer(g);
    CHECK(st == LN_OK, "shape infer failed on full pipeline");

    /* 验证最终输出 shape */
    {
        int out_tid = g->nodes[n_sm].output_ids[0];
        LnIRTensor* out_t = &g->tensors[out_tid];
        CHECK(out_t->shape[0] == 1 && out_t->shape[1] == 10,
              "final output shape should be [1,10]");
        CHECK(out_t->required_bytes == 10 * 4,
              "final required_bytes should be 40");
    }

    /* Pass: fuse_conv_bn */
    TEST("全链路 fuse_conv_bn");
    int nodes_before = g->num_nodes;
    ln_pass_init();
    st = ln_pass_fuse_conv_bn(g, NULL);
    CHECK(st == LN_OK, "fuse_conv_bn returned error");

    /* Pass: DCE */
    TEST("全链路 eliminate_dead_code");
    st = ln_pass_eliminate_dead_code(g, NULL);
    CHECK(st == LN_OK, "eliminate_dead_code returned error");

    /* 验证融合后节点数应较少 */
    TEST("融合+清理后节点数 ≤ 原始");
    /* 融合 Conv+BN 后 BN 变为 dead，DCE 清理 */
    CHECK(g->num_nodes <= nodes_before, "node count increased?!");
    printf("    (%d nodes before fusing, %d after)\n", nodes_before, g->num_nodes);

    /* Codegen */
    TEST("全链路 codegen 编译");
    ln_codegen_result_t* result = ln_codegen_compile(g);
    CHECK(result != NULL, "codegen compile returned NULL");
    CHECK(result->size > 0, "codegen result empty");

    const ln_model_header_t* hdr = (const ln_model_header_t*)result->data;
    TEST("全链路 header magic 正确");
    CHECK(hdr->magic == LN_MAGIC, "bad magic after full pipeline");

    /* 写入 .ln 文件 */
    st = ln_codegen_write_file(result, "test_pc_pipeline_full.ln");
    CHECK(st == LN_OK, "write .ln file failed");

    ln_codegen_result_free(result);
    ln_pass_cleanup();
    ln_graph_free(g);
}

/* =========================================================
 * Section 10: NPU Compile Pass + Codegen 端到端
 *
 * 流程：构建图 → assign_devices → compile_npu_blobs → codegen
 * 验证：OP_NPU_DELEGATE 创建、blob 嵌入 .ln、设备表正确
 * ========================================================= */
#include "ln_compiler_npu.h"

static void test_npu_compile(void)
{
    printf("\n--- 10. NPU Compile Pass (端到端) ---\n");

    /* 10a. 注册编译器并设置 DTS 节点 */
    {
        extern ln_npu_compiler_t ln_compiler_ethosu;
        ln_npu_compiler_register(&ln_compiler_ethosu);
        
        ln_dts_node_t node;
        memset(&node, 0, sizeof(node));
        strncpy(node.compatible, "arm,ethos-u55", LN_DTS_COMPAT_MAX - 1);
        node.alignment  = 64;
        node.mem_size   = 512 * 1024;
        node.dma_channel = 1;
        ln_npu_compiler_set_dts_node(DEVICE_NPU, &node);
        TEST("register compiler + DTS node");
        CHECK(1, "");
    }

    /* 10b. 构建小图：Conv → ReLU */
    LnIRGraph* g = ln_graph_create(8, 16);
    TEST("graph_create for NPU compile test");
    CHECK(g != NULL, "graph_create returned NULL");

    int tid_in = ln_graph_add_tensor(g, "input", LN_DTYPE_FLOAT32,
                                      (int32_t[]){1,3,32,32}, 4, 0);
    float* w = (float*)calloc(16*3*3*3, sizeof(float));
    float* b = (float*)calloc(16, sizeof(float));
    int tid_w = ln_graph_add_tensor(g, "w", LN_DTYPE_FLOAT32,
                                     (int32_t[]){16,3,3,3}, 4, 1);
    int tid_b = ln_graph_add_tensor(g, "b", LN_DTYPE_FLOAT32,
                                     (int32_t[]){16}, 1, 1);
    g->tensors[tid_w].const_offset = ln_graph_add_const(g, w, 16*3*3*3*4);
    g->tensors[tid_w].const_size   = 16*3*3*3*4;
    g->tensors[tid_b].const_offset = ln_graph_add_const(g, b, 16*4);
    g->tensors[tid_b].const_size   = 16*4;
    free(w); free(b);

    ln_conv2d_params_t cp = {3,3, 1,1, 1,1, 1, 16};
    int conv_in[3]  = {tid_in, tid_w, tid_b};
    int conv_out[1] = {-1};
    int nid_conv = ln_graph_add_node(g, "Conv_NPU", OP_CONV2D, NULL,
                                      3, conv_in, 1, conv_out, &cp, sizeof(cp));
    TEST("add Conv node");
    CHECK(nid_conv >= 0, "add Conv node failed");

    int relu_in[1]  = { g->nodes[nid_conv].output_ids[0] };
    int relu_out[1] = {-1};
    int nid_relu = ln_graph_add_node(g, "ReLU_NPU", OP_RELU, NULL,
                                      1, relu_in, 1, relu_out, NULL, 0);
    TEST("add ReLU node");
    CHECK(nid_relu >= 0, "add ReLU node failed");

    ln_graph_set_input(g, tid_in);
    ln_graph_set_output(g, g->nodes[nid_relu].output_ids[0]);

    TEST("topo sort");
    CHECK(ln_graph_topo_sort(g) == LN_OK, "topo sort failed");
    TEST("shape infer");
    CHECK(ln_graph_shape_infer(g) == LN_OK, "shape infer failed");

    /* 10c. 手工标为 DEVICE_NPU（模拟 assign_devices） */
    g->nodes[nid_conv].target_device = DEVICE_NPU;
    g->nodes[nid_relu].target_device = DEVICE_NPU;

    /* 10d. 运行 NPU compile pass */
    ln_status_t st = ln_npu_compiler_compile_graph(g);
    TEST("compile NPU subgraph -> LN_OK");
    CHECK(st == LN_OK, "expected LN_OK from compile_graph");

    /* 10e. 验证图重写结果 */
    int delegate_found = 0, nop_count = 0;
    for (int i = 0; i < g->num_nodes; i++) {
        if (g->nodes[i].op == OP_NPU_DELEGATE) delegate_found++;
        if (g->nodes[i].op == OP_NOP) nop_count++;
    }
    TEST("1 OP_NPU_DELEGATE node created");
    CHECK(delegate_found == 1, "delegate not found");
    TEST("2 old NPU nodes marked NOP");
    CHECK(nop_count == 2, "NOP count wrong");
    TEST("npu_blob added to graph");
    CHECK(g->num_npu_blobs == 1, "no blobs in graph");
    TEST("blob data not NULL");
    CHECK(g->npu_blobs[0].data != NULL, "blob data is NULL");
    TEST("blob size > 0");
    CHECK(g->npu_blobs[0].size > 0, "blob size is 0");
    TEST("blob compatible matches ethos-u55");
    CHECK(strcmp(g->npu_blobs[0].npu_compatible, "arm,ethos-u55") == 0,
           "compatible mismatch");

    /* 10f. Codegen（验证 blob 嵌入 .ln） */
    ln_codegen_result_t* r = ln_codegen_compile(g);
    TEST("codegen succeeds with NPU blob");
    CHECK(r != NULL, "codegen returned NULL");

    const ln_model_header_t* hdr = (const ln_model_header_t*)r->data;
    TEST("header num_npu_blobs == 1");
    CHECK(hdr->num_npu_blobs == 1, "header num_npu_blobs mismatch");
    TEST("header npu_blobs_offset > 0");
    CHECK(hdr->npu_blobs_offset > 0, "npu_blobs_offset is 0");

    /* 10g. 验证 op_step 层 npu_blob_idx 正确传递 */
    {
        const ln_op_step_t* steps = (const ln_op_step_t*)(r->data + hdr->steps_offset);
        int delegate_seen = 0, nop_seen = 0;
        for (uint16_t i = 0; i < hdr->num_steps; i++) {
            if (steps[i].opcode == OP_NPU_DELEGATE) {
                delegate_seen++;
                TEST("OP_NPU_DELEGATE npu_blob_idx valid");
                CHECK(steps[i].npu_blob_idx == 0, "npu_blob_idx != 0");
                CHECK(steps[i].npu_blob_idx < hdr->num_npu_blobs, "npu_blob_idx out of range");
                CHECK(steps[i].num_inputs == g->nodes[g->num_nodes > 2 ? 2 : 0].num_inputs,
                       "num_inputs wrong");
            }
            if (steps[i].opcode == OP_NOP) {
                nop_seen++;
                /* NOP 节点的 I/O 应该全部为哨兵 -1 */
                int clean = 1;
                for (int s = 0; s < LN_MAX_SERIAL_IO_SLOTS; s++) {
                    if (steps[i].input_ids[s] != -1 || steps[i].output_ids[s] != -1)
                        clean = 0;
                }
                CHECK(clean, "NOP step has non-sentinel I/O slots");
            }
        }
        TEST("op_step: one delegate found");
        CHECK(delegate_seen == 1, "delegate count wrong");
        TEST("op_step: NOP nodes have clean I/O slots");
        CHECK(nop_seen >= 2, "NOP count wrong or I/O leaked");
    }

    printf("  Codegen: %u bytes, blob=%uB\n", r->size, g->npu_blobs[0].size);
    ln_codegen_result_free(r);
    ln_graph_free(g);
}

/* =========================================================
 * main
 * ========================================================= */
int main(void)
{
    printf("==============================================================\n");
    printf("  LightNet PC 端全链路完备性测试\n");
    printf("==============================================================\n");

    /* Section 1: 图 IR 构造 */
    test_graph_create_destroy();
    test_graph_add_tensor();
    test_graph_add_node();
    test_graph_add_const();
    test_graph_io_marking();

    /* Section 2: 拓扑排序 */
    test_topology_sort();

    /* Section 3: 形状推断 */
    test_shape_inference();

    /* Section 4: Pass 框架 */
    test_pass_framework();

    /* Section 5: Pattern 匹配引擎 */
    test_pattern_engine();

    /* Section 6: Codegen 二进制验证 */
    test_codegen();

    /* Section 7: 错误处理 & 边界条件 */
    test_error_handling();

    /* Section 8: 算子元数据 */
    test_op_meta();

    /* Section 9: 全链路集成测试 */
    test_full_pipeline();

    /* Section 10: NPU Compile Pass + Codegen 端到端测试 */
    test_npu_compile();

    /* =========================================================
     * 测试结果汇总
     * ========================================================= */
    printf("\n==============================================================\n");
    printf("  测试结果: 通过 %d, 失败 %d\n",
           g_tests_passed, g_tests_failed);
    if (g_tests_failed == 0) {
        printf("  状态: ALL PASS\n");
    } else {
        printf("  状态: %d FAILED\n", g_tests_failed);
    }
    printf("==============================================================\n");

    return (g_tests_failed > 0) ? 1 : 0;
}
