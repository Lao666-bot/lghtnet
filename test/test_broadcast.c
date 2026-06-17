/**
 * test_broadcast.c — 验证 elementwise kernel 广播行为
 *
 * 编译：
 *   gcc -std=c99 -Wall -Iinclude -Ikernels/cpu \
 *       test/test_broadcast.c kernels/cpu/elementwise.c \
 *       -o build/test_broadcast.exe -lm && build/test_broadcast.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ln_types.h"
#include "ln_kernel_utils.h"   /* ln_desc_numel, ln_desc_get_shape */

/* forward */
void ln_kernel_add(const ln_engine_t* ctx,
                   const ln_op_step_t* step,
                   void* const* inputs,
                   void* const* outputs,
                   const void* params);
void ln_kernel_mul(const ln_engine_t* ctx,
                   const ln_op_step_t* step,
                   void* const* inputs,
                   void* const* outputs,
                   const void* params);

/* 平坦索引（NCHW）*/
static inline int32_t nchw_i(int32_t n, int32_t c, int32_t h, int32_t w,
                              int32_t C, int32_t H, int32_t W) {
    return ((n * C + c) * H + h) * W + w;
}

/* 检查两个浮点数接近 */
static inline int closef(float a, float b) { return fabsf(a - b) < 1e-5f; }

/* ======== 单次广播测试 ======== */
typedef struct {
    const char* name;
    int         na, ca, ha, wa;   /* A 形状 */
    int         nb, cb, hb, wb;   /* B 形状 */
    int         no, co, ho, wo;   /* 输出形状 */
    /** 生成 A/B 数据：dst 按 (n,c,h,w) 顺序存放 */
    float     (*fill_a)(int n, int c, int h, int w);
    float     (*fill_b)(int n, int c, int h, int w);
    /** 预期输出 */
    float     (*expect)(int n, int c, int h, int w, float a, float b);
} bc_test_t;

/* ---- 填充函数 ---- */

/* A[n,c,h,w] = w + 1 */
static float fa_w(int n, int c, int h, int w) {
    (void)n; (void)c; (void)h; return (float)(w + 1);
}
/* B[n,c,h,w] = h * 100 */
static float fb_h(int n, int c, int h, int w) {
    (void)n; (void)c; (void)w; return (float)(h * 100);
}
/* 期望 Add */
static float fe_add(int n, int c, int h, int w, float a, float b) {
    (void)n; (void)c; (void)h; (void)w; return a + b;
}
/* A 恒为 5（标量广播测试）*/
static float fa_scalar(int n, int c, int h, int w) {
    (void)n; (void)c; (void)h; (void)w; return 5.0f;
}
/* A 唯一值（offset 不同，避免 Add 后同值）*/
static float fa_nchw(int n, int c, int h, int w) {
    return (float)(n * 2000 + c * 200 + h * 20 + w + 3);
}
/* B 唯一值 */
static float fb_nchw(int n, int c, int h, int w) {
    return (float)(n * 1000 + c * 100 + h * 10 + w);
}

/* ======== 执行一次测试 ======== */
static int run_bc_test(const bc_test_t* t) {
    /* 填 A */
    float* a_data = (float*)malloc(t->na * t->ca * t->ha * t->wa * sizeof(float));
    for (int n = 0; n < t->na; n++)
        for (int c = 0; c < t->ca; c++)
            for (int h = 0; h < t->ha; h++)
                for (int w = 0; w < t->wa; w++)
                    a_data[nchw_i(n,c,h,w,t->ca,t->ha,t->wa)] = t->fill_a(n,c,h,w);

    /* 填 B */
    float* b_data = (float*)malloc(t->nb * t->cb * t->hb * t->wb * sizeof(float));
    for (int n = 0; n < t->nb; n++)
        for (int c = 0; c < t->cb; c++)
            for (int h = 0; h < t->hb; h++)
                for (int w = 0; w < t->wb; w++)
                    b_data[nchw_i(n,c,h,w,t->cb,t->hb,t->wb)] = t->fill_b(n,c,h,w);

    /* 输出 */
    int on = t->no, oc = t->co, oh = t->ho, ow = t->wo;
    float* o_data = (float*)calloc(on * oc * oh * ow, sizeof(float));

    /* 构造假引擎 */
    ln_engine_t   eng;   memset(&eng, 0, sizeof(eng));
    ln_op_step_t  step;  memset(&step, 0, sizeof(step));
    step.input_ids[0] = 0;
    step.input_ids[1] = 1;
    step.output_ids[0] = 2;

    /* 张量描述符 */
    ln_tensor_desc_t desc_a, desc_b, desc_o;
    memset(&desc_a, 0, sizeof(desc_a));
    memset(&desc_b, 0, sizeof(desc_b));
    memset(&desc_o, 0, sizeof(desc_o));
    /* 通过 memcpy 写 packed 成员 */
    {
        int32_t sa[] = { t->na, t->ca, t->ha, t->wa };
        memcpy(desc_a.shape, sa, sizeof(sa));
    }
    {
        int32_t sb[] = { t->nb, t->cb, t->hb, t->wb };
        memcpy(desc_b.shape, sb, sizeof(sb));
    }
    {
        int32_t so[] = { t->no, t->co, t->ho, t->wo };
        memcpy(desc_o.shape, so, sizeof(so));
    }

    ln_tensor_desc_t descs[] = { desc_a, desc_b, desc_o };
    eng.tensor_descs = descs;
    eng.num_tensors = 3;

    void* inputs[]  = { a_data, b_data };
    void* outputs[] = { o_data };

    /* 调用 Add */
    ln_kernel_add(&eng, &step, inputs, outputs, NULL);

    /* 验证 */
    int errors = 0;
    for (int n = 0; n < on; n++) {
        for (int c = 0; c < oc; c++) {
            for (int h = 0; h < oh; h++) {
                for (int w = 0; w < ow; w++) {
                    int an = (t->na == 1) ? 0 : n;
                    int ac = (t->ca == 1) ? 0 : c;
                    int ah = (t->ha == 1) ? 0 : h;
                    int aw = (t->wa == 1) ? 0 : w;
                    int bn = (t->nb == 1) ? 0 : n;
                    int bc_val = (t->cb == 1) ? 0 : c;
                    int bh = (t->hb == 1) ? 0 : h;
                    int bw = (t->wb == 1) ? 0 : w;

                    float av = t->fill_a(an, ac, ah, aw);
                    float bv = t->fill_b(bn, bc_val, bh, bw);
                    float expected = t->expect(n, c, h, w, av, bv);
                    float got = o_data[nchw_i(n,c,h,w,oc,oh,ow)];

                    if (!closef(got, expected)) {
                        if (errors < 5)
                            printf("    FAIL [%d,%d,%d,%d]: exp %.2f got %.2f\n",
                                   n,c,h,w, expected, got);
                        errors++;
                    }
                }
            }
        }
    }

    free(a_data); free(b_data); free(o_data);

    if (errors) printf("  FAIL: %d errors\n", errors);
    else        printf("  PASS\n");
    return errors;
}

/* ======== main ======== */
int main(void) {
    int fails = 0;

    printf("=== elementwise broadcast tests ===\n\n");

    /* Test 1: [1,3,1,32] + [1,3,32,1] → [1,3,32,32] */
    bc_test_t t1 = {
        .name = "[1,3,1,32] + [1,3,32,1] → [1,3,32,32]",
        .na=1,.ca=3,.ha=1,.wa=32, .nb=1,.cb=3,.hb=32,.wb=1,
        .no=1,.co=3,.ho=32,.wo=32,
        .fill_a = fa_w, .fill_b = fb_h, .expect = fe_add
    };
    printf("Test 1: %s\n", t1.name);
    fails += run_bc_test(&t1);

    /* Test 2: 标量广播 [1,1,1,1] + [1,3,32,32] */
    bc_test_t t2 = {
        .name = "[1,1,1,1] + [1,3,32,32] (scalar)",
        .na=1,.ca=1,.ha=1,.wa=1, .nb=1,.cb=3,.hb=32,.wb=32,
        .no=1,.co=3,.ho=32,.wo=32,
        .fill_a = fa_scalar, .fill_b = fb_nchw, .expect = fe_add
    };
    printf("Test 2: %s\n", t2.name);
    fails += run_bc_test(&t2);

    /* Test 3: 同形状（退化广播）[4,3,8,8] */
    bc_test_t t3 = {
        .name = "[4,3,8,8] + [4,3,8,8] (no broadcast)",
        .na=4,.ca=3,.ha=8,.wa=8, .nb=4,.cb=3,.hb=8,.wb=8,
        .no=4,.co=3,.ho=8,.wo=8,
        .fill_a = fa_nchw, .fill_b = fb_nchw, .expect = fe_add
    };
    printf("Test 3: %s\n", t3.name);
    fails += run_bc_test(&t3);

    printf("\n=== %d test(s) failed ===\n", fails);
    return fails ? 1 : 0;
}
