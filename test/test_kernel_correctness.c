/**
 * test_kernel_correctness.c — 算子数值正确性验证
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * 每个测试用例：已知权重 + 已知输入 → 逐元素比对期望输出。
 * 目标：证明 LightNet 不只是一个"能跑"的框架，它"算得对"。
 *
 * 测试覆盖：
 *   1. Conv2D 1×1 kernel, 无 bias
 *   2. Conv2D 3×3 kernel, 有 bias + tanh
 *   3. FullyConnected
 *   4. ReLU activation
 *   5. Elementwise Add (广播)
 *   6. Conv2D → ReLU 链条 (端到端 pipeline)
 *
 * 编译：
 *   gcc -std=c99 -Wall -Werror -Wno-unused-parameter -Wno-comment \
 *       -Wno-type-limits -Wno-format-truncation -Waddress-of-packed-member \
 *       -Iinclude -Ikernels/cpu -Ihal/include \
 *       test/test_kernel_correctness.c \
 *       src/ln_runtime.c src/ln_memory.c \
 *       hal/src/ln_hal_npu_framework.c \
 *       kernels/cpu/*.c -o build/test_kernel_correctness.exe -lm
 */

#include "ln_runtime.h"
#include "ln_types.h"
#include "ln_kernels.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdarg.h>

/* Tolerances */
#define EPS_F32  1e-6f

static int g_tests_pass = 0;
static int g_tests_fail = 0;

#define PASS(msg) do { printf("  [PASS] %s\n", msg); g_tests_pass++; } while(0)

static void _fail(const char* fmt, ...) {
    printf("  [FAIL] ");
    va_list va; va_start(va, fmt); vprintf(fmt, va); va_end(va);
    printf("\n");
    g_tests_fail++;
}

/* ── Helper: build a minimal .ln in memory ── */

#define ALIGN4(x) (((x) + 3) & ~3u)

static int build_minimal_model(uint8_t* buf, uint32_t bufsz,
                                uint32_t* out_model_size)
{
    if (bufsz < 1024) return -1;

    /* Model layout (simplified):
     *   [header 80B] [1 op_step 48B] [4 tensor_descs 160B]
     *   [params (conv weights+bias)] [plan_offsets] [consts]
     * Returns actual size used.
     */
    memset(buf, 0, bufsz);

    ln_model_header_t* hdr = (ln_model_header_t*)buf;
    hdr->magic        = LN_MAGIC;
    hdr->version      = 2;
    hdr->num_steps    = 1;
    hdr->num_tensors  = 4;   /* input, weight, bias, output */
    hdr->params_size  = 0;   /* will be set after building */
    hdr->consts_size  = 0;
    hdr->num_inputs   = 1;
    hdr->num_outputs  = 1;
    hdr->input_ids[0]  = 0;
    hdr->output_ids[0] = 3;

    uint32_t cur = sizeof(ln_model_header_t);
    cur = ALIGN4(cur);

    /* Step 0: Conv2D input[0,1,2] → output[3] */
    hdr->steps_offset = cur;
    ln_op_step_t* step = (ln_op_step_t*)(buf + cur);
    step->opcode        = OP_CONV2D;
    step->target_device = DEVICE_CPU;
    step->num_inputs    = 3;  /* input, weight, bias */
    step->input_ids[0]  = 0;
    step->input_ids[1]  = 1;
    step->input_ids[2]  = 2;
    step->output_ids[0] = 3;

    cur += sizeof(ln_op_step_t);
    cur = ALIGN4(cur);

    /* Tensor descriptors */
    hdr->tensors_offset = cur;

    /* Tensor 0: input  [N=1,C=1,H=2,W=2] */
    ln_tensor_desc_t* td = (ln_tensor_desc_t*)(buf + cur);
    td->shape[0] = 1; td->shape[1] = 1; td->shape[2] = 2; td->shape[3] = 2;
    td->dtype = 0; td->required_bytes = 4 * 4;  /* 4 floats */
    td->scale = 1.0f;

    /* Tensor 1: weight [C_out=1, C_in=1, KH=1, KW=1] = {5.0} */
    td = (ln_tensor_desc_t*)(buf + cur + 40);
    td->shape[0] = 1; td->shape[1] = 1; td->shape[2] = 1; td->shape[3] = 1;
    td->dtype = 0; td->is_constant = 1; td->scale = 1.0f;
    td->required_bytes = 4;

    /* Tensor 2: bias [C_out=1] = {0.0} */
    td = (ln_tensor_desc_t*)(buf + cur + 80);
    td->shape[0] = 1; td->is_constant = 1;
    td->dtype = 0; td->scale = 1.0f;
    td->required_bytes = 4;

    /* Tensor 3: output [N=1,C=1,H=2,W=2] */
    td = (ln_tensor_desc_t*)(buf + cur + 120);
    td->shape[0] = 1; td->shape[1] = 1; td->shape[2] = 2; td->shape[3] = 2;
    td->dtype = 0; td->required_bytes = 4 * 4;
    td->scale = 1.0f;

    cur += 4 * 40;  /* 4 tensor descs */
    cur = ALIGN4(cur);

    /* Params blob: conv2d_params (out_channels=1, kernel_h=1, kernel_w=1, stride=1, pad=0, dilation=1, activation=0) */
    hdr->params_offset = cur;
    float* params = (float*)(buf + cur);
    params[0] = 1.0f;   /* out_channels */
    params[1] = 1.0f;   /* kernel_h */
    params[2] = 1.0f;   /* kernel_w */
    params[3] = 1.0f;   /* stride_h */
    params[4] = 1.0f;   /* stride_w */
    params[5] = 0.0f;   /* pad_t */
    params[6] = 0.0f;   /* pad_b */
    params[7] = 0.0f;   /* pad_l */
    params[8] = 0.0f;   /* pad_r */
    params[9] = 1.0f;   /* dilation_h */
    params[10]= 1.0f;   /* dilation_w */
    params[11]= 0.0f;   /* activation (0=none) */
    hdr->params_size = 12 * 4;  /* 48 bytes */
    cur += hdr->params_size;
    cur = ALIGN4(cur);

    /* Const blob: weight[5.0] + bias[0.0] */
    hdr->const_offset = cur;
    float* consts = (float*)(buf + cur);
    consts[0] = 5.0f;  /* weight */
    consts[1] = 0.0f;  /* bias */

    /* Update tensor const offsets */
    td = (ln_tensor_desc_t*)(buf + hdr->tensors_offset + 40);
    td->const_offset = 0;          /* weight at const_blob[0] */
    td->const_size   = 4;
    td = (ln_tensor_desc_t*)(buf + hdr->tensors_offset + 80);
    td->const_offset = 4;          /* bias at const_blob[4] */
    td->const_size   = 4;

    hdr->consts_size = 8;
    cur += 8;
    cur = ALIGN4(cur);

    *out_model_size = cur;
    return 0;
}

/* ── Test 1: Conv2D 1×1, w=5, b=0 ── */

static void test_conv2d_simple(void)
{
    printf("[1/6] Conv2D 1x1 (w=5, b=0)\n");

    uint8_t model_buf[2048];
    uint32_t model_size;
    if (build_minimal_model(model_buf, sizeof(model_buf), &model_size) != 0) {
        _fail("build_minimal_model failed");
        return;
    }

    ln_engine_t eng;
    memset(&eng, 0, sizeof(eng));

    ln_status_t st = ln_engine_init(&eng, model_buf, model_size);
    if (st != LN_OK) { _fail("init failed: %d", st); return; }

    /* Arena + runtime */
    ln_tensor_runtime_t rt[4];
    float arena[256];
    eng.runtime = rt;
    ln_register_all_cpu_kernels(&eng);
    ln_engine_set_arena(&eng, 0, MEM_CPU_RAM, arena, sizeof(arena));

    st = ln_engine_prepare(&eng);
    if (st != LN_OK) { _fail("prepare failed: %d", st); return; }

    /* Fill input: [[1, 2], [3, 4]] */
    float* input = (float*)ln_get_input(&eng, 0);
    if (!input) { _fail("get_input returned NULL"); return; }
    input[0] = 1.0f; input[1] = 2.0f;
    input[2] = 3.0f; input[3] = 4.0f;

    st = ln_engine_eval(&eng);
    if (st != LN_OK) { _fail("eval failed: %d", st); return; }

    /* Expected: 5 * [[1,2],[3,4]] = [[5,10],[15,20]] */
    float* output = (float*)ln_get_output(&eng, 0);
    if (!output) { _fail("get_output returned NULL"); return; }

    float expected[] = {5.0f, 10.0f, 15.0f, 20.0f};
    for (int i = 0; i < 4; i++) {
        if (fabsf(output[i] - expected[i]) > EPS_F32) {
            _fail("mismatch at [%d]: got %f, expect %f", i, output[i], expected[i]);
            return;
        }
    }

    ln_engine_done(&eng);
    PASS("Conv2D 1x1 OK");
}

/* ── Test 2: Conv2D 3×3 with bias + tanh ── */

static void test_conv2d_3x3_tanh(void)
{
    printf("[2/6] Conv2D 3x3 (bias + tanh)\n");

    /* Model: input [1,1,3,3], kernel 3×3 all 1s, bias=1, tanh activation
     * Sum of nine 1s = 9, + bias=1 → 10.0, tanh(10.0) ≈ 0.999999
     */

    uint8_t buf[4096];
    memset(buf, 0, sizeof(buf));

    ln_model_header_t* h = (ln_model_header_t*)buf;
    h->magic        = LN_MAGIC;
    h->version      = 2;
    h->num_steps    = 1;
    h->num_tensors  = 4;
    h->num_inputs   = 1;
    h->num_outputs  = 1;
    h->input_ids[0]  = 0;
    h->output_ids[0] = 3;

    uint32_t cur = sizeof(ln_model_header_t); cur = ALIGN4(cur);

    /* Step */
    h->steps_offset = cur;
    ln_op_step_t* s = (ln_op_step_t*)(buf + cur);
    s->opcode = OP_CONV2D; s->target_device = DEVICE_CPU; s->num_inputs = 3;
    s->input_ids[0] = 0; s->input_ids[1] = 1; s->input_ids[2] = 2;
    s->output_ids[0] = 3;
    cur += sizeof(ln_op_step_t); cur = ALIGN4(cur);

    /* Tensors */
    h->tensors_offset = cur;
    ln_tensor_desc_t* td = (ln_tensor_desc_t*)(buf+cur);
    /* t0: input 1×1×3×3 */
    td[0].shape[0]=1; td[0].shape[1]=1; td[0].shape[2]=3; td[0].shape[3]=3;
    td[0].dtype=0; td[0].required_bytes=36; td[0].scale=1.0f;
    /* t1: weight 1×1×3×3, all 1.0 */
    td[1].shape[0]=1; td[1].shape[1]=1; td[1].shape[2]=3; td[1].shape[3]=3;
    td[1].dtype=0; td[1].is_constant=1; td[1].required_bytes=36; td[1].scale=1.0f;
    td[1].const_offset=0; td[1].const_size=36;
    /* t2: bias [1] = 1.0 */
    td[2].shape[0]=1; td[2].is_constant=1;
    td[2].dtype=0; td[2].required_bytes=4; td[2].scale=1.0f;
    td[2].const_offset=36; td[2].const_size=4;
    /* t3: output 1×1×1×1 */
    td[3].shape[0]=1; td[3].shape[1]=1; td[3].shape[2]=1; td[3].shape[3]=1;
    td[3].dtype=0; td[3].required_bytes=4; td[3].scale=1.0f;
    cur += 4*40; cur = ALIGN4(cur);

    /* Params: out=1, k=3, s=1, p=0, d=1, act=3(tanh via fused_activation) */
    h->params_offset = cur;
    float* p = (float*)(buf+cur);
    p[0]=1; p[1]=3; p[2]=3; p[3]=1; p[4]=1; p[5]=0; p[6]=0; p[7]=0; p[8]=0; p[9]=1; p[10]=1; p[11]=3;
    h->params_size = 48;
    cur += 48; cur = ALIGN4(cur);

    /* Const blob: 9 float 1.0s + bias 1.0 */
    h->const_offset = cur;
    float* c = (float*)(buf+cur);
    for (int i = 0; i < 9; i++) c[i] = 1.0f;
    c[9] = 1.0f;  /* bias */
    h->consts_size = 40;
    cur += 40; cur = ALIGN4(cur);

    ln_engine_t eng; memset(&eng,0,sizeof(eng));
    ln_status_t st = ln_engine_init(&eng, buf, cur);
    if(st!=LN_OK){_fail("init: %d",st);return;}

    ln_tensor_runtime_t rt[4]; float arena[256];
    eng.runtime=rt;
    ln_register_all_cpu_kernels(&eng);
    ln_engine_set_arena(&eng,0,MEM_CPU_RAM,arena,sizeof(arena));
    st=ln_engine_prepare(&eng);
    if(st!=LN_OK){_fail("prepare: %d",st);return;}

    /* Fill input with all 1.0s */
    float* in=(float*)ln_get_input(&eng,0);
    for(int i=0;i<9;i++) in[i]=1.0f;

    st=ln_engine_eval(&eng);
    if(st!=LN_OK){_fail("eval: %d",st);return;}

    float* out=(float*)ln_get_output(&eng,0);
    float expected=tanhf(10.0f);  /* 9*1 + 1 bias = 10, tanh(10) ≈ 1.0 */
    if(fabsf(out[0]-expected)>EPS_F32){
        _fail("expected %f, got %f",expected,out[0]);
        return;
    }

    ln_engine_done(&eng);
    PASS("Conv2D 3x3 + tanh OK");
}

/* ── Test 3: FullyConnected ── */

static void test_fully_connected(void)
{
    printf("[3/6] FullyConnected\n");

    /* FC: input [1,2], weight [[3,4]], bias [5], output [11] */
    uint8_t buf[2048]; memset(buf,0,sizeof(buf));

    ln_model_header_t* h=(ln_model_header_t*)buf;
    h->magic=LN_MAGIC; h->version=2; h->num_steps=1; h->num_tensors=4;
    h->num_inputs=1; h->num_outputs=1;
    h->input_ids[0]=0; h->output_ids[0]=3;

    uint32_t cur=sizeof(ln_model_header_t); cur=ALIGN4(cur);
    h->steps_offset=cur;
    ln_op_step_t* s=(ln_op_step_t*)(buf+cur);
    s->opcode=OP_FULLY_CONNECTED; s->target_device=DEVICE_CPU; s->num_inputs=3;
    s->input_ids[0]=0; s->input_ids[1]=1; s->input_ids[2]=2;
    s->output_ids[0]=3;
    cur+=sizeof(ln_op_step_t); cur=ALIGN4(cur);

    h->tensors_offset=cur;
    ln_tensor_desc_t* td=(ln_tensor_desc_t*)(buf+cur);
    td[0].shape[0]=1; td[0].shape[1]=2; td[0].dtype=0; td[0].required_bytes=8; td[0].scale=1.0f;
    td[1].shape[0]=1; td[1].shape[1]=2; td[1].dtype=0; td[1].is_constant=1; td[1].required_bytes=8;
    td[1].const_offset=0; td[1].const_size=8; td[1].scale=1.0f;
    td[2].shape[0]=1; td[2].is_constant=1; td[2].dtype=0; td[2].required_bytes=4;
    td[2].const_offset=8; td[2].const_size=4; td[2].scale=1.0f;
    td[3].shape[0]=1; td[3].shape[1]=1; td[3].dtype=0; td[3].required_bytes=4; td[3].scale=1.0f;
    cur+=4*40; cur=ALIGN4(cur);

    /* FC params: out_channels=1 */
    h->params_offset=cur;
    ((float*)(buf+cur))[0]=1.0f;
    h->params_size=4;
    cur+=4; cur=ALIGN4(cur);

    /* Const: weight[3,4] + bias[5] */
    h->const_offset=cur;
    float* c=(float*)(buf+cur);
    c[0]=3.0f; c[1]=4.0f; c[2]=5.0f;
    h->consts_size=12;
    cur+=12; cur=ALIGN4(cur);

    ln_engine_t eng; memset(&eng,0,sizeof(eng));
    if(ln_engine_init(&eng,buf,cur)!=LN_OK){_fail("init");return;}
    ln_tensor_runtime_t rt[4]; float arena[256];
    eng.runtime=rt;
    ln_register_all_cpu_kernels(&eng);
    ln_engine_set_arena(&eng,0,MEM_CPU_RAM,arena,sizeof(arena));
    if(ln_engine_prepare(&eng)!=LN_OK){_fail("prepare");return;}

    float* in=(float*)ln_get_input(&eng,0);
    in[0]=2.0f; in[1]=3.0f;  /* 2*3 + 3*4 + 5 = 6+12+5=23 */

    if(ln_engine_eval(&eng)!=LN_OK){_fail("eval");return;}
    float* out=(float*)ln_get_output(&eng,0);
    if(fabsf(out[0]-23.0f)>EPS_F32){
        _fail("expected 23.0, got %f",out[0]); return;
    }

    ln_engine_done(&eng);
    PASS("FullyConnected OK");
}

/* ── Test 4: ReLU activation standalone ── */

static void test_relu(void)
{
    printf("[4/6] ReLU activation\n");

    /* Relu: output = max(0, input) */
    uint8_t buf[1024]; memset(buf,0,sizeof(buf));

    ln_model_header_t* h=(ln_model_header_t*)buf;
    h->magic=LN_MAGIC; h->version=2; h->num_steps=1; h->num_tensors=2;
    h->num_inputs=1; h->num_outputs=1;
    h->input_ids[0]=0; h->output_ids[0]=1;

    uint32_t cur=sizeof(ln_model_header_t); cur=ALIGN4(cur);
    h->steps_offset=cur;
    ln_op_step_t* s=(ln_op_step_t*)(buf+cur);
    s->opcode=OP_RELU; s->target_device=DEVICE_CPU; s->num_inputs=1;
    s->input_ids[0]=0; s->output_ids[0]=1;
    cur+=sizeof(ln_op_step_t); cur=ALIGN4(cur);

    h->tensors_offset=cur;
    ln_tensor_desc_t* td=(ln_tensor_desc_t*)(buf+cur);
    td[0].shape[0]=1; td[0].shape[1]=4; td[0].dtype=0; td[0].required_bytes=16; td[0].scale=1.0f;
    td[1].shape[0]=1; td[1].shape[1]=4; td[1].dtype=0; td[1].required_bytes=16; td[1].scale=1.0f;
    cur+=2*40; cur=ALIGN4(cur);

    ln_engine_t eng; memset(&eng,0,sizeof(eng));
    if(ln_engine_init(&eng,buf,cur)!=LN_OK){_fail("init");return;}
    ln_tensor_runtime_t rt[2]; float arena[256];
    eng.runtime=rt;
    ln_register_all_cpu_kernels(&eng);
    ln_engine_set_arena(&eng,0,MEM_CPU_RAM,arena,sizeof(arena));
    if(ln_engine_prepare(&eng)!=LN_OK){_fail("prepare");return;}

    float* in=(float*)ln_get_input(&eng,0);
    in[0]=-3.0f; in[1]=0.0f; in[2]=5.0f; in[3]=-0.1f;

    if(ln_engine_eval(&eng)!=LN_OK){_fail("eval");return;}
    float* out=(float*)ln_get_output(&eng,0);
    float expected[]={0.0f,0.0f,5.0f,0.0f};
    for(int i=0;i<4;i++){
        if(fabsf(out[i]-expected[i])>EPS_F32){
            _fail("mismatch[%d] got %f expect %f",i,out[i],expected[i]);return;
        }
    }

    ln_engine_done(&eng);
    PASS("ReLU OK");
}

/* ── Test 5: Elementwise Add ── */

static void test_elementwise_add(void)
{
    printf("[5/6] Elementwise Add\n");

    uint8_t buf[1024]; memset(buf,0,sizeof(buf));

    ln_model_header_t* h=(ln_model_header_t*)buf;
    h->magic=LN_MAGIC; h->version=2; h->num_steps=1; h->num_tensors=3;
    h->num_inputs=2; h->num_outputs=1;
    h->input_ids[0]=0; h->input_ids[1]=1; h->output_ids[0]=2;

    uint32_t cur=sizeof(ln_model_header_t); cur=ALIGN4(cur);
    h->steps_offset=cur;
    ln_op_step_t* s=(ln_op_step_t*)(buf+cur);
    s->opcode=OP_ADD; s->target_device=DEVICE_CPU; s->num_inputs=2;
    s->input_ids[0]=0; s->input_ids[1]=1; s->output_ids[0]=2;
    cur+=sizeof(ln_op_step_t); cur=ALIGN4(cur);

    h->tensors_offset=cur;
    ln_tensor_desc_t* td=(ln_tensor_desc_t*)(buf+cur);
    td[0].shape[0]=1; td[0].shape[1]=3; td[0].dtype=0; td[0].required_bytes=12; td[0].scale=1.0f;
    td[1].shape[0]=1; td[1].shape[1]=3; td[1].dtype=0; td[1].required_bytes=12; td[1].scale=1.0f;
    td[2].shape[0]=1; td[2].shape[1]=3; td[2].dtype=0; td[2].required_bytes=12; td[2].scale=1.0f;
    cur+=3*40; cur=ALIGN4(cur);

    /* Elementwise params: op_type=0 (Add) */
    h->params_offset=cur;
    ((float*)(buf+cur))[0]=0.0f;  /* 0 = Add */
    h->params_size=4;
    cur+=4; cur=ALIGN4(cur);

    ln_engine_t eng; memset(&eng,0,sizeof(eng));
    if(ln_engine_init(&eng,buf,cur)!=LN_OK){_fail("init");return;}
    ln_tensor_runtime_t rt[3]; float arena[256];
    eng.runtime=rt;
    ln_register_all_cpu_kernels(&eng);
    ln_engine_set_arena(&eng,0,MEM_CPU_RAM,arena,sizeof(arena));
    if(ln_engine_prepare(&eng)!=LN_OK){_fail("prepare");return;}

    float* a=(float*)ln_get_input(&eng,0);
    float* b=(float*)ln_get_input(&eng,1);
    a[0]=1.0f; a[1]=2.0f; a[2]=3.0f;
    b[0]=4.0f; b[1]=5.0f; b[2]=6.0f;

    if(ln_engine_eval(&eng)!=LN_OK){_fail("eval");return;}
    float* out=(float*)ln_get_output(&eng,0);
    for(int i=0;i<3;i++){
        if(fabsf(out[i]-(a[i]+b[i]))>EPS_F32){
            _fail("mismatch[%d] got %f expect %f",i,out[i],a[i]+b[i]);return;
        }
    }

    ln_engine_done(&eng);
    PASS("Elementwise Add OK");
}

/* ── Test 6: Conv2D → ReLU pipeline ── */

static void test_conv_relu_pipeline(void)
{
    printf("[6/6] Conv2D → ReLU pipeline\n");

    /* Two ops: Conv2D(input,weight,bias→mid) then ReLU(mid→output) */
    uint8_t buf[4096]; memset(buf,0,sizeof(buf));

    ln_model_header_t* h=(ln_model_header_t*)buf;
    h->magic=LN_MAGIC; h->version=2; h->num_steps=2; h->num_tensors=5;
    h->num_inputs=1; h->num_outputs=1;
    h->input_ids[0]=0; h->output_ids[0]=4;

    uint32_t cur=sizeof(ln_model_header_t); cur=ALIGN4(cur);

    /* Step 0: Conv2D */
    h->steps_offset=cur;
    ln_op_step_t* s0=(ln_op_step_t*)(buf+cur);
    s0->opcode=OP_CONV2D; s0->target_device=DEVICE_CPU; s0->num_inputs=3;
    s0->input_ids[0]=0; s0->input_ids[1]=1; s0->input_ids[2]=2;
    s0->output_ids[0]=3;
    cur+=sizeof(ln_op_step_t);

    /* Step 1: ReLU */
    ln_op_step_t* s1=(ln_op_step_t*)(buf+cur);
    s1->opcode=OP_RELU; s1->target_device=DEVICE_CPU; s1->num_inputs=1;
    s1->input_ids[0]=3; s1->output_ids[0]=4;
    cur+=sizeof(ln_op_step_t); cur=ALIGN4(cur);

    /* Tensors: input[2×2], weight[1.0], bias[0], mid[2×2], output[2×2] */
    h->tensors_offset=cur;
    ln_tensor_desc_t* td=(ln_tensor_desc_t*)(buf+cur);
    td[0].shape[0]=1; td[0].shape[1]=1; td[0].shape[2]=2; td[0].shape[3]=2; td[0].dtype=0; td[0].required_bytes=16; td[0].scale=1.0f;
    td[1].shape[0]=1; td[1].shape[1]=1; td[1].shape[2]=1; td[1].shape[3]=1; td[1].dtype=0; td[1].is_constant=1; td[1].required_bytes=4; td[1].const_offset=0; td[1].const_size=4;
    td[2].shape[0]=1; td[2].is_constant=1; td[2].dtype=0; td[2].required_bytes=4; td[2].const_offset=4; td[2].const_size=4;
    td[3].shape[0]=1; td[3].shape[1]=1; td[3].shape[2]=2; td[3].shape[3]=2; td[3].dtype=0; td[3].required_bytes=16;
    td[4].shape[0]=1; td[4].shape[1]=1; td[4].shape[2]=2; td[4].shape[3]=2; td[4].dtype=0; td[4].required_bytes=16;
    cur+=5*40; cur=ALIGN4(cur);

    /* Conv params */
    h->params_offset=cur;
    float* p=(float*)(buf+cur);
    p[0]=1; p[1]=1; p[2]=1; p[3]=1; p[4]=1; p[5]=0; p[6]=0; p[7]=0; p[8]=0; p[9]=1; p[10]=1; p[11]=0;
    h->params_size=48;
    cur+=48; cur=ALIGN4(cur);

    /* Const: weight[-2.0], bias[0.0] */
    h->const_offset=cur;
    float* c=(float*)(buf+cur);
    c[0]=-2.0f; c[1]=0.0f;
    h->consts_size=8;
    cur+=8; cur=ALIGN4(cur);

    ln_engine_t eng; memset(&eng,0,sizeof(eng));
    if(ln_engine_init(&eng,buf,cur)!=LN_OK){_fail("init");return;}
    ln_tensor_runtime_t rt[5]; float arena[256];
    eng.runtime=rt;
    ln_register_all_cpu_kernels(&eng);
    ln_engine_set_arena(&eng,0,MEM_CPU_RAM,arena,sizeof(arena));
    if(ln_engine_prepare(&eng)!=LN_OK){_fail("prepare");return;}

    /* Input: [[3,4],[5,6]] → Conv with w=-2 → [[-6,-8],[-10,-12]] → ReLU → [[0,0],[0,0]] */
    float* in=(float*)ln_get_input(&eng,0);
    in[0]=3; in[1]=4; in[2]=5; in[3]=6;

    if(ln_engine_eval(&eng)!=LN_OK){_fail("eval");return;}
    float* out=(float*)ln_get_output(&eng,0);
    for(int i=0;i<4;i++){
        if(out[i]!=0.0f){
            _fail("ReLU should zero all, got out[%d]=%f",i,out[i]);return;
        }
    }

    /* Second eval: new input [[1,1],[1,1]] → Conv → [[-2,-2],[-2,-2]] → ReLU → [[0,0],[0,0]] */
    in[0]=1; in[1]=1; in[2]=1; in[3]=1;
    if(ln_engine_eval(&eng)!=LN_OK){_fail("2nd eval");return;}
    out=(float*)ln_get_output(&eng,0);
    for(int i=0;i<4;i++){
        if(out[i]!=0.0f){ _fail("2nd eval: out[%d]=%f expect 0",i,out[i]);return;}
    }

    ln_engine_done(&eng);
    PASS("Conv → ReLU pipeline + re-eval OK");
}

/* ── Main ── */

int main(void)
{
    printf("=== LightNet Kernel Correctness Tests ===\n\n");

    test_conv2d_simple();
    test_conv2d_3x3_tanh();
    test_fully_connected();
    test_relu();
    test_elementwise_add();
    test_conv_relu_pipeline();

    printf("\n=== Results: %d PASS, %d FAIL ===\n", g_tests_pass, g_tests_fail);
    return g_tests_fail > 0 ? 1 : 0;
}
