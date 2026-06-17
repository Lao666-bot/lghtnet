/**
 * ln_pass.c — LightNet Pass 优化框架实现
 *
 * 仿 TVM Relay Pass 基础设施。
 * 支持内置 Pass 和自定义 Pass 注册与执行。
 */

#include "ln_pass.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

/* 前向声明：ln_graph_add_const（在 ln_graph.c 中定义）*/
extern int ln_graph_add_const(LnIRGraph* g, const void* data, size_t size);

/* NPU 编译器框架（Pass: compile_npu_blobs） */
#include "ln_compiler_npu.h"

/* =========================================================
 * Pass 注册表（全局，进程内唯一）
 * ========================================================= */

#define MAX_REGISTERED_PASSES 64

static ln_pass_desc_t g_pass_registry[MAX_REGISTERED_PASSES];
static int g_num_registered_passes = 0;

/* =========================================================
 * Pass 注册 / 查找
 * ========================================================= */

void ln_pass_register(const char* name,
                     const char* description,
                     ln_pass_func_t func,
                     uint8_t required,
                     uint8_t is_custom,
                     uint8_t is_implemented)
{
    if (!name || !func) return;
    if (g_num_registered_passes >= MAX_REGISTERED_PASSES) return;

    /* 检查是否已注册（避免重复） */
    for (int i = 0; i < g_num_registered_passes; i++) {
        if (strcmp(g_pass_registry[i].name, name) == 0) {
            /* 已存在，覆盖 */
            g_pass_registry[i].func = func;
            g_pass_registry[i].description[0] = '\0';
            if (description)
                strncpy(g_pass_registry[i].description, description, 63);
            g_pass_registry[i].required = required;
            g_pass_registry[i].is_custom = is_custom;
            g_pass_registry[i].is_implemented = is_implemented;  /* 新增 */
            return;
        }
    }

    /* 新注册 */
    ln_pass_desc_t* d = &g_pass_registry[g_num_registered_passes];
    strncpy(d->name, name, 31);
    d->name[31] = '\0';
    if (description)
        strncpy(d->description, description, 63);
    d->description[63] = '\0';
    d->func = func;
    d->required = required;
    d->is_custom = is_custom;
    d->is_implemented = is_implemented;  /* 新增 */

    g_num_registered_passes++;
}

const ln_pass_desc_t* ln_pass_lookup(const char* name)
{
    if (!name) return NULL;
    for (int i = 0; i < g_num_registered_passes; i++) {
        if (strcmp(g_pass_registry[i].name, name) == 0)
            return &g_pass_registry[i];
    }
    return NULL;
}

void ln_pass_list_all(void)
{
    printf("=== Registered Passes (%d) ===\n", g_num_registered_passes);
    for (int i = 0; i < g_num_registered_passes; i++) {
        const ln_pass_desc_t* d = &g_pass_registry[i];
        printf("  [%s] %s %s\n",
               d->is_custom ? "custom" : "builtin",
               d->name,
               d->is_implemented ? "" : "(WIP)");
        if (d->description[0])
            printf("    -> %s\n", d->description);
        if (!d->is_implemented) {
            printf("    WARNING: This pass is not fully implemented yet!\n");
        }
    }
}

/* =========================================================
 * 内置 Pass 注册（在 ln_pass_init 中调用）
 * ========================================================= */

static void ln_pass_register_builtins(void)
{
    /* is_implemented: 0=WIP, 1=已实现 */
    ln_pass_register("fold_constants",
                     "Fold constant subgraphs into constants (elementwise only, no actual eval yet)",
                     ln_pass_fold_constants, 0, 0, 0);  /* WIP */
    ln_pass_register("fuse_conv_bn",
                     "Fuse Conv2D + BatchNorm into single Conv2D (params merged)",
                     ln_pass_fuse_conv_bn, 0, 0, 1);  /* 已实现 */
    ln_pass_register("eliminate_dead_code",
                     "Remove nodes not reachable from outputs + compact node array",
                     ln_pass_eliminate_dead_code, 0, 0, 1);  /* 已实现 */
    ln_pass_register("propagate_quantization",
                     "Propagate quantization params through graph (calibration-only)",
                     ln_pass_propagate_quantization, 0, 0, 0);  /* WIP */
    ln_pass_register("reorder_nodes",
                     "Re-run topological sort for memory locality",
                     ln_pass_reorder_nodes, 0, 0, 1);  /* 已实现 */
    ln_pass_register("assign_devices",
                     "Assign target_device + mem_space via DTS, insert OP_MEMCOPY at boundaries",
                     ln_pass_assign_devices, 0, 0, 1);  /* 已实现 */
    ln_pass_register("memory_reuse",
                     "Per-arena liveness + best-fit allocation (TF Lite planner)",
                     ln_pass_memory_reuse, 0, 0, 1);  /* 已实现 */
    ln_pass_register("compile_npu_blobs",
                     "Extract NPU subgraphs, call vendor compiler, replace with OP_NPU_DELEGATE",
                     ln_pass_compile_npu_blobs, 0, 0, 1);  /* 已实现 */
}

void ln_pass_init(void)
{
    g_num_registered_passes = 0;
    ln_pass_register_builtins();
}

void ln_pass_cleanup(void)
{
    g_num_registered_passes = 0;
}

/* =========================================================
 * Pass 调度表
 * ========================================================= */

void ln_pass_schedule_default(ln_pass_schedule_t* sched)
{
    if (!sched) return;
    sched->num_passes = 0;
    /* 默认优化流水线：
     *   跳过 WIP Pass（is_implemented == 0）
     *   常量折叠 → Conv+BN融合 → 死代码消除 → 量化传播 */
    const char* all_passes[] = {
        "fold_constants",
        "fuse_conv_bn",
        "eliminate_dead_code",
        "propagate_quantization",
        "reorder_nodes",
        "assign_devices",
        "compile_npu_blobs",
        "memory_reuse"
    };
    int n = sizeof(all_passes) / sizeof(all_passes[0]);
    for (int i = 0; i < n; i++) {
        const ln_pass_desc_t* d = ln_pass_lookup(all_passes[i]);
        if (d && d->is_implemented) {
            ln_pass_schedule_append(sched, all_passes[i]);
        } else if (d && !d->is_implemented) {
            fprintf(stderr, "WARNING: Skip WIP pass '%s'\n", all_passes[i]);
        }
    }
}

ln_status_t ln_pass_schedule_append(ln_pass_schedule_t* sched, const char* pass_name)
{
    if (!sched || !pass_name) return LN_ERR_NULL_PTR;
    if (sched->num_passes >= 32) return LN_ERR_RANGE;
    /* 检查 Pass 是否已注册 */
    if (!ln_pass_lookup(pass_name)) return LN_ERR_NOT_FOUND;
    sched->pass_names[sched->num_passes] = pass_name;  /* 调用者需保证字符串常量化 */
    sched->num_passes++;
    return LN_OK;
}

ln_status_t ln_pass_schedule_insert(ln_pass_schedule_t* sched, int index, const char* pass_name)
{
    if (!sched || !pass_name) return LN_ERR_NULL_PTR;
    if (index < 0 || index > sched->num_passes) return LN_ERR_RANGE;
    if (sched->num_passes >= 32) return LN_ERR_RANGE;
    if (!ln_pass_lookup(pass_name)) return LN_ERR_NOT_FOUND;

    /* 向后移动 */
    for (int i = sched->num_passes; i > index; i--) {
        sched->pass_names[i] = sched->pass_names[i - 1];
    }
    sched->pass_names[index] = pass_name;
    sched->num_passes++;
    return LN_OK;
}

ln_status_t ln_pass_schedule_remove(ln_pass_schedule_t* sched, const char* pass_name)
{
    if (!sched || !pass_name) return LN_ERR_NULL_PTR;
    for (int i = 0; i < sched->num_passes; i++) {
        if (strcmp(sched->pass_names[i], pass_name) == 0) {
            /* 向前移动 */
            for (int j = i; j < sched->num_passes - 1; j++) {
                sched->pass_names[j] = sched->pass_names[j + 1];
            }
            sched->num_passes--;
            return LN_OK;
        }
    }
    return LN_ERR_NOT_FOUND;  /* 未找到 */
}

/* =========================================================
 * Pass 执行引擎
 * ========================================================= */

ln_status_t ln_run_pass(LnIRGraph* g, const char* pass_name)
{
    if (!g || !pass_name) return LN_ERR_NULL_PTR;

    const ln_pass_desc_t* desc = ln_pass_lookup(pass_name);
    if (!desc) {
        fprintf(stderr, "Pass '%s' not found\n", pass_name);
        return LN_ERR_NOT_FOUND;
    }

    printf("[Pass] Running: %s\n", pass_name);
    ln_status_t ret = desc->func(g, NULL);
    if (ret != LN_OK) {
        fprintf(stderr, "Pass '%s' failed (ret=%d)\n", pass_name, ret);
    }
    return ret;
}

ln_status_t ln_run_passes(LnIRGraph* g, const ln_pass_schedule_t* sched)
{
    if (!g || !sched) return LN_ERR_NULL_PTR;

    for (int i = 0; i < sched->num_passes; i++) {
        const char* pass_name = sched->pass_names[i];
        ln_status_t ret = ln_run_pass(g, pass_name);
        if (ret != LN_OK) {
            /* 检查是否是 required pass */
            const ln_pass_desc_t* desc = ln_pass_lookup(pass_name);
            if (desc && desc->required) {
                fprintf(stderr, "Required pass '%s' failed, aborting\n", pass_name);
                return LN_ERR_PASS_FAILED;
            }
            /* 非 required：继续 */
            fprintf(stderr, "Pass '%s' failed, continuing...\n", pass_name);
        }
    }
    return LN_OK;
}

/* =========================================================
 * 7. 图修改辅助 API 实现
 * ========================================================= */
/* ln_graph_replace_node() is defined in ln_graph.c */

int ln_graph_append_node(LnIRGraph* g, const char* name,
                         ln_opcode_t opcode, const char* custom_name,
                         int num_inputs, int* input_tids,
                         int num_outputs, int* output_tids,
                         const void* params, size_t params_size)
{
    if (!g || !name) return -1;
    if (g->num_nodes >= g->max_nodes) return -1;

    int nid = g->num_nodes;
    LnIRNode* n = &g->nodes[nid];

    memset(n, 0, sizeof(LnIRNode));
    strncpy(n->name, name, 31);
    n->name[31] = '\0';
    n->op = opcode;
    n->id = nid;
    n->target_device = 0;
    n->npu_blob_idx = LN_NPU_BLOB_NONE;
    if (custom_name) {
        strncpy(n->custom_name, custom_name, 31);
        n->custom_name[31] = '\0';
    }
    n->num_inputs = (num_inputs > LN_MAX_OP_INPUTS) ? LN_MAX_OP_INPUTS : num_inputs;
    for (int i = 0; i < n->num_inputs; i++)
        n->input_ids[i] = input_tids[i];
    n->num_outputs = (num_outputs > LN_MAX_OP_OUTPUTS) ? LN_MAX_OP_OUTPUTS : num_outputs;
    for (int i = 0; i < n->num_outputs; i++)
        n->output_ids[i] = output_tids[i];
    if (params && params_size > 0) {
        /* 实际应 malloc 或指向常量区，这里简化 */
        n->params = (void*)params;
        n->params_size = params_size;
    }

    g->num_nodes++;
    return nid;
}

/* =========================================================
 * 内置 Pass 实现
 * ========================================================= */

/* ---------- 工具：判断 tensor 是否为常量 ---------- */
static int is_constant_tensor(const LnIRGraph* g, int tid)
{
    if (tid < 0 || tid >= g->num_tensors) return 0;
    return g->tensors[tid].is_constant;
}

/* ---------- Pass 1：常量折叠 ---------- */
ln_status_t ln_pass_fold_constants(LnIRGraph* g, void* opts)
{
    (void)opts;
    if (!g) return LN_ERR_NULL_PTR;
    int folded = 0;

    for (int i = 0; i < g->num_nodes; i++) {
        LnIRNode* n = &g->nodes[i];
        if (n->op == OP_NOP) continue;

        /* 检查是否所有输入都是常量 */
        int all_const = 1;
        for (int j = 0; j < n->num_inputs; j++) {
            if (n->input_ids[j] >= 0 && !is_constant_tensor(g, n->input_ids[j])) {
                all_const = 0; break;
            }
        }
        if (!all_const) continue;

        /* 对可折叠算子，将输出 tensor 标记为常量 */
        if (n->op == OP_RELU || n->op == OP_TANH ||
            n->op == OP_SIGMOID || n->op == OP_CLIP) {
            /* 逐元素激活函数：输出形状同输入，可直接标记为常量 */
            for (int j = 0; j < n->num_outputs; j++) {
                int tid = n->output_ids[j];
                if (tid >= 0) g->tensors[tid].is_constant = 1;
            }
            folded++;
        }
        /* 逐元素二元运算常量折叠（Add/Mul） */
        else if(n->op== OP_ADD || n->op == OP_MUL) {
            if(n->num_inputs<2) continue;
            int a_tid = n->input_ids[0];
            int b_tid = n->input_ids[1];
            if(a_tid<0 || b_tid<0) continue;

            LnIRTensor* a_t = &g->tensors[a_tid];
            LnIRTensor* b_t = &g->tensors[b_tid];
            if(!a_t->is_constant || !b_t->is_constant) continue;
            if(a_t->dtype != LN_DTYPE_FLOAT32 || b_t->dtype != LN_DTYPE_FLOAT32) continue;
            if(a_t->const_offset + a_t->const_size > g->const_blob_size) continue;
            if(b_t->const_offset + b_t->const_size > g->const_blob_size) continue;
            //读取指针
            const float* a_data=(const float*)(g->const_blob + a_t->const_offset);
            const float* b_data=(const float*)(g->const_blob + b_t->const_offset);
            int a_nelem=(int)a_t->const_size / sizeof(float);
            int b_nelem=(int)b_t->const_size / sizeof(float);

            int out_tid = n->output_ids[0];
            if(out_tid<0) continue;
            LnIRTensor* out_t = &g->tensors[out_tid];
            int out_nelem=(int)(out_t->required_bytes / sizeof(float));
            if(a_nelem != out_nelem || b_nelem != out_nelem) continue;
            //创建缓冲区
            float* result_data=(float*)malloc((size_t)out_nelem * sizeof(float));
            if(!result_data) continue;
            //逐元素计算
            for(int idx=0; idx<out_nelem; idx++){
                float a_val = (a_nelem==1)? a_data[0] : a_data[idx%a_nelem];
                float b_val = (b_nelem==1)? b_data[0] : b_data[idx%b_nelem];
                if(n->op == OP_ADD) result_data[idx] = a_val + b_val;
                else if(n->op == OP_MUL) result_data[idx] = a_val * b_val;
            }
            //写入const_blob
            int new_off = ln_graph_add_const(g, result_data, (size_t)out_nelem * sizeof(float));
            if(new_off < 0) {
                free(result_data);
                continue;
            }
            //更新输出 tensor 属性
            out_t->is_constant = 1;
            out_t->const_offset = (uint32_t)new_off;
            out_t->const_size = (uint32_t)(out_nelem * sizeof(float));
            free(result_data);  /* 已复制到 const_blob，可以释放临时缓冲区 */
        }

    } /* end for each node */

    if (folded) printf("  [fold_constants] Marked %d nodes' outputs as constant\n", folded);
    return LN_OK;
}

/* ---------- Pass 2：Conv + BatchNorm 融合（参数级） ----------
 *
 * BN 公式：y = gamma * (x - mean) / sqrt(var + eps) + beta
 *
 * 代入 Conv 输出 x：
 *   y = gamma * (W*z + b - mean) / sqrt(var+eps) + beta
 *     = (gamma * W / sqrt(var+eps)) * z
 *       + (gamma * (b - mean) / sqrt(var+eps) + beta)
 *
 * 融合后：
 *   new_W = W * gamma / sqrt(var + eps)
 *   new_b = (b - mean) * gamma / sqrt(var + eps) + beta
 *
 * 限制：
 *   - 仅处理 FLOAT32 数据
 *   - BN 的 gamma/beta/mean/var 必须作为 const tensor 存在
 *   - Conv 的 weight/bias 必须作为 const tensor 存在
 */
ln_status_t ln_pass_fuse_conv_bn(LnIRGraph* g, void* opts)
{
    (void)opts;
    if (!g) return LN_ERR_NULL_PTR;
    int fused = 0;

    for (int i = 0; i < g->num_nodes; i++) {
        LnIRNode* conv = &g->nodes[i];
        if (conv->op != OP_CONV2D) continue;

        /* Conv 必须有 weight（input[1]）和可选的 bias（input[2]） */
        int w_tid = (conv->num_inputs >= 2) ? conv->input_ids[1] : -1;
        int b_tid = (conv->num_inputs >= 3) ? conv->input_ids[2] : -1;
        if (w_tid < 0) continue;

        LnIRTensor* w_t = &g->tensors[w_tid];
        LnIRTensor* b_t = (b_tid >= 0) ? &g->tensors[b_tid] : NULL;
        if (!w_t->is_constant) continue;

        /* 搜索紧跟 Conv 输出的 BatchNorm */
        for (int j = 0; j < g->num_nodes; j++) {
            if (j == i) continue;
            LnIRNode* bn = &g->nodes[j];
            if (bn->op != OP_BATCHNORM) continue;
            if (bn->num_inputs < 5) continue;
            if (bn->input_ids[0] != conv->output_ids[0]) continue;

            /* BN 参数 tensor：gamma(1), beta(2), mean(3), var(4) */
            int g_tid = bn->input_ids[1];
            int be_tid = bn->input_ids[2];
            int m_tid = bn->input_ids[3];
            int v_tid = bn->input_ids[4];

            LnIRTensor* gamma_t = &g->tensors[g_tid];
            LnIRTensor* beta_t  = &g->tensors[be_tid];
            LnIRTensor* mean_t  = &g->tensors[m_tid];
            LnIRTensor* var_t   = &g->tensors[v_tid];

            if (!gamma_t->is_constant || !beta_t->is_constant ||
                !mean_t->is_constant || !var_t->is_constant)
                break;

            /* 检查 dtype 均为 FLOAT32 */
            if (w_t->dtype != LN_DTYPE_FLOAT32 ||
                gamma_t->dtype != LN_DTYPE_FLOAT32)
                break;

            /* 检查 const_blob 有效性 */
            if (!g->const_blob) break;
            if (w_t->const_offset + w_t->const_size > g->const_blob_size) break;
            if (gamma_t->const_offset + gamma_t->const_size > g->const_blob_size) break;

            /* ======== 读取原始数据 ======== */
            const float* weight = (const float*)(g->const_blob + w_t->const_offset);
            const float* bias   = (b_t && b_t->is_constant)
                                  ? (const float*)(g->const_blob + b_t->const_offset) : NULL;
            const float* gamma  = (const float*)(g->const_blob + gamma_t->const_offset);
            const float* beta   = (const float*)(g->const_blob + beta_t->const_offset);
            const float* mean   = (const float*)(g->const_blob + mean_t->const_offset);
            const float* var    = (const float*)(g->const_blob + var_t->const_offset);

            int C = (int)(gamma_t->const_size / sizeof(float));  /* 通道数 */
            int weight_nfloats = (int)(w_t->const_size / sizeof(float));
            int bias_nfloats   = bias ? (int)(b_t->const_size / sizeof(float)) : C;

            /* ======== 分配融合缓冲区 ======== */
            float* fused_w = (float*)malloc((size_t)weight_nfloats * sizeof(float));
            float* fused_b = (float*)malloc((size_t)bias_nfloats * sizeof(float));
            if (!fused_w || !fused_b) {
                free(fused_w); free(fused_b); break;
            }

            /* ======== 计算融合参数 ======== */
            const float eps = 1e-5f;
            int per_channel = weight_nfloats / C;  /* 每个通道的权重元素数 */

            for (int c = 0; c < C; c++) {
                float scale = gamma[c] / sqrtf(var[c] + eps);
                float offset = beta[c] - mean[c] * scale;

                /* 融合权重 */
                for (int k = 0; k < per_channel; k++) {
                    int idx = c * per_channel + k;
                    fused_w[idx] = weight[idx] * scale;
                }

                /* 融合偏置 */
                float old_b = (bias && c < bias_nfloats) ? bias[c] : 0.0f;
                fused_b[c] = old_b * scale + offset;
            }

            /* ======== 写入 const_blob ======== */
            int new_w_off = ln_graph_add_const(g, fused_w,
                                               (size_t)weight_nfloats * sizeof(float));
            int new_b_off = ln_graph_add_const(g, fused_b,
                                               (size_t)bias_nfloats * sizeof(float));
            free(fused_w);
            free(fused_b);

            if (new_w_off < 0 || new_b_off < 0) break;

            /* ======== 创建新的 const tensor 并更新 Conv 引用 ======== */
            int new_w_tid = ln_graph_add_tensor(g, "fused_weight",
                                                LN_DTYPE_FLOAT32,
                                                w_t->shape, LN_MAX_DIMS, 1);
            int new_b_tid = ln_graph_add_tensor(g, "fused_bias",
                                                LN_DTYPE_FLOAT32,
                                                b_t ? b_t->shape : (int32_t[]){C}, 1, 1);
            g->tensors[new_w_tid].const_offset = (uint32_t)new_w_off;
            g->tensors[new_w_tid].const_size   = (uint32_t)(weight_nfloats * sizeof(float));
            g->tensors[new_b_tid].const_offset = (uint32_t)new_b_off;
            g->tensors[new_b_tid].const_size   = (uint32_t)(bias_nfloats * sizeof(float));

            conv->input_ids[1] = new_w_tid;
            conv->input_ids[2] = new_b_tid;

            /* ======== 结构融合：将所有引用 BN 输出的边改为引用 Conv 输出 ======== */
            if (bn->num_outputs > 0 && bn->output_ids[0] >= 0) {
                int bn_out = bn->output_ids[0];
                int conv_out = conv->output_ids[0];
                for (int k = 0; k < g->num_nodes; k++) {
                    if (k == j) continue;
                    for (int l = 0; l < g->nodes[k].num_inputs; l++) {
                        if (g->nodes[k].input_ids[l] == bn_out)
                            g->nodes[k].input_ids[l] = conv_out;
                    }
                }
            }

            /* 标记 BN 为 dead */
            bn->op = OP_NOP;
            bn->output_ids[0] = -1;
            fused++;
            break;  /* 每个 Conv 最多融合一个 BN */
        }
    }

    if (fused) printf("  [fuse_conv_bn] Fused %d Conv+BN pairs (params merged)\n", fused);
    return LN_OK;
}

/* ---------- Pass 3：死代码消除（含节点数组压缩） ----------
 *
 * 两阶段：
 *   Phase 1 — BFS 标记：从图输出反向遍历，标记所有活节点
 *   Phase 2 — 压缩：将非 NOP 的活节点紧凑排列，更新 node->id 和 node->next
 *
 * 注：节点引用的 tensor ID 不变（tensor ID 是全局唯一的），
 *     因此压缩后不需要更新 input_ids/output_ids。
 */
ln_status_t ln_pass_eliminate_dead_code(LnIRGraph* g, void* opts)
{
    (void)opts;
    if (!g) return LN_ERR_NULL_PTR;

    /* ====== Phase 1: BFS 标记活节点 ====== */

    uint8_t* live = (uint8_t*)calloc((size_t)g->num_nodes, 1);
    if (!live) return LN_ERR_OOM;

    /* 初始：标记所有产生图输出 tensor 的节点为活 */
    for (int i = 0; i < g->num_graph_outputs; i++) {
        int tid = g->graph_out_ids[i];
        for (int j = 0; j < g->num_nodes; j++) {
            if (g->nodes[j].op == OP_NOP) continue;
            for (int k = 0; k < g->nodes[j].num_outputs; k++) {
                if (g->nodes[j].output_ids[k] == tid) {
                    live[j] = 1;
                    break;
                }
            }
        }
    }

    /* BFS 队列 */
    int* queue = (int*)malloc(sizeof(int) * g->num_nodes);
    if (!queue) { free(live); return LN_ERR_OOM; }
    int qh = 0, qt = 0;
    for (int i = 0; i < g->num_nodes; i++)
        if (live[i]) queue[qt++] = i;

    while (qh < qt) {
        int nid = queue[qh++];
        LnIRNode* n = &g->nodes[nid];
        for (int i = 0; i < n->num_inputs; i++) {
            int tid = n->input_ids[i];
            if (tid < 0) continue;
            /* 找生产该 tensor 的节点 */
            for (int j = 0; j < g->num_nodes; j++) {
                if (j == nid) continue;
                if (g->nodes[j].op == OP_NOP) continue;
                for (int k = 0; k < g->nodes[j].num_outputs; k++) {
                    if (g->nodes[j].output_ids[k] == tid && !live[j]) {
                        live[j] = 1;
                        queue[qt++] = j;
                        break;
                    }
                }
            }
        }
    }
    free(queue);

    /* 标记死节点 */
    int removed = 0;
    for (int i = 0; i < g->num_nodes; i++) {
        if (!live[i] && g->nodes[i].op != OP_NOP) {
            g->nodes[i].op = OP_NOP;
            removed++;
        }
    }

    /* ====== Phase 2: 节点数组压缩 ======
     * 压缩所有 OP_NOP 节点（无论是 DCE 自身标记还是之前 Pass 留下的） */

    int old_count = g->num_nodes;

    /* 统计所有 NOP 节点 */
    int nop_count = 0;
    for (int i = 0; i < g->num_nodes; i++) {
        if (g->nodes[i].op == OP_NOP) nop_count++;
    }

    if (nop_count > 0) {
        /* 构建 old_idx → new_idx 映射 */
        int* new_idx = (int*)malloc(sizeof(int) * g->num_nodes);
        if (!new_idx) { free(live); return LN_ERR_OOM; }
        int compact_cnt = 0;
        for (int i = 0; i < g->num_nodes; i++) {
            if (g->nodes[i].op != OP_NOP) {
                new_idx[i] = compact_cnt++;
            } else {
                new_idx[i] = -1;
            }
        }

        if (compact_cnt < g->num_nodes) {
            LnIRNode* compacted = (LnIRNode*)malloc(sizeof(LnIRNode) * (size_t)compact_cnt);
            if (compacted) {
                for (int i = 0; i < g->num_nodes; i++) {
                    if (new_idx[i] >= 0) {
                        compacted[new_idx[i]] = g->nodes[i];
                        compacted[new_idx[i]].id = new_idx[i];
                    }
                }
                memcpy(g->nodes, compacted, sizeof(LnIRNode) * (size_t)compact_cnt);
                /* 重建 next 链表 */
                for (int i = 0; i < compact_cnt; i++) {
                    g->nodes[i].next = (i + 1 < compact_cnt) ? &g->nodes[i + 1] : NULL;
                }
                g->num_nodes = compact_cnt;
                free(compacted);
            }
        }
        free(new_idx);
    }

    free(live);

    if (removed || nop_count) printf("  [DCE] %d dead + compaction: %d → %d nodes\n",
                        removed, old_count, g->num_nodes);
    return LN_OK;
}

/* ---------- Pass 4：量化传播 ---------- */
ln_status_t ln_pass_propagate_quantization(LnIRGraph* g, void* opts)
{
    (void)opts;
    if (!g) return LN_ERR_NULL_PTR;

    /* 按拓扑序传播量化参数 */
    /* 简化：仅对 Conv2D/FC 节点标记需要量化 */
    int propagated = 0;
    for (int i = 0; i < g->num_nodes; i++) {
        LnIRNode* n = &g->nodes[i];
        if (n->op == OP_NOP) continue;

        if (n->op == OP_CONV2D || n->op == OP_FULLY_CONNECTED) {
            /* 检查输入 tensor 是否已量化 */
            for (int j = 0; j < n->num_inputs; j++) {
                int tid = n->input_ids[j];
                if (tid < 0) continue;
                LnIRTensor* t = &g->tensors[tid];
                if (t->scale == 1.0f && t->zero_point == 0) {
                    /* 建议量化 */
                    t->scale = 0.0f; /* 标记待校准 */
                    propagated++;
                }
            }
        }
    }

    if (propagated) printf("  [quant] Marked %d tensors for calibration\n", propagated);
    return LN_OK;
}

/* ---------- Pass 5：节点重排序 ---------- */
ln_status_t ln_pass_reorder_nodes(LnIRGraph* g, void* opts)
{
    (void)opts;
    if (!g || g->num_nodes <= 1) return LN_OK;

    /* 调用拓扑排序（确保执行顺序正确）*/
    ln_status_t ret = ln_graph_topo_sort(g);
    if (ret != LN_OK) {
        fprintf(stderr, "  [reorder] Topological sort failed\n");
        return ret;
    }

    printf("  [reorder] Topological sort done (%d nodes)\n", g->num_nodes);
    return LN_OK;
}

/* ---------- Pass 8：NPU 子图编译 ---------- */
ln_status_t ln_pass_compile_npu_blobs(LnIRGraph* g, void* opts)
{
    (void)opts;
    if (!g) return LN_ERR_NULL_PTR;

    /* 1. 从 DTS 宏构建 DTS 节点，传递给编译器框架 */
    /*    若未定义，使用默认值（arm,ethos-u55 是最常见的 NPU 目标） */
#ifndef LN_DTS_NPU_V1_COMPAT
#define LN_DTS_NPU_V1_COMPAT  "arm,ethos-u55"
#endif
#ifndef LN_DTS_NPU_V1_ALIGN
#define LN_DTS_NPU_V1_ALIGN   64
#endif
#ifndef LN_DTS_NPU_V1_SIZE
#define LN_DTS_NPU_V1_SIZE    (512u * 1024u)
#endif
    {
        ln_dts_node_t node;
        memset(&node, 0, sizeof(node));
        strncpy(node.compatible, LN_DTS_NPU_V1_COMPAT, LN_DTS_COMPAT_MAX - 1);
        node.alignment   = LN_DTS_NPU_V1_ALIGN;
        node.mem_size   = LN_DTS_NPU_V1_SIZE;
        node.dma_channel = LN_DMA_CH_NONE;
        ln_npu_compiler_set_dts_node(DEVICE_NPU, &node);
    }

    /* 2. 调用编译器框架 */
    ln_status_t st = ln_npu_compiler_compile_graph(g);
    if (st != LN_OK) {
        fprintf(stderr, "  [npu_compile] compile failed: %d\n", (int)st);
        return st;
    }

    printf("  [npu_compile] compiled NPU blob(s)\n");
    return LN_OK;
}
