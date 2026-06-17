/**
 * ln_pass_device_assign.c — 设备分配 + MemCopy 插入（编译期）
 *
 * 策略（v4: 容量感知设备选择）：
 *   1. 从 DTS 生成的 op_caps 表查找每个算子的候选设备列表
 *   2. 按 DTS 声明顺序遍历候选，选择第一个剩余容量足够的设备
 *   3. 若所有候选设备容量均不足，回退到 CPU（并验证 CPU 容量）
 *   4. 输出 tensor 的 mem_space 跟随生产者节点
 *   5. 跨设备边界插入 OP_MEMCOPY
 *   6. 最终容量校验（防御性，与步骤2形成双重保障）
 *
 * 依赖：
 *   ln_dts_gen.h — DTS 解析生成的宏（LN_DTS_CAP_TABLE, LN_DTS_*_SIZE, LN_DTS_*_ALIGN）
 */

#include "ln_pass.h"
#include "ln_graph_ir.h"
#include "ln_types.h"
#include "ln_dts_gen.h"
#include <string.h>
#include <stdio.h>
#include <stdint.h>

/* =========================================================
 * DTS 对齐 / 容量默认值
 * ========================================================= */

#ifndef LN_DTS_CPU_ALIGN
#define LN_DTS_CPU_ALIGN  4
#endif
#ifndef LN_DTS_NPU_ALIGN
#define LN_DTS_NPU_ALIGN  64
#endif
#ifndef LN_DTS_DDR_ALIGN
#define LN_DTS_DDR_ALIGN  64
#endif
#ifndef LN_DTS_CPU_SIZE
#define LN_DTS_CPU_SIZE   (256u * 1024u)
#endif
#ifndef LN_DTS_NPU_SIZE
#define LN_DTS_NPU_SIZE   (512u * 1024u)
#endif
#ifndef LN_DTS_DDR_SIZE
#define LN_DTS_DDR_SIZE   (8u * 1024u * 1024u)
#endif

/* =========================================================
 * 算子→设备查找（DTS 驱动）
 * ========================================================= */

#define CAP_MAX_CANDIDATES  4

typedef struct {
    int     opcode;
    uint8_t count;
    uint8_t devs[CAP_MAX_CANDIDATES];
} cap_entry_t;

/* LN_DTS_CAP_TABLE / LN_DTS_CAPS_COUNT 在 ln_dts_gen.h 中定义 */
static const cap_entry_t g_cap_table[] = LN_DTS_CAP_TABLE;
static const int g_cap_count = LN_DTS_CAPS_COUNT;

/* ── v4: 设备容量跟踪（前置，供设备选择函数使用）── */

typedef struct {
    uint64_t cpu_used;
    uint64_t npu_used;
    uint64_t ddr_used;
} device_usage_t;

/** 检查指定设备是否还有剩余容量（留 10% 安全边际，避免碎片导致分配失败） */
static int device_has_capacity(const device_usage_t* usage, ln_device_id_t dev) {
    uint64_t used, capacity;
    switch (dev) {
        case DEVICE_NPU:
            used = usage->npu_used;
            capacity = LN_DTS_NPU_SIZE;
            break;
        case DEVICE_DSP:
            used = usage->ddr_used;
            capacity = LN_DTS_DDR_SIZE;
            break;
        default:
            used = usage->cpu_used;
            capacity = LN_DTS_CPU_SIZE;
            break;
    }
    uint64_t limit = capacity - (capacity / 10);
    return used < limit;
}

/* v4: 容量感知设备选择。
 * 按 DTS 声明顺序遍历候选设备，跳过已满的设备。
 * 若所有候选都满了，回退到 CPU 并标记 num_candidates_out=0
 * （调用者仍需验证 CPU 是否还有空间）。 */
static ln_device_id_t get_device_for_op_dts(ln_opcode_t op,
                                            device_usage_t* usage,
                                            int* num_candidates_out) {
    /* 遍历 DTS capability 表 */
    for (int i = 0; i < g_cap_count; i++) {
        if (g_cap_table[i].opcode == (int)op) {
            int nc = g_cap_table[i].count;
            if (num_candidates_out) *num_candidates_out = nc;

            /* 逐个尝试候选设备，选第一个容量够的 */
            for (int c = 0; c < nc; c++) {
                ln_device_id_t dev = (ln_device_id_t)g_cap_table[i].devs[c];
                if (device_has_capacity(usage, dev)) {
                    return dev;
                }
            }
            /* 所有候选都满了 → 回退 CPU */
            if (num_candidates_out) *num_candidates_out = 0;
            return DEVICE_CPU;
        }
    }
    /* 未声明的算子 → default CPU */
    if (num_candidates_out) *num_candidates_out = 0;
    return DEVICE_CPU;
}

/* =========================================================
 * 设备内存使用更新（含溢出保护 + DTS 对齐）
 * ========================================================= */

static int update_usage(device_usage_t* usage, uint8_t mem_space,
                         uint32_t bytes, uint32_t align)
{
    uint64_t padded = ((uint64_t)bytes + align - 1) & ~((uint64_t)align - 1);
    uint64_t* target;
    uint64_t  capacity;

    switch (mem_space) {
        case MEM_NPU_RAM:
            target   = &usage->npu_used;
            capacity = LN_DTS_NPU_SIZE;
            break;
        case MEM_DDR:
            target   = &usage->ddr_used;
            capacity = LN_DTS_DDR_SIZE;
            break;
        default:
            target   = &usage->cpu_used;
            capacity = LN_DTS_CPU_SIZE;
            break;
    }

    if (*target + padded < *target)      return -1;
    if (*target + padded > UINT64_MAX)   return -1;
    if (*target + padded > capacity)     return -1;

    *target += padded;
    return 0;
}
/* align 必须 > 0，调用方通过 DTS 宏保证。此处兜底防误用。 */
static uint32_t dts_align_for(uint8_t mem_space)
{
    switch (mem_space) {
        case MEM_NPU_RAM: return LN_DTS_NPU_ALIGN;
        case MEM_DDR:     return LN_DTS_DDR_ALIGN;
        default:          return LN_DTS_CPU_ALIGN;
    }
}

static uint8_t mem_space_for_device(int device_id) {
    /* 简单映射：device_id 0=CPU, 1/2=NPU, 3=DDR */
    if (device_id >= 1 && device_id <= 2) return MEM_NPU_RAM;
    if (device_id == 3) return MEM_DDR;
    return MEM_CPU_RAM;
}

/* =========================================================
 * Pass: 设备分配 + MemCopy 插入
 * ========================================================= */

ln_status_t ln_pass_assign_devices(LnIRGraph* g, void* opts)
{
    (void)opts;
    if (!g) return LN_ERR_NULL_PTR;

    device_usage_t usage = {0};
    int memcopies_inserted = 0;

    /* ── Phase 1: 容量感知设备分配 ──
     * 先做第一遍分配（不含 MemCopy），粗略估计各设备负载，
     * 使得后续 get_device_for_op_dts 能基于已有负载做容量感知决策。 */
    for (int i = 0; i < g->num_nodes; i++) {
        LnIRNode* node = &g->nodes[i];

        /* MemCopy 节点已在之前分配，跳过 */
        if (node->op == OP_MEMCOPY) continue;

        /* DTS 驱动查找 + 容量感知设备选择 */
        int num_candidates;
        ln_device_id_t dev = get_device_for_op_dts(node->op, &usage, &num_candidates);
        node->target_device = dev;

        /* 输出张量 mem_space（跟随生产者设备）+ 同步更新 capacity tracker */
        uint8_t ms = mem_space_for_device((int)dev);
        for (int o = 0; o < node->num_outputs; o++) {
            int tid = node->output_ids[o];
            if (tid < 0 || tid >= g->num_tensors) continue;
            LnIRTensor* t = &g->tensors[tid];
            t->mem_space = ms;
            /* 预登记输出 tensor 到 capacity tracker。
             * 使用 dts_align_for 做对齐后统计，与最终校验一致。 */
            if (!t->is_constant && t->required_bytes > 0) {
                update_usage(&usage, ms, t->required_bytes,
                             dts_align_for(ms));
            }
        }
    }

    /* ── 跨设备边界的 MemCopy 插入 ── */
    int orig_count = g->num_nodes;
    for (int i = 0; i < orig_count; i++) {
        LnIRNode* node = &g->nodes[i];
        if (node->op == OP_NOP || node->op == OP_MEMCOPY) continue;

        for (int in = 0; in < node->num_inputs; in++) {
            int tid = node->input_ids[in];
            if (tid < 0 || tid >= g->num_tensors) continue;

            LnIRTensor* t = &g->tensors[tid];
            uint8_t src_mem_space = t->mem_space;
            uint8_t dst_mem_space = mem_space_for_device((int)node->target_device);

            if (src_mem_space == dst_mem_space) continue;
            if (t->is_constant) continue;  /* 常量在 Flash，所有设备可见 */

            /* 插入 OP_MEMCOPY */
            int mid_tid = ln_graph_add_tensor(g, "mc_tmp", LN_DTYPE_FLOAT32,
                                               NULL, 0, 0);
            if (mid_tid < 0) continue;
            LnIRTensor* mid = &g->tensors[mid_tid];
            mid->mem_space = dst_mem_space;
            mid->required_bytes = t->required_bytes;

            /* V4: 方向编码为 bitfield [7:4]=src, [3:0]=dst，
             * 替换旧版 hardcoded 1=CPU→NPU, 2=NPU→CPU。
             * 支持任意设备对：CPU↔NPU↔DDR↔FLASH */
            uint8_t mc_flags = LN_MC_MAKE(src_mem_space, dst_mem_space);

            int mc_in[1]  = { tid };
            int mc_out[1] = { mid_tid };
            char mc_name[40];
            snprintf(mc_name, sizeof(mc_name), "MemCopy_%d", memcopies_inserted);
            int mc_nid = ln_graph_add_node(g, mc_name, OP_MEMCOPY,
                                            NULL, 1, mc_in, 1, mc_out,
                                            NULL, 0);
            if (mc_nid < 0) continue;

            g->nodes[mc_nid].target_device = DEVICE_CPU;
            g->nodes[mc_nid].memcopy_flags  = mc_flags;

            /* 修改 consumer 的输入指向 mid tensor */
            node->input_ids[in] = mid_tid;
            memcopies_inserted++;
        }
    }

    /* ── Phase 3: 容量重校验（含 MemCopy 引入的临时 tensor）──
     * Phase 1 已做初步容量跟踪，此处重置 usage 并做完整遍历，
     * 确保 MemCopy 插入后总量仍在设备容量限制内。 */
    memset(&usage, 0, sizeof(usage));
    for (int i = 0; i < g->num_tensors; i++) {
        LnIRTensor* t = &g->tensors[i];
        if (t->is_constant || t->required_bytes == 0) continue;
        if (update_usage(&usage, t->mem_space,
                          t->required_bytes,
                          dts_align_for(t->mem_space)) != 0) {
            fprintf(stderr, "[device_assign] ERROR: %s arena overflow (mem_space=%d)\n",
                    t->name, t->mem_space);
            return LN_ERR_OOM;
        }
    }

    printf("[device_assign] MemCopies: %d  "
           "CPU: %llu B  NPU: %llu B  DDR: %llu B\n",
           memcopies_inserted,
           (unsigned long long)usage.cpu_used,
           (unsigned long long)usage.npu_used,
           (unsigned long long)usage.ddr_used);

    return LN_OK;
}
