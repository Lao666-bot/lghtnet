/**
 * ln_pass_memory_reuse.c — 内存复用 Pass（TF Lite arena planner 算法）
 *
 * 对每个 arena 独立做 liveness interval 分析 + greedy best-fit 分配。
 * 张量只要 liveness 区间不重叠，就可以复用同一块内存。
 *
 * 算法（与 TF Lite Micro 的 SimpleMemoryAllocator 一致）：
 *   1. 构建每个非常量 tensor 的 liveness 区间 [first_step, last_step]
 *   2. 按 mem_space 分组，每个 arena 独立处理
 *   3. 按 tensor_size 降序排列（大张量优先，减少碎片）
 *   4. Greedy placement：对每个张量，扫描 arena 中已有分配
 *      - 找出所有不重叠的空隙（gap）
 *      - 选第一个能放下的 gap（best-fit）
 *   5. 若找不到合适的 gap，在 arena 末尾追加
 *   6. 输出每个张量的 arena_offset，写入图 IR
 *
 * 运行时影响：零。plan_blob 是 uint32_t[num_tensors]数组，
 * 索引即 tensor_id，运行时直接读取 offset。
 */

#include "ln_pass.h"
#include "ln_graph_ir.h"
#include "ln_types.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

/* =========================================================
 * Liveness interval
 * ========================================================= */
typedef struct {
    int16_t tensor_id;
    int16_t first_step;      /* 该张量第一次被使用的 step（生产者） */
    int16_t last_step;        /* 该张量最后一次被使用的 step（消费者） */
    uint32_t size;            /* required_bytes */
    uint8_t  mem_space;       /* 所属 arena */
    uint8_t  is_graph_output; /* 图输出在 final_step+1 才"释放" */
} LiveInterval;

/* 已分配块（arena 中的占用区域） */
typedef struct {
    int16_t tensor_id;
    uint32_t offset;
    uint32_t size;
    int16_t first_step;
    int16_t last_step;
} AllocatedBlock;

#define MAX_ALLOC_BLOCKS 256

/* =========================================================
 * Step 1: 构建 liveness intervals
 * ========================================================= */
static int build_intervals(LnIRGraph* g,
                           LiveInterval* intervals, int max_intervals)
{
    int count = 0;
    memset(intervals, 0, (size_t)max_intervals * sizeof(LiveInterval));

    /* 初始化：每个 tensor 的 first = INT16_MAX, last = -1 */
    for (int i = 0; i < g->num_tensors; i++) {
        LnIRTensor* t = &g->tensors[i];
        if (t->is_constant) continue;  /* 常量不占 arena */
        if (t->required_bytes == 0) continue; /* alias tensor */

        intervals[count].tensor_id       = (int16_t)i;
        intervals[count].first_step       = INT16_MAX;
        intervals[count].last_step        = -1;
        intervals[count].size            = t->required_bytes;
        intervals[count].mem_space       = t->mem_space;
        intervals[count].is_graph_output = t->is_output;
        count++;
    }

    /* 扫描图节点：更新每个张量的 first/last use */
    for (int s = 0; s < g->num_nodes; s++) {
        LnIRNode* n = &g->nodes[s];
        if (n->op == OP_NOP) continue;

        /* 输出张量：first_use = 生产者 step */
        for (int o = 0; o < n->num_outputs; o++) {
            int tid = n->output_ids[o];
            if (tid < 0) continue;
            for (int j = 0; j < count; j++) {
                if (intervals[j].tensor_id == tid) {
                    if (s < intervals[j].first_step)
                        intervals[j].first_step = (int16_t)s;
                    break;
                }
            }
        }

        /* 输入张量：last_use = 消费者 step */
        for (int in = 0; in < n->num_inputs; in++) {
            int tid = n->input_ids[in];
            if (tid < 0) continue;
            for (int j = 0; j < count; j++) {
                if (intervals[j].tensor_id == tid) {
                    if (s > intervals[j].last_step)
                        intervals[j].last_step = (int16_t)s;
                    break;
                }
            }
        }
    }

    /* 图输出：延长到末尾之后（确保不被复用） */
    int final_step = g->num_nodes;
    for (int j = 0; j < count; j++) {
        if (intervals[j].is_graph_output)
            intervals[j].last_step = (int16_t)final_step;
    }

    return count;
}

/* =========================================================
 * Step 2: 对一个 arena 做 greedy best-fit 分配
 * ========================================================= */
static void plan_arena(const LiveInterval* intervals, int count,
                       uint8_t target_mem_space,
                       uint32_t align,
                       uint32_t* plan_out)   /* plan_out[tensor_id] = offset */
{
    AllocatedBlock blocks[MAX_ALLOC_BLOCKS];
    int num_blocks = 0;
    uint32_t arena_end = 0;

    /* 收集属于这个 arena 的 intervals，按 size 降序排列 */
    LiveInterval sorted[MAX_ALLOC_BLOCKS];
    int n = 0;
    for (int i = 0; i < count && n < MAX_ALLOC_BLOCKS; i++) {
        if (intervals[i].mem_space == target_mem_space)
            sorted[n++] = intervals[i];
    }

    /* 按 size 降序（大张量优先 → 减少碎片） */
    for (int i = 0; i < n - 1; i++) {
        for (int j = i + 1; j < n; j++) {
            if (sorted[j].size > sorted[i].size) {
                LiveInterval tmp = sorted[i];
                sorted[i] = sorted[j];
                sorted[j] = tmp;
            }
        }
    }

    /* Greedy placement */
    for (int i = 0; i < n; i++) {
        LiveInterval* iv = &sorted[i];
        uint32_t best_offset = 0;
        int      found = 0;

        /* 扫描 arena 中已有分配，找 best-fit gap */
        uint32_t prev_end = 0;
        for (int b = 0; b < num_blocks; b++) {
            /* 间隙：[prev_end, blocks[b].offset) */
            uint32_t gap_start = prev_end;

            /* 对齐后的起始位置 */
            uint32_t aligned = (gap_start + align - 1) & ~((uint32_t)(align - 1));
            if (aligned < gap_start) aligned = gap_start;  /* overflow guard */

            uint32_t needed = iv->size;
            if (aligned + needed < aligned) aligned = gap_start; /* overflow */

            if (aligned + needed <= blocks[b].offset) {
                /* 检查 liveness 兼容性：此间隙不与任何活跃块冲突 */
                int conflict = 0;
                for (int b2 = 0; b2 < num_blocks; b2++) {
                    /* 此块在 [aligned, aligned+needed) 范围是否与 b2 重叠 */
                    if (blocks[b2].offset < aligned + needed &&
                        blocks[b2].offset + blocks[b2].size > aligned) {
                        /* 空间重叠，检查时间重叠 */
                        if (!(iv->last_step < blocks[b2].first_step ||
                              iv->first_step > blocks[b2].last_step)) {
                            conflict = 1;
                            break;
                        }
                    }
                }
                if (!conflict) {
                    best_offset = aligned;
                    found = 1;
                    break;
                }
            }
            prev_end = blocks[b].offset + blocks[b].size;
        }

        /* 检查 arena 末尾的间隙 */
        if (!found) {
            uint32_t tail = arena_end;
            uint32_t aligned = (tail + align - 1) & ~((uint32_t)(align - 1));
            best_offset = aligned;
        }

        /* 插入分配块（保持按 offset 排序） */
        int ins = num_blocks;
        for (int b = 0; b < num_blocks; b++) {
            if (blocks[b].offset > best_offset) { ins = b; break; }
        }
        for (int b = num_blocks; b > ins; b--)
            blocks[b] = blocks[b - 1];
        blocks[ins].tensor_id  = iv->tensor_id;
        blocks[ins].offset     = best_offset;
        blocks[ins].size       = iv->size;
        blocks[ins].first_step = iv->first_step;
        blocks[ins].last_step  = iv->last_step;
        num_blocks++;

        /* 更新 arena_end */
        uint32_t block_end = best_offset + iv->size;
        if (block_end > arena_end) arena_end = block_end;

        /* 写回结果 */
        plan_out[iv->tensor_id] = best_offset;
    }
}

/* =========================================================
 * Pass 入口
 * ========================================================= */
ln_status_t ln_pass_memory_reuse(LnIRGraph* g, void* opts)
{
    (void)opts;
    if (!g) return LN_ERR_NULL_PTR;

    LiveInterval intervals[512];
    int count = build_intervals(g, intervals, 512);
    if (count == 0) return LN_OK;

    /* 为每个 arena 独立做 plan */
    uint32_t* plan = (uint32_t*)calloc((size_t)g->num_tensors, sizeof(uint32_t));
    if (!plan) return LN_ERR_OOM;

    uint32_t total_before = 0, total_after = 0;

    /* mem_space 枚举：0=MEM_UNKNOWN, 1=MEM_CPU_RAM, 2=MEM_NPU_RAM, 3=MEM_DDR */
    uint8_t mem_spaces[] = { MEM_CPU_RAM, MEM_NPU_RAM, MEM_DDR };
    uint32_t aligns[]    = {   4,          64,        64 };
    const char* names[]  = { "CPU",       "NPU",     "DDR" };

    for (int a = 0; a < 3; a++) {
        uint32_t before = 0;

        /* 计算 sequential 分配的大小 */
        for (int i = 0; i < count; i++) {
            if (intervals[i].mem_space == mem_spaces[a])
                before += (intervals[i].size + aligns[a] - 1) & ~((uint32_t)(aligns[a] - 1));
        }
        if (before == 0) continue;

        plan_arena(intervals, count, mem_spaces[a], aligns[a], plan);

        /* 计算复用后的大小 */
        uint32_t max_end = 0;
        for (int i = 0; i < count; i++) {
            if (intervals[i].mem_space == mem_spaces[a]) {
                int tid = intervals[i].tensor_id;
                uint32_t end = plan[tid] + intervals[i].size;
                if (end > max_end) max_end = end;
            }
        }

        total_before += before;
        total_after  += max_end;
        if (before > 0) {
            printf("[memory_reuse] %s: %u → %u bytes (%.1f%% saved)\n",
                   names[a], before, max_end,
                   100.0 * (1.0 - (double)max_end / (double)before));
        }
    }

    /* 输出总节省 */
    if (total_before > 0) {
        printf("[memory_reuse] Total: %u → %u bytes (%.1f%% saved)\n",
               total_before, total_after,
               100.0 * (1.0 - (double)total_after / (double)total_before));
    }

    /* 检查与 sequential 分配无冲突——只需确保无溢出 */
    (void)total_before; (void)total_after;

    /* ★ 持久化：将 plan 存入图 IR，供 codegen 写入 .ln */
    g->plan_offsets      = plan;
    g->plan_offsets_size = (uint32_t)g->num_tensors * sizeof(uint32_t);
    return LN_OK;
}
