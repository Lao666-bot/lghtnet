/**
 * test_model_lifecycle.c — .ln 文件 → 嵌入式运行时 全生命周期验证
 *
 * 验证目标：仅凭 .ln 文件即可完整规划模型生命周期，无需任何外部元数据。
 *
 * 验证维度：
 *   1. Header 布局与完整性（80B 偏移量表自洽）
 *   2. Steps 语义正确性（opcode 有效、IO 引用有效、参数/自定义名边界）
 *   3. Tensors 语义正确性（dtype 有效、常量边界、required_bytes 一致性）
 *   4. 双向引用完整性（step→tensor 和 tensor→step）
 *   5. NPU blobs 段完整性（entries + data 边界、blob_idx 交叉验证）
 *   6. 设备表完整性（arena_id、mem_space 映射）
 *   7. 图级 I/O 完整性（input_ids/output_ids 有效）
 *   8. 内存规划正确性（plan_offsets + ln_plan_tensors）
 *
 * 编译:
 *   gcc -std=c99 -Wall -O2 -I../include -I../kernels/cpu \
 *       test_model_lifecycle.c ../src/ln_runtime.c \
 *       ../kernels/cpu/*.c -o test_model_lifecycle -lm
 *
 * 用法:
 *   ./test_model_lifecycle [model.ln]
 *   (默认读取 ../kernel/pc/tools/test_model.ln)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ln_types.h"
#include "ln_runtime.h"
#include "ln_kernels.h"
#include "ln_kernel_utils.h"
#include "ln_hal_npu.h"           /* v3: HAL driver registration */

/* =========================================================
 * 工具函数
 * ========================================================= */

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] " fmt "\n", ##__VA_ARGS__); \
        g_failures++; \
    } \
} while(0)

#define CHECK_OK(st, fmt, ...) do { \
    if ((st) != LN_OK) { \
        fprintf(stderr, "  [FAIL] " fmt " (status=%d)\n", ##__VA_ARGS__, (st)); \
        g_failures++; \
    } \
} while(0)

static uint8_t* load_file(const char* path, size_t* out_size)
{
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[ERROR] Cannot open: %s\n", path); return NULL; }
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

static const char* opcode_name(uint8_t oc)
{
    switch (oc) {
        case OP_CONV2D: return "Conv2D";
        case OP_RELU:   return "ReLU";
        case OP_ADD:    return "Add";
        case OP_SOFTMAX: return "Softmax";
        case OP_MUL:    return "Mul";
        case OP_RESHAPE:return "Reshape";
        case OP_NPU_DELEGATE: return "NPU_DELEGATE";
        case OP_CUSTOM: return "CUSTOM";
        default:        return "?";
    }
}

static const char* dtype_name(uint8_t dt)
{
    switch (dt) {
        case LN_DTYPE_FLOAT32: return "f32";
        case LN_DTYPE_FLOAT16: return "f16";
        case LN_DTYPE_INT32:   return "i32";
        case LN_DTYPE_UINT8:   return "u8";
        case LN_DTYPE_INT64:   return "i64";
        case LN_DTYPE_INT8:    return "i8";
        case LN_DTYPE_INT16:   return "i16";
        default:               return "?";
    }
}

/* =========================================================
 * 1. Header 布局验证
 * ========================================================= */
static void verify_header(const uint8_t* data, size_t file_size,
                          const ln_model_header_t* hdr)
{
    printf("--- 1. Header Layout ---\n");

    /* 1a. 常量校验 */
    CHECK(hdr->magic == LN_MAGIC,
          "magic: expected 0x%08X, got 0x%08X", LN_MAGIC, hdr->magic);
    CHECK(hdr->version == 2,
          "version: expected 2, got %u", hdr->version);

    /* 1b. 偏移量必须在文件范围内 */
    struct { const char* name; uint32_t off; } segs[] = {
        {"steps",           hdr->steps_offset},
        {"tensors",         hdr->tensors_offset},
        {"params",          hdr->params_offset},
        {"custom_names",    hdr->custom_names_offset},
        {"const",           hdr->const_offset},
    };
    for (size_t i = 0; i < sizeof(segs)/sizeof(segs[0]); i++) {
        CHECK(segs[i].off < file_size,
              "%s_offset(%u) >= file_size(%zu)", segs[i].name, segs[i].off, file_size);
    }

    /* 1c. 段偏移量递增（单调性） */
    uint32_t prev_off = sizeof(ln_model_header_t);
    for (size_t i = 0; i < sizeof(segs)/sizeof(segs[0]); i++) {
        CHECK(segs[i].off >= prev_off,
              "%s_offset(%u) < previous_end(%u) — segments overlap!",
              segs[i].name, segs[i].off, prev_off);
        prev_off = segs[i].off; /* 不检查大小, 因为可能为 0 */
    }

    /* 1d. sections + sizes 不超出文件 */
    uint32_t steps_end   = hdr->steps_offset + (uint32_t)hdr->num_steps * 48;
    uint32_t tensors_end = hdr->tensors_offset + (uint32_t)hdr->num_tensors * 40;
    CHECK(steps_end <= file_size,  "steps end(%u) > file_size(%zu)", steps_end, file_size);
    CHECK(tensors_end <= file_size,"tensors end(%u) > file_size(%zu)", tensors_end, file_size);

    uint32_t params_end   = hdr->params_offset + hdr->params_size;
    uint32_t const_end    = hdr->const_offset + hdr->consts_size;
    uint32_t custom_end   = hdr->custom_names_offset + hdr->custom_names_size;
    CHECK(params_end <= file_size, "params end(%u) > file_size(%zu)", params_end, file_size);
    CHECK(const_end  <= file_size, "const end(%u) > file_size(%zu)",  const_end, file_size);
    CHECK(custom_end <= file_size, "custom end(%u) > file_size(%zu)", custom_end, file_size);

    /* 1e. devices 段 */
    if (hdr->num_devices > 0) {
        CHECK(hdr->devices_offset < file_size,
              "devices_offset(%u) >= file_size(%zu)", hdr->devices_offset, file_size);
        uint32_t devs_end = hdr->devices_offset
                            + (uint32_t)hdr->num_devices * sizeof(ln_device_info_t);
        CHECK(devs_end <= file_size,
              "devices end(%u) > file_size(%zu)", devs_end, file_size);
    }

    /* 1f. npu_blobs 段 */
    if (hdr->num_npu_blobs > 0) {
        CHECK(hdr->npu_blobs_offset > 0,
              "num_npu_blobs=%u but npu_blobs_offset=0", hdr->num_npu_blobs);
        CHECK(hdr->npu_blobs_offset < file_size,
              "npu_blobs_offset(%u) >= file_size(%zu)", hdr->npu_blobs_offset, file_size);
        uint32_t entries_end = hdr->npu_blobs_offset
                               + (uint32_t)hdr->num_npu_blobs * sizeof(ln_npu_blob_entry_t);
        CHECK(entries_end <= file_size,
              "npu_blob entries end(%u) > file_size(%zu)", entries_end, file_size);
    }

    printf("  Header: magic OK, version OK, all segment offsets in bounds\n");
}

/* =========================================================
 * 2. Steps 语义验证
 * ========================================================= */
static void verify_steps(const ln_model_header_t* hdr,
                         const ln_op_step_t* steps)
{
    printf("--- 2. Step Semantics ---\n");

    for (uint16_t i = 0; i < hdr->num_steps; i++) {
        const ln_op_step_t* s = &steps[i];

        /* 2a. opcode 有效 */
        CHECK(s->opcode < OP_COUNT || s->opcode == OP_CUSTOM,
              "step[%u]: invalid opcode %u", i, s->opcode);

        /* 2b. 输入 tensor ID 有效（-1 哨兵除外） */
        for (int j = 0; j < LN_MAX_SERIAL_IO_SLOTS; j++) {
            int16_t tid = s->input_ids[j];
            if (tid >= 0) {
                CHECK((uint16_t)tid < hdr->num_tensors,
                      "step[%u].input_ids[%d]=%d >= num_tensors(%u)",
                      i, j, tid, hdr->num_tensors);
            }
        }

        /* 2c. 输出 tensor ID 有效 */
        for (int j = 0; j < LN_MAX_SERIAL_IO_SLOTS; j++) {
            int16_t tid = s->output_ids[j];
            if (tid >= 0) {
                CHECK((uint16_t)tid < hdr->num_tensors,
                      "step[%u].output_ids[%d]=%d >= num_tensors(%u)",
                      i, j, tid, hdr->num_tensors);
            }
        }

        /* 2d. 参数偏移在 params_blob 范围内 */
        if (s->param_size > 0) {
            uint32_t pend = s->param_offset + s->param_size;
            CHECK(pend >= s->param_offset,
                  "step[%u]: param_offset+size overflow", i);
            CHECK(pend <= hdr->params_size,
                  "step[%u]: param end(%u) > params_size(%u)",
                  i, pend, hdr->params_size);
        }

        /* 2e. 自定义算子名称偏移在 custom_names_blob 范围内 */
        if (s->opcode == OP_CUSTOM) {
            CHECK(s->custom_name_len > 0,
                  "step[%u]: OP_CUSTOM but custom_name_len=0", i);
            uint32_t cend = s->custom_name_offset + s->custom_name_len;
            CHECK(cend >= s->custom_name_offset,
                  "step[%u]: custom_name_offset+len overflow", i);
            CHECK(cend <= hdr->custom_names_size,
                  "step[%u]: custom_name end(%u) > custom_names_size(%u)",
                  i, cend, hdr->custom_names_size);
        }

        /* 2f. NPU delegate blob idx 有效 */
        if (s->opcode == OP_NPU_DELEGATE) {
            CHECK(s->npu_blob_idx < hdr->num_npu_blobs,
                  "step[%u]: OP_NPU_DELEGATE with npu_blob_idx=%u >= num_npu_blobs=%u",
                  i, s->npu_blob_idx, hdr->num_npu_blobs);
        } else {
            CHECK(s->npu_blob_idx == LN_NPU_BLOB_NONE,
                  "step[%u]: non-NPU opcode but npu_blob_idx=%u != 0xFFFF",
                  i, s->npu_blob_idx);
        }
    }

    printf("  Steps: all %u steps validated\n", hdr->num_steps);
}

/* =========================================================
 * 3. Tensors 语义验证
 * ========================================================= */
static void verify_tensors(const ln_model_header_t* hdr,
                           const ln_tensor_desc_t* tensors)
{
    printf("--- 3. Tensor Semantics ---\n");

    uint32_t const_total = 0;

    for (uint16_t i = 0; i < hdr->num_tensors; i++) {
        const ln_tensor_desc_t* t = &tensors[i];

        /* 3a. dtype 有效 */
        CHECK(t->dtype == LN_DTYPE_FLOAT32 || t->dtype == LN_DTYPE_FLOAT16 ||
              t->dtype == LN_DTYPE_INT32   || t->dtype == LN_DTYPE_UINT8  ||
              t->dtype == LN_DTYPE_INT64   || t->dtype == LN_DTYPE_INT8   ||
              t->dtype == LN_DTYPE_INT16,
              "tensor[%u]: invalid dtype %u", i, t->dtype);

        /* 3b. mem_space 有效 */
        CHECK(t->mem_space == MEM_CPU_RAM || t->mem_space == MEM_NPU_RAM ||
              t->mem_space == MEM_DDR     || t->mem_space == MEM_FLASH  ||
              t->mem_space == MEM_UNKNOWN,
              "tensor[%u]: invalid mem_space %u", i, t->mem_space);

        /* 3c. 常量张量：const_offset + const_size 在 const_blob 内 */
        if (t->is_constant) {
            uint32_t cend = t->const_offset + t->const_size;
            CHECK(cend >= t->const_offset,
                  "tensor[%u]: const_offset+size overflow (is_constant=1)", i);
            CHECK(cend <= hdr->consts_size,
                  "tensor[%u]: const end(%u) > consts_size(%u)",
                  i, cend, hdr->consts_size);
            const_total += t->const_size;
        }

        /* 3d. required_bytes 与 shape*dtype 一致性 */
        if (t->required_bytes > 0) {
            int nelem = 1;
            int has_dim = 0;
            for (int d = 0; d < LN_MAX_TENSOR_DIM; d++) {
                if (t->shape[d] > 0) { nelem *= t->shape[d]; has_dim = 1; }
            }
            if (has_dim) {
                uint32_t elem_size = (uint32_t)ln_dtype_bytes(t->dtype);
                if (elem_size == 0) elem_size = 4; /* fallback */
                uint32_t expected = (uint32_t)nelem * elem_size;
                CHECK(t->required_bytes == expected,
                      "tensor[%u]: required_bytes(%u) != nelem(%d)*elem_size(%u)=%u",
                      i, t->required_bytes, nelem, elem_size, expected);
            }
        }
    }

    /* 3e. 常量总量不超过 consts_size */
    CHECK(const_total <= hdr->consts_size,
          "total const tensor sizes(%u) > consts_size(%u)", const_total, hdr->consts_size);

    printf("  Tensors: all %u tensors validated (const_total=%u)\n",
           hdr->num_tensors, const_total);
}

/* =========================================================
 * 4. 双向引用完整性
 * ========================================================= */
static void verify_bidirectional_refs(const ln_model_header_t* hdr,
                                      const ln_op_step_t* steps,
                                      const ln_tensor_desc_t* tensors)
{
    printf("--- 4. Bidirectional References ---\n");

    /* 4a. 构建 tensor 引用计数：每个 tensor 有多少 step 引用它 */
    int* input_refs  = (int*)calloc(hdr->num_tensors, sizeof(int));
    int* output_refs = (int*)calloc(hdr->num_tensors, sizeof(int));
    if (!input_refs || !output_refs) {
        fprintf(stderr, "  [SKIP] malloc failed\n");
        free(input_refs); free(output_refs);
        return;
    }

    for (uint16_t i = 0; i < hdr->num_steps; i++) {
        const ln_op_step_t* s = &steps[i];
        for (int j = 0; j < LN_MAX_SERIAL_IO_SLOTS; j++) {
            if (s->input_ids[j] >= 0)
                input_refs[s->input_ids[j]]++;
            if (s->output_ids[j] >= 0)
                output_refs[s->output_ids[j]]++;
        }
    }

    /* 4b. 每个 tensor 至少被引用一次（通过 input 或 output） */
    int orphans = 0;
    for (uint16_t i = 0; i < hdr->num_tensors; i++) {
        if (input_refs[i] == 0 && output_refs[i] == 0) {
            fprintf(stderr, "  [WARN] tensor[%u] is orphan (no references)\n", i);
            orphans++;
        }
    }
    if (orphans == 0)
        printf("  No orphan tensors\n");
    else
        printf("  %d orphan tensor(s) (may be graph I/O not yet connected)\n", orphans);

    /* 4c. 验证图级 I/O */
    for (int i = 0; i < 4; i++) {
        if (hdr->input_ids[i] >= 0) {
            CHECK((uint16_t)hdr->input_ids[i] < hdr->num_tensors,
                  "header.input_ids[%d]=%d >= num_tensors(%u)",
                  i, hdr->input_ids[i], hdr->num_tensors);
        }
        if (hdr->output_ids[i] >= 0) {
            CHECK((uint16_t)hdr->output_ids[i] < hdr->num_tensors,
                  "header.output_ids[%d]=%d >= num_tensors(%u)",
                  i, hdr->output_ids[i], hdr->num_tensors);
        }
    }

    /* 4d. 数据流一致性检查 */
    /* 规则：一个 tensor 的输出引用必须恰好为 1（只有一个 step 生产它），
     *      除非它是模型输入（输出引用 0，输入引用 > 0）。 */
    int multi_producer = 0;
    for (uint16_t i = 0; i < hdr->num_tensors; i++) {
        /* 跳过常量（is_constant） */
        if (tensors[i].is_constant) continue;

        if (output_refs[i] > 1) {
            fprintf(stderr, "  [WARN] tensor[%u] produced by %d steps (should be 1)\n",
                    i, output_refs[i]);
            multi_producer++;
        }
    }
    if (multi_producer == 0)
        printf("  No multi-producer tensors (safe SSA)\n");
    else
        printf("  %d multi-producer tensor(s) (may be in-place ops or memcopy)\n",
               multi_producer);

    free(input_refs);
    free(output_refs);
}

/* =========================================================
 * 5. NPU Blobs 段完整性
 * ========================================================= */
static void verify_npu_blobs(const uint8_t* data, size_t file_size,
                             const ln_model_header_t* hdr)
{
    printf("--- 5. NPU Blobs Segment ---\n");

    if (hdr->num_npu_blobs == 0) {
        printf("  No NPU blobs (skip)\n");
        return;
    }

    if (hdr->npu_blobs_offset == 0) {
        CHECK(0, "num_npu_blobs=%u but npu_blobs_offset=0", hdr->num_npu_blobs);
        return;
    }

    const ln_npu_blob_entry_t* entries =
        (const ln_npu_blob_entry_t*)(data + hdr->npu_blobs_offset);

    uint32_t entries_total = (uint32_t)hdr->num_npu_blobs * sizeof(ln_npu_blob_entry_t);

    /* 5a. 每个 entry 的 blob_offset + blob_size 在 npu_blobs 段内 */
    for (uint16_t i = 0; i < hdr->num_npu_blobs; i++) {
        const ln_npu_blob_entry_t* e = &entries[i];

        /* name 和 compatible 以 '\0' 结尾 */
        int name_terminated = 0, compat_terminated = 0;
        for (int j = 0; j < LN_NPU_BLOB_NAME_MAX; j++) {
            if (e->name[j] == '\0') { name_terminated = 1; break; }
        }
        for (int j = 0; j < LN_NPU_COMPAT_MAX; j++) {
            if (e->npu_compatible[j] == '\0') { compat_terminated = 1; break; }
        }
        CHECK(name_terminated,
              "npu_blob[%u]: name not null-terminated (%.32s)", i, e->name);
        CHECK(compat_terminated,
              "npu_blob[%u]: compatible not null-terminated (%.32s)", i, e->npu_compatible);

        CHECK(e->blob_size > 0,
              "npu_blob[%u]: blob_size=0", i);

        uint32_t data_abs = hdr->npu_blobs_offset + e->blob_offset;
        uint32_t data_end = data_abs + e->blob_size;

        CHECK(e->blob_offset >= entries_total,
              "npu_blob[%u]: blob_offset(%u) < entries_total(%u) — overlaps entries!",
              i, e->blob_offset, entries_total);

        CHECK(data_end >= data_abs,
              "npu_blob[%u]: data range overflow", i);

        uint32_t blob_max_end = hdr->npu_blobs_offset
                                + entries_total
                                + (uint32_t)hdr->num_npu_blobs * 65536; /* rough upper bound */
        CHECK(data_end <= blob_max_end,
              "npu_blob[%u]: data_end(%u) > rough_max_end(%u) — data too far",
              i, data_end, blob_max_end);

        /* blob 数据在文件内 */
        if (data_end <= file_size) {
            /* 验证前 4 字节可读（不 crash） */
            volatile uint8_t b0 = data[data_abs];
            volatile uint8_t b1 = data[data_abs + (e->blob_size > 1 ? 1 : 0)];
            (void)b0; (void)b1;
        }

        printf("  npu_blob[%u]: '%s' [%s] size=%u off=%u\n",
               i, e->name, e->npu_compatible, e->blob_size, e->blob_offset);
    }

    printf("  NPU blobs: %u entries validated\n", hdr->num_npu_blobs);
}

/* =========================================================
 * 6. 设备表完整性
 * ========================================================= */
static void verify_devices(const uint8_t* data,
                           const ln_model_header_t* hdr)
{
    printf("--- 6. Device Table ---\n");

    if (hdr->num_devices == 0) {
        printf("  No device table (skip)\n");
        return;
    }

    const ln_device_info_t* devs =
        (const ln_device_info_t*)(data + hdr->devices_offset);

    for (uint16_t i = 0; i < hdr->num_devices; i++) {
        const ln_device_info_t* d = &devs[i];

        CHECK(d->device_id == DEVICE_CPU || d->device_id == DEVICE_NPU ||
              d->device_id == DEVICE_DSP || d->device_id == DEVICE_GPU,
              "device[%u]: invalid device_id %u", i, d->device_id);

        if (d->available) {
            CHECK(d->arena_id < LN_MAX_ARENA_POOLS,
                  "device[%u]: arena_id(%u) >= LN_MAX_ARENA_POOLS(%u)",
                  i, d->arena_id, LN_MAX_ARENA_POOLS);
        }

        printf("  device[%u]: id=%u mem_space=%u avail=%u arena=%u base=0x%X size=%u\n",
               i, d->device_id, d->mem_space, d->available,
               d->arena_id,
               (uint32_t)ln_dev_mem_base(d),
               (uint32_t)ln_dev_mem_size(d));
    }

    printf("  Devices: %u entries validated\n", hdr->num_devices);
}

/* =========================================================
 * 7. 图级 I/O 验证
 * ========================================================= */
static void verify_graph_io(const ln_model_header_t* hdr,
                            const ln_tensor_desc_t* tensors)
{
    printf("--- 7. Graph I/O ---\n");

    /* 7a. 输入 */
    CHECK(hdr->num_inputs > 0 && hdr->num_inputs <= 4,
          "num_inputs=%u must be 1..4", hdr->num_inputs);
    for (uint16_t i = 0; i < hdr->num_inputs; i++) {
        int16_t tid = hdr->input_ids[i];
        CHECK(tid >= 0, "input_ids[%u]=%d (must be >= 0)", i, tid);
        CHECK((uint16_t)tid < hdr->num_tensors,
              "input_ids[%u]=%d >= num_tensors(%u)", i, tid, hdr->num_tensors);
        if ((uint16_t)tid < hdr->num_tensors) {
            CHECK(!tensors[tid].is_constant,
                  "input tensor[%d] is marked as constant!", tid);
        }
    }

    /* 7b. 输出 */
    CHECK(hdr->num_outputs > 0 && hdr->num_outputs <= 4,
          "num_outputs=%u must be 1..4", hdr->num_outputs);
    for (uint16_t i = 0; i < hdr->num_outputs; i++) {
        int16_t tid = hdr->output_ids[i];
        CHECK(tid >= 0, "output_ids[%u]=%d (must be >= 0)", i, tid);
        CHECK((uint16_t)tid < hdr->num_tensors,
              "output_ids[%u]=%d >= num_tensors(%u)", i, tid, hdr->num_tensors);
    }

    printf("  Graph I/O: %u inputs, %u outputs — valid\n",
           hdr->num_inputs, hdr->num_outputs);
}

/* =========================================================
 * 8. 内存规划验证
 * ========================================================= */
static void verify_memory_planning(ln_engine_t* eng,
                                   const ln_model_header_t* hdr)
{
    printf("--- 8. Memory Planning ---\n");

    /* runtime 数组 */
    ln_tensor_runtime_t* rt =
        (ln_tensor_runtime_t*)calloc(eng->num_tensors, sizeof(ln_tensor_runtime_t));
    if (!rt) {
        printf("  [SKIP] malloc failed\n");
        return;
    }
    eng->runtime = rt;

    /* arena */
    #define TEST_ARENA_SIZE (16 * 1024 * 1024) /* 16 MB */
    uint8_t* arena = (uint8_t*)malloc(TEST_ARENA_SIZE);
    if (!arena) {
        printf("  [SKIP] arena malloc failed\n");
        free(rt);
        return;
    }
    ln_engine_set_arena(eng, 0, MEM_CPU_RAM, arena, TEST_ARENA_SIZE);
    /* NPU arena (if any) */
    if (hdr->num_npu_blobs > 0) {
        uint8_t* npu_arena = (uint8_t*)malloc(TEST_ARENA_SIZE);
        if (npu_arena) {
            ln_engine_set_arena(eng, 1, MEM_NPU_RAM, npu_arena, TEST_ARENA_SIZE);
        }
    }

    /* 8a. ln_plan_tensors 必须成功 */
    ln_status_t st = ln_plan_tensors(eng);
    CHECK_OK(st, "ln_plan_tensors failed");

    /* 8b. 所有非常量 tensor 必须有有效 arena_id */
    for (uint16_t i = 0; i < eng->num_tensors; i++) {
        const ln_tensor_desc_t* d = &eng->tensor_descs[i];
        const ln_tensor_runtime_t* r = &rt[i];

        if (d->is_constant) {
            CHECK(r->arena_id == 0xFF,
                  "tensor[%u]: constant but arena_id=%u (expected 0xFF)", i, r->arena_id);
            CHECK(r->offset == d->const_offset,
                  "tensor[%u]: constant offset(%u) != const_offset(%u)",
                  i, r->offset, d->const_offset);
        } else {
            CHECK(r->arena_id < LN_MAX_ARENA_POOLS,
                  "tensor[%u]: non-constant with invalid arena_id=%u", i, r->arena_id);
            CHECK(r->offset + d->required_bytes <= eng->arena_sizes[r->arena_id],
                  "tensor[%u]: offset(%u)+required(%u) > arena[%u].size(%u)",
                  i, r->offset, d->required_bytes,
                  r->arena_id, eng->arena_sizes[r->arena_id]);

            /* 获取 tensor ptr 不应为 NULL */
            void* ptr = ln_get_tensor_ptr(eng, r);
            CHECK(ptr != NULL, "tensor[%u]: ln_get_tensor_ptr returned NULL", i);
        }
    }

    /* 8c. 如果 plan_offsets 存在，验证其偏移量与 runtime 一致 */
    if (eng->plan_offsets) {
        for (uint16_t i = 0; i < eng->num_tensors; i++) {
            if (!eng->tensor_descs[i].is_constant) {
                CHECK(eng->plan_offsets[i] == rt[i].offset,
                      "tensor[%u]: plan_offset(%u) != runtime.offset(%u)",
                      i, eng->plan_offsets[i], rt[i].offset);
            }
        }
    }

    /* 8d. 打印内存占用摘要 */
    uint32_t arena0_used = 0, arena1_used = 0;
    for (uint16_t i = 0; i < eng->num_tensors; i++) {
        if (!eng->tensor_descs[i].is_constant) {
            if (rt[i].arena_id == 0)
                arena0_used = (rt[i].offset + eng->tensor_descs[i].required_bytes > arena0_used)
                              ? rt[i].offset + eng->tensor_descs[i].required_bytes : arena0_used;
            else if (rt[i].arena_id == 1)
                arena1_used = (rt[i].offset + eng->tensor_descs[i].required_bytes > arena1_used)
                              ? rt[i].offset + eng->tensor_descs[i].required_bytes : arena1_used;
        }
    }

    printf("  Memory: arena[0] peak=%u B, arena[1] peak=%u B\n", arena0_used, arena1_used);
    printf("  Total %u tensor placements validated\n", eng->num_tensors);

    /* cleanup */
    eng->runtime = NULL;
    free(rt);
    free(arena);
    /* Note: arena[1] not freed here (simplified) */
}

/* =========================================================
 * 9. NPU Blob 运行时 API 验证
 * ========================================================= */
static void verify_npu_blob_api(ln_engine_t* eng)
{
    printf("--- 9. NPU Blob Runtime API ---\n");

    if (eng->num_npu_blobs == 0) {
        printf("  No NPU blobs (skip)\n");
        return;
    }

    for (uint16_t i = 0; i < eng->num_npu_blobs; i++) {
        /* 9a. ln_get_npu_blob_data */
        uint32_t sz = 0;
        const uint8_t* data = ln_get_npu_blob_data(eng, i, &sz);
        CHECK(data != NULL,
              "ln_get_npu_blob_data(%u) returned NULL", i);
        CHECK(sz == eng->npu_blobs[i].blob_size,
              "ln_get_npu_blob_data size(%u) != entry.blob_size(%u)",
              sz, eng->npu_blobs[i].blob_size);

        /* 9b. ln_get_npu_blob_compatible */
        const char* compat = ln_get_npu_blob_compatible(eng, i);
        CHECK(compat != NULL,
              "ln_get_npu_blob_compatible(%u) returned NULL", i);
        if (compat) {
            CHECK(strcmp(compat, eng->npu_blobs[i].npu_compatible) == 0,
                  "compatible mismatch: '%s' vs entry '%s'",
                  compat, eng->npu_blobs[i].npu_compatible);
            printf("  blob[%u]: '%s' [%s] size=%u OK\n",
                   i, eng->npu_blobs[i].name, compat, sz);
        }
    }

    /* 9c. 越界访问应返回 NULL */
    CHECK(ln_get_npu_blob_data(eng, eng->num_npu_blobs, NULL) == NULL,
          "ln_get_npu_blob_data(num_npu_blobs) should return NULL");
    CHECK(ln_get_npu_blob_compatible(eng, eng->num_npu_blobs) == NULL,
          "ln_get_npu_blob_compatible(num_npu_blobs) should return NULL");

    printf("  NPU blob API: all %u blobs accessible\n", eng->num_npu_blobs);
}

/* =========================================================
 * 10. NPU Delegate Run — 完整端到端测试
 * ========================================================= */
static void verify_npu_delegate_run(ln_engine_t* eng)
{
    printf("--- 10. NPU Delegate Run ---\n");

    if (eng->num_npu_blobs == 0) {
        printf("  No NPU blobs (skip)\n");
        return;
    }

    /* 10a. 注册 HAL 驱动（ethos-u stub） */
    extern ln_hal_npu_driver_t ln_hal_npu_ethosu_driver;
    ln_hal_npu_driver_t* drivers[] = {
        &ln_hal_npu_ethosu_driver,
    };
    ln_hal_npu_register_drivers(drivers, 1);

    /* 10b. 注册 CPU kernels（OP_ADD 跟在 NPU delegate 后面） */
    ln_register_all_cpu_kernels(eng);

    /* 10c. 设置 arena */
    #define NPU_RUN_ARENA_SIZE (2 * 1024 * 1024)  /* 2 MB */
    ln_tensor_runtime_t* rt =
        (ln_tensor_runtime_t*)calloc(eng->num_tensors, sizeof(ln_tensor_runtime_t));
    CHECK(rt != NULL, "runtime alloc failed");
    eng->runtime = rt;

    uint8_t* cpu_arena = (uint8_t*)malloc(NPU_RUN_ARENA_SIZE);
    CHECK(cpu_arena != NULL, "cpu arena alloc failed");
    ln_engine_set_arena(eng, 0, MEM_CPU_RAM, cpu_arena, NPU_RUN_ARENA_SIZE);

    uint8_t* npu_arena = (uint8_t*)malloc(NPU_RUN_ARENA_SIZE);
    CHECK(npu_arena != NULL, "npu arena alloc failed");
    ln_engine_set_arena(eng, 1, MEM_NPU_RAM, npu_arena, NPU_RUN_ARENA_SIZE);

    /* 10d. Prepare（含 HAL init + tensor plan） */
    ln_status_t st = ln_engine_prepare(eng);
    CHECK_OK(st, "ln_engine_prepare failed (NPU run)");

    /* 10e. 验证 HAL 驱动已初始化 */
    {
        ln_hal_npu_driver_t* drv = ln_hal_npu_find_by_blob(
            eng->npu_blobs, eng->num_npu_blobs, 0);
        CHECK(drv != NULL, "find_by_blob(0) returned NULL — compatible mismatch?");
        if (drv) {
            CHECK(drv->initialized, "NPU driver not initialized after prepare");
            printf("  NPU driver '%s' initialized: compatible='%s'\n",
                   drv->api->name, drv->compatible);
        }
    }

    /* 10f. Run — 执行 OP_NPU_DELEGATE + OP_ADD */
    st = ln_engine_run(eng);
    CHECK_OK(st, "ln_engine_run failed with NPU delegate");

    /* 10g. 验证输出 tensor 可访问 */
    void* out = ln_get_output(eng, 0);
    CHECK(out != NULL, "ln_get_output(0) returned NULL after run");

    printf("  NPU delegate run: PASSED (prepare + run complete)\n");

    /* cleanup */
    ln_engine_done(eng);
    eng->runtime = NULL;
    free(rt);
    free(cpu_arena);
    free(npu_arena);
}

/* =========================================================
 * 11. 整体总结
 * ========================================================= */
static void summary(const ln_engine_t* eng)
{
    printf("\n========================================\n");
    printf("  MODEL LIFECYCLE SUMMARY\n");
    printf("========================================\n");
    printf("  num_steps:    %u\n", eng->num_steps);
    printf("  num_tensors:  %u\n", eng->num_tensors);
    printf("  num_inputs:   %u\n", eng->num_inputs);
    printf("  num_outputs:  %u\n", eng->num_outputs);
    printf("  num_npu_blobs:%u\n", eng->num_npu_blobs);
    printf("  num_devices:  %u\n", eng->num_devices);
    printf("  params_size:  %u\n", (uint32_t)(eng->params_blob ? 0 : 0)); /* not tracked directly */
    printf("  custom_names_size: %u\n", eng->custom_names_size);
    printf("\n");

    /* 打印模型结构 */
    printf("  Op sequence:\n");
    for (uint16_t i = 0; i < eng->num_steps && i < 20; i++) {
        const ln_op_step_t* s = &eng->plan[i];
        printf("    [%2u] %-14s in=[%d,%d,%d,%d] out=[%d,%d,%d,%d]",
               i, opcode_name(s->opcode),
               s->input_ids[0], s->input_ids[1], s->input_ids[2], s->input_ids[3],
               s->output_ids[0], s->output_ids[1], s->output_ids[2], s->output_ids[3]);
        if (s->opcode == OP_NPU_DELEGATE)
            printf(" npu_blob=%u", s->npu_blob_idx);
        if (s->param_size > 0)
            printf(" param=%uB", s->param_size);
        printf("\n");
    }
    if (eng->num_steps > 20)
        printf("    ... and %u more steps\n", eng->num_steps - 20);

    printf("\n  Tensor table (first 10):\n");
    for (uint16_t i = 0; i < eng->num_tensors && i < 10; i++) {
        const ln_tensor_desc_t* t = &eng->tensor_descs[i];
        printf("    [%2u] %-6s shape=[%d,%d,%d,%d] const=%d mem=%u req=%u\n",
               i, dtype_name(t->dtype),
               t->shape[0], t->shape[1], t->shape[2], t->shape[3],
               t->is_constant, t->mem_space, t->required_bytes);
    }
    if (eng->num_tensors > 10)
        printf("    ... and %u more tensors\n", eng->num_tensors - 10);
}

/* =========================================================
 * main
 * ========================================================= */
int main(int argc, char* argv[])
{
    const char* ln_path = (argc > 1) ? argv[1]
                         : "../kernel/pc/tools/test_model.ln";

    printf("=== LightNet .ln → Runtime Lifecycle Verification ===\n");
    printf("Model: %s\n\n", ln_path);

    /* ── Load ── */
    size_t file_size = 0;
    uint8_t* data = load_file(ln_path, &file_size);
    if (!data) {
        fprintf(stderr, "[FATAL] Cannot load model\n");
        return 1;
    }
    printf("Loaded: %zu bytes\n\n", file_size);

    const ln_model_header_t* hdr = (const ln_model_header_t*)data;

    /* ── Phase 1: Raw binary verification (no engine) ── */
    verify_header(data, file_size, hdr);

    const ln_op_step_t* steps =
        (const ln_op_step_t*)(data + hdr->steps_offset);
    const ln_tensor_desc_t* tensors =
        (const ln_tensor_desc_t*)(data + hdr->tensors_offset);

    verify_steps(hdr, steps);
    verify_tensors(hdr, tensors);
    verify_bidirectional_refs(hdr, steps, tensors);
    verify_npu_blobs(data, file_size, hdr);
    verify_devices(data, hdr);
    verify_graph_io(hdr, tensors);

    /* ── Phase 2: Runtime engine verification ── */
    printf("\n━━━ Runtime Engine Phase ━━━\n");

    ln_engine_t eng;
    memset(&eng, 0, sizeof(eng));
    ln_status_t st = ln_engine_init(&eng, data, (uint32_t)file_size);
    CHECK_OK(st, "ln_engine_init failed");

    /* Verify engine fields match header */
    CHECK(eng.num_steps   == hdr->num_steps,
          "eng.num_steps(%u) != hdr->num_steps(%u)", eng.num_steps, hdr->num_steps);
    CHECK(eng.num_tensors == hdr->num_tensors,
          "eng.num_tensors(%u) != hdr->num_tensors(%u)", eng.num_tensors, hdr->num_tensors);
    CHECK(eng.num_inputs  == hdr->num_inputs,
          "eng.num_inputs(%u) != hdr->num_inputs(%u)", eng.num_inputs, hdr->num_inputs);
    CHECK(eng.num_outputs == hdr->num_outputs,
          "eng.num_outputs(%u) != hdr->num_outputs(%u)", eng.num_outputs, hdr->num_outputs);
    CHECK(eng.num_npu_blobs == hdr->num_npu_blobs,
          "eng.num_npu_blobs(%u) != hdr->num_npu_blobs(%u)",
          eng.num_npu_blobs, hdr->num_npu_blobs);

    /* Engine input/output IDs match header */
    for (uint16_t i = 0; i < hdr->num_inputs; i++) {
        CHECK(eng.input_ids[i] == hdr->input_ids[i],
              "eng.input_ids[%u]=%d != hdr->input_ids[%u]=%d",
              i, eng.input_ids[i], i, hdr->input_ids[i]);
    }
    printf("  Engine init: all fields match header\n");

    /* NPU blob API verification */
    verify_npu_blob_api(&eng);

    /* Memory planning verification */
    verify_memory_planning(&eng, hdr);

    /* Summary */
    summary(&eng);

    /* ── Phase 3: NPU Delegate Run (完整端到端) ── */
    printf("\n━━━ NPU Delegate Run Phase ━━━\n");
    {
        ln_engine_t eng_run;
        memset(&eng_run, 0, sizeof(eng_run));
        ln_status_t st2 = ln_engine_init(&eng_run, data, (uint32_t)file_size);
        CHECK_OK(st2, "ln_engine_init failed (Phase 3)");
        CHECK(eng_run.num_npu_blobs == hdr->num_npu_blobs,
              "Phase 3: num_npu_blobs mismatch");
        verify_npu_delegate_run(&eng_run);
        /* eng_run is cleaned up inside verify_npu_delegate_run */
    }

    /* ── Cleanup ── */
    ln_engine_done(&eng);
    free(data);

    /* ── Final result ── */
    printf("\n========================================\n");
    if (g_failures == 0) {
        printf("  RESULT: ALL CHECKS PASSED — .ln → runtime lifecycle is CONSISTENT\n");
    } else {
        printf("  RESULT: %d FAILURE(S) — lifecycle is BROKEN\n", g_failures);
    }
    printf("========================================\n");

    return g_failures > 0 ? 1 : 0;
}
