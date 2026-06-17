/**
 * ln_runtime.c — LightNet Inference Runtime v3
 *
 * v3 变化：
 *   - ln_engine_eval() 可反复调用（prepare 一次后多次推理）
 *   - ln_engine_prepare() 设置 prepared=1，eval 检查状态避免误用
 */

#include "ln_runtime.h"
#include "ln_hal_npu.h"
#include "ln_log.h"
#include <string.h>

/* =========================================================
 * 1. Model loading & header parsing (v2)
 * ========================================================= */

ln_status_t ln_engine_init(ln_engine_t*   eng,
                           const uint8_t* model_data,
                           uint32_t       model_size)
{
    if (!eng || !model_data) return LN_ERR_BAD_PARAM;

    /*
     * ARM 对齐要求：model_data 必须 4 字节对齐。
     * 如果缓冲区未对齐，ln_op_step_t / ln_tensor_desc_t 中的 uint32_t/float
     * 字段在部分 ARM 核（Cortex-M0/M0+）上触发 HardFault。
     * 
     * 典型场景：.ln 文件通过 FATFS 读取到栈上的 uint8_t buffer，
     * 栈可能仅 1 字节对齐 → 必须使用 static uint8_t 或 __attribute__((aligned(4)))。
     * 
     * 如果确实无法保证上层对齐，可在此处做一次 memcpy 到对齐缓冲区。
     */
#if defined(__arm__) || defined(__aarch64__)
    if (((uintptr_t)model_data & 3u) != 0u)
        return LN_ERR_BAD_PARAM;  /* buffer not 4-byte aligned */
#endif

    if (model_size < sizeof(ln_model_header_t))
        return LN_ERR_BAD_PARAM;

    const ln_model_header_t* hdr = (const ln_model_header_t*)model_data;

    if (hdr->magic != LN_MAGIC)
        return LN_ERR_BAD_MAGIC;

    /* ── 段偏移量越界校验（防御恶意/损坏的 .ln 文件）── */
    #define CHECK_SEGMENT(field, count, elem_size) do { \
        uint32_t _off = hdr->field; \
        uint32_t _cnt = hdr->count; \
        uint32_t _sz  = (_cnt) * (uint32_t)(elem_size); \
        if (_sz / (uint32_t)(elem_size) != _cnt) return LN_ERR_RANGE; \
        if (_off > model_size) return LN_ERR_RANGE; \
        if (_off + _sz > model_size || _off + _sz < _off) return LN_ERR_RANGE; \
    } while(0)

    CHECK_SEGMENT(steps_offset,   num_steps,   sizeof(ln_op_step_t));
    CHECK_SEGMENT(tensors_offset, num_tensors, sizeof(ln_tensor_desc_t));
    CHECK_SEGMENT(params_offset,  params_size, 1);

    if (hdr->custom_names_size > 0) {
        if (hdr->custom_names_offset > model_size)
            return LN_ERR_RANGE;
        if (hdr->custom_names_offset + hdr->custom_names_size > model_size ||
            hdr->custom_names_offset + hdr->custom_names_size < hdr->custom_names_offset)
            return LN_ERR_RANGE;
    }

    #undef CHECK_SEGMENT

    /* v3: 使用 header 中的偏移量验证文件大小 */
    if (hdr->const_offset > UINT32_MAX - hdr->consts_size)
        return LN_ERR_RANGE;  /* 溢出 */
    {
        uint32_t min_size = hdr->const_offset + hdr->consts_size;
        if (model_size < min_size)
            return LN_ERR_BAD_PARAM;
    }

    /* 使用 header 中的偏移量直接定位各段（已对齐到 LN_FILE_ALIGN）*/
    eng->plan         = (const ln_op_step_t*)(model_data + hdr->steps_offset);
    eng->tensor_descs = (const ln_tensor_desc_t*)(model_data + hdr->tensors_offset);
    eng->params_blob  = model_data + hdr->params_offset;

    eng->custom_names_blob = (hdr->custom_names_size > 0)
                             ? (const char*)(model_data + hdr->custom_names_offset)
                             : NULL;
    eng->custom_names_size = hdr->custom_names_size;

    eng->const_blob   = (hdr->consts_size > 0)
                        ? (model_data + hdr->const_offset)
                        : NULL;

    /* v2.3: 内存复用计划（PC 预计算 arena offset） */
    eng->plan_offsets = NULL;
    if (hdr->plan_offset > 0) {
        /* Overflow check on count * sizeof(uint32_t) */
        if (hdr->num_tensors > UINT32_MAX / sizeof(uint32_t))
            return LN_ERR_RANGE;
        uint32_t plan_size = (uint32_t)hdr->num_tensors * sizeof(uint32_t);
        if (hdr->plan_offset > model_size)
            return LN_ERR_RANGE;
        if (hdr->plan_offset + plan_size > model_size ||
            hdr->plan_offset + plan_size < hdr->plan_offset)
            return LN_ERR_RANGE;
        eng->plan_offsets = (const uint32_t*)(model_data + hdr->plan_offset);
    }

    /* v2.2: 设备表（模型自描述，用于校验运行时硬件一致性） */
    eng->devices     = NULL;
    eng->num_devices = 0;

    if (hdr->num_devices > 0 || hdr->devices_offset > 0) {
        /* 一致性：两者必须同时为 0 或同时非 0 */
        if (hdr->num_devices == 0 || hdr->devices_offset == 0)
            return LN_ERR_BAD_PARAM;

        /* 偏移量对齐校验（64 字节段对齐或至少 4 字节） */
        if ((hdr->devices_offset & 3u) != 0u)
            return LN_ERR_BAD_PARAM;

        /* 边界校验：offset + size 不超过文件大小 */
        uint32_t table_size = (uint32_t)hdr->num_devices * sizeof(ln_device_info_t);
        if (table_size / sizeof(ln_device_info_t) != hdr->num_devices)
            return LN_ERR_RANGE;  /* 乘法溢出 */
        if (hdr->devices_offset + table_size > model_size)
            return LN_ERR_RANGE;  /* 超出文件范围 */

        eng->num_devices = hdr->num_devices;
        eng->devices = (const ln_device_info_t*)(model_data + hdr->devices_offset);
    }

    eng->num_steps   = hdr->num_steps;
    eng->num_tensors = hdr->num_tensors;
    eng->num_inputs  = hdr->num_inputs;
    eng->num_outputs = hdr->num_outputs;

    /* v2.4: NPU delegate blobs */
    eng->npu_blobs     = NULL;
    eng->num_npu_blobs = 0;

    if (hdr->num_npu_blobs > 0 && hdr->npu_blobs_offset > 0) {
        /* 一致性校验 */
        if ((hdr->npu_blobs_offset & 3u) != 0u)
            return LN_ERR_BAD_PARAM;  /* offset not 4-byte aligned */

        /* 边界校验：entries 在文件范围内 */
        uint32_t entries_size = (uint32_t)hdr->num_npu_blobs * sizeof(ln_npu_blob_entry_t);
        if (entries_size / sizeof(ln_npu_blob_entry_t) != hdr->num_npu_blobs)
            return LN_ERR_RANGE;  /* 乘法溢出 */
        if (hdr->npu_blobs_offset + entries_size > model_size)
            return LN_ERR_RANGE;  /* 超出文件范围 */

        /* 校验每个 blob 的数据区域也在文件范围内 */
        const ln_npu_blob_entry_t* entries =
            (const ln_npu_blob_entry_t*)(model_data + hdr->npu_blobs_offset);
        for (uint16_t i = 0; i < hdr->num_npu_blobs; i++) {
            uint32_t data_abs = hdr->npu_blobs_offset + entries[i].blob_offset;
            uint32_t data_end = data_abs + entries[i].blob_size;
            if (data_end < data_abs) return LN_ERR_RANGE;  /* overflow */
            if (data_end > model_size) return LN_ERR_RANGE; /* beyond file */
        }

        eng->npu_blobs     = entries;
        eng->num_npu_blobs = hdr->num_npu_blobs;
    }

    /* Copy graph-level input/output IDs from header.
     * The on-disk header currently reserves 4 slots for input_ids/output_ids.
     * Avoid reading past the header if LN_MAX_SERIAL_IO_SLOTS was changed.
     */
    size_t hdr_io_slots = sizeof(hdr->input_ids) / sizeof(hdr->input_ids[0]);
    size_t copy_slots = (hdr_io_slots < LN_MAX_IO_SLOTS) ? hdr_io_slots : LN_MAX_IO_SLOTS;
    for (size_t i = 0; i < copy_slots; i++) {
        eng->input_ids[i]  = hdr->input_ids[i];
        eng->output_ids[i] = hdr->output_ids[i];
    }
    for (size_t i = copy_slots; i < LN_MAX_IO_SLOTS; i++) {
        eng->input_ids[i]  = -1;
        eng->output_ids[i] = -1;
    }

    eng->runtime            = NULL;
    eng->custom_kernels     = NULL;
    eng->num_custom_kernels = 0;
    eng->max_custom_kernels = 0;

    LN_INF("init", "model loaded: %u steps, %u tensors, %u devices, %u blobs",
           hdr->num_steps, hdr->num_tensors, hdr->num_devices, hdr->num_npu_blobs);

    memset(eng->kernel_table, 0, sizeof(eng->kernel_table));
    memset(eng->arenas,      0, sizeof(eng->arenas));
    memset(eng->arena_sizes,  0, sizeof(eng->arena_sizes));
    memset(eng->arena_mem_spaces, 0, sizeof(eng->arena_mem_spaces));

    /*
     * 常量区逐条校验：确保每个 constant tensor 的 const_offset + const_size
     * 在 const_blob 范围内，防止越界访问。
     */
    if (eng->const_blob) {
        for (uint16_t i = 0; i < eng->num_tensors; i++) {
            const ln_tensor_desc_t* desc = &eng->tensor_descs[i];
            if (!desc->is_constant) continue;
            uint32_t end = desc->const_offset + desc->const_size;
            if (end < desc->const_offset)   return LN_ERR_RANGE;  /* overflow */
            if (end > hdr->consts_size)     return LN_ERR_RANGE;  /* beyond blob */
        }
    }

    return LN_OK;
}

/* =========================================================
 * 2. Arena setup
 * ========================================================= */

void ln_engine_set_arena(ln_engine_t* eng,
                         uint8_t      arena_id,
                         uint8_t      mem_space,
                         void*        buffer,
                         uint32_t     size)
{
    if (!eng || arena_id >= LN_MAX_ARENA_POOLS) return;
    eng->arenas[arena_id]           = buffer;
    eng->arena_sizes[arena_id]       = size;
    eng->arena_mem_spaces[arena_id]  = mem_space;

    LN_DBG("arena", "arena[%u] = %p, %u B, mem_space=%u",
           arena_id, buffer, size, mem_space);  /* 记录 mem_space 用于校验 */
}

/* =========================================================
 * 3. Kernel registration
 * ========================================================= */

void ln_engine_set_custom_kernels(ln_engine_t*       eng,
                                    ln_custom_kernel_t*  buf,
                                    uint16_t              max)
{
    if (!eng || !buf) return;
    if (max == 0 || max > LN_MAX_CUSTOM_KERNELS) return;
    eng->custom_kernels     = buf;
    eng->num_custom_kernels = 0;
    eng->max_custom_kernels = max;
}

void ln_register_kernel(ln_engine_t*     eng,
                        ln_opcode_t      opcode,
                        ln_device_id_t   device,
                        ln_kernel_func_t func)
{
    if (!eng || opcode >= LN_MAX_OPCODES) return;
    (void)device;
    eng->kernel_table[opcode] = func;
}

void ln_register_custom_kernel(ln_engine_t*     eng,
                               const char*      name,
                               ln_kernel_func_t func)
{
    if (!eng || !name || !eng->custom_kernels) return;
    if (eng->num_custom_kernels >= eng->max_custom_kernels) return;

    ln_custom_kernel_t* ck = &eng->custom_kernels[eng->num_custom_kernels];
    strncpy(ck->name, name, LN_MAX_CUSTOM_NAME - 1);
    ck->name[LN_MAX_CUSTOM_NAME - 1] = '\0';
    ck->func = func;
    eng->num_custom_kernels++;
}

static ln_kernel_func_t find_custom_kernel(const ln_engine_t* eng,
                                           const char* name)
{
    if (!eng || !eng->custom_kernels || !name) return NULL;
    for (uint16_t i = 0; i < eng->num_custom_kernels; i++) {
        if (strcmp(eng->custom_kernels[i].name, name) == 0)
            return eng->custom_kernels[i].func;
    }
    return NULL;
}

/* =========================================================
 * 4. Memory planner — v2.3: device-table driven arena mapping
 * ========================================================= */

/** 从模型自带的设备表查找 mem_space → arena_id 映射 */
static uint8_t find_arena_id(const ln_engine_t* eng, uint8_t mem_space)
{
    if (eng->devices && eng->num_devices > 0) {
        for (uint16_t d = 0; d < eng->num_devices; d++) {
            if (eng->devices[d].mem_space == mem_space)
                return eng->devices[d].arena_id;
        }
    }
    /* 回退：legacy 固定映射 */
    switch (mem_space) {
        case MEM_NPU_RAM: return 1;
        case MEM_DDR:     return 2;
        default:          return 0;
    }
}

ln_status_t ln_plan_tensors(ln_engine_t* eng)
{
    if (!eng || !eng->runtime) return LN_ERR_BAD_PARAM;

    /*
     * v2.3: 若 PC 编译器预计算了内存复用计划（plan_offsets），
     * 直接使用预计算的 offset，不做 sequential 分配。
     * 否则回退到顺序 bump allocator（legacy 兼容）。
     */
    if (eng->plan_offsets) {
        for (uint16_t i = 0; i < eng->num_tensors; i++) {
            const ln_tensor_desc_t* desc = &eng->tensor_descs[i];
            if (desc->is_constant) {
                eng->runtime[i].arena_id = 0xFF;
                eng->runtime[i].offset   = ln_desc_const_offset(desc);
                continue;
            }
            uint8_t arena_id = find_arena_id(eng, desc->mem_space);
            uint32_t plan_off = eng->plan_offsets[i];
            uint32_t tensor_size = ln_desc_required_bytes(desc);
            if (arena_id >= LN_MAX_ARENA_POOLS) return LN_ERR_RANGE;
            if (!eng->arenas[arena_id]) return LN_ERR_NULL_PTR;
            if (tensor_size > UINT32_MAX - plan_off)
                return LN_ERR_RANGE;  /* overflow */
            if (plan_off + tensor_size > eng->arena_sizes[arena_id])
                return LN_ERR_OOM;
            eng->runtime[i].arena_id = arena_id;
            eng->runtime[i].offset   = plan_off;
        }
        return LN_OK;
    }

    /* --- Legacy: sequential bump allocator --- */
    uint32_t used[LN_MAX_ARENA_POOLS];
    for (int a = 0; a < LN_MAX_ARENA_POOLS; a++) used[a] = 0;

    for (uint16_t i = 0; i < eng->num_tensors; i++) {
        const ln_tensor_desc_t* desc = &eng->tensor_descs[i];

        if (desc->is_constant) {
            eng->runtime[i].arena_id = 0xFF;
            eng->runtime[i].offset   = ln_desc_const_offset(desc);
            continue;
        }

        uint32_t tensor_size = ln_desc_required_bytes(desc);
        if (tensor_size == 0) {
            /* Safe: use memcpy-based accessor for packed struct shape */
            int32_t shape[LN_MAX_TENSOR_DIM];
            ln_desc_get_shape(desc, shape);
            uint32_t numel = 1;
            for (int d = 0; d < LN_MAX_TENSOR_DIM; d++) {
                if (shape[d] <= 0) break;
                uint64_t new_numel = (uint64_t)numel * (uint32_t)shape[d];
                if (new_numel > UINT32_MAX) return LN_ERR_RANGE;
                numel = (uint32_t)new_numel;
            }
            uint32_t elem_size = (uint32_t)ln_dtype_bytes(desc->dtype);
            if (elem_size == 0) elem_size = 4;

            if (numel == 0 || numel > UINT32_MAX / elem_size)
                return LN_ERR_RANGE;

            tensor_size = numel * elem_size;
        }

        /* ── 设备表驱动的 arena 映射 ── */
        uint8_t arena_id = find_arena_id(eng, desc->mem_space);
        if (arena_id >= LN_MAX_ARENA_POOLS) return LN_ERR_RANGE;

        /* 校验 arena mem_space 与 tensor mem_space 一致
         * 仅在两方都有明确设置（非 MEM_UNKNOWN/0）时才检查 */
        if (eng->arena_mem_spaces[arena_id] != MEM_UNKNOWN &&
            desc->mem_space != MEM_UNKNOWN &&
            eng->arena_mem_spaces[arena_id] != desc->mem_space) {
            return LN_ERR_BAD_PARAM;  /* arena/tensor mem_space mismatch */
        }

        uint8_t* arena_base = (uint8_t*)eng->arenas[arena_id];
        uint32_t arena_size = eng->arena_sizes[arena_id];
        if (!arena_base)   return LN_ERR_NULL_PTR;
        if (arena_size == 0) return LN_ERR_RANGE;

        /* overflow check on offset + tensor_size */
        uint32_t offset = (used[arena_id] + 3) & ~3u;
        if (offset + tensor_size < offset) return LN_ERR_OOM;  /* overflow */
        if (offset + tensor_size > arena_size) return LN_ERR_OOM;

        eng->runtime[i].arena_id = arena_id;
        eng->runtime[i].offset   = offset;
        used[arena_id] = offset + tensor_size;
    }

    return LN_OK;
}

/* =========================================================
 * 5. MemCopy insertion (stub)
 * ========================================================= */

ln_status_t ln_insert_memcopies(ln_engine_t* eng)
{
    (void)eng;
    return LN_OK;
}

/* =========================================================
 * 6. Prepare
 * ========================================================= */

ln_status_t ln_engine_prepare(ln_engine_t* eng)
{
    if (!eng) return LN_ERR_BAD_PARAM;
    if (!eng->runtime) return LN_ERR_NULL_PTR;
    if (!eng->tensor_descs) return LN_ERR_NULL_PTR;

    /*
     * Arena 基址对齐检查：若 buffer 不是 4 字节对齐，
     * (base + offset) 在 Cortex-M0/M0+ 上会触发 HardFault。
     * 必须在 prepare 时拒绝，因为 set_arena 可能在 init 之前调用。
     */
#ifdef __arm__
    for (int a = 0; a < LN_MAX_ARENA_POOLS; a++) {
        if (eng->arenas[a] && ((uintptr_t)eng->arenas[a] & 3u) != 0u)
            return LN_ERR_BAD_PARAM;  /* arena not 4-byte aligned */
    }
#endif

    /*
     * 设备表校验（v2.3）：模型自带 arena_id，无需硬编码映射。
     */
    if (eng->devices && eng->num_devices > 0) {
        for (uint16_t d = 0; d < eng->num_devices; d++) {
            const ln_device_info_t* dev = &eng->devices[d];
            if (!dev->available) continue;

            uint8_t aid = dev->arena_id;  /* 模型自带的 arena 映射 */
            if (aid >= LN_MAX_ARENA_POOLS) return LN_ERR_BAD_PARAM;

            if (!eng->arenas[aid])
                return LN_ERR_BAD_PARAM;

            if (eng->arena_sizes[aid] < ln_dev_mem_size(dev))
                return LN_ERR_BAD_PARAM;
        }
    }

    if (!eng->arenas[0]) return LN_ERR_NULL_PTR;  /* at least CPU arena */

    /* v2.4: 初始化 NPU HAL（遍历 device_table，匹配已注册的驱动） */
    {
        ln_status_t st = ln_hal_npu_init_all(eng->devices, eng->num_devices);
        if (st != LN_OK) return st;
    }

    ln_status_t st = ln_plan_tensors(eng);
    if (st != LN_OK) return st;

    st = ln_insert_memcopies(eng);
    if (st != LN_OK) return st;

    eng->prepared = 1;
    LN_INF("prepare", "engine ready: %u arenas configured", LN_MAX_ARENA_POOLS);

    return LN_OK;
}

/* =========================================================
 * 7. Core execution helpers
 * ========================================================= */

/**
 * Build I/O pointer arrays from op_step → runtime tensor IDs.
 * Shared by both NPU delegate and generic kernel paths.
 */
static void build_io_arrays(const ln_engine_t*   eng,
                            const ln_op_step_t*   step,
                            void*                 inputs[LN_MAX_IO_SLOTS],
                            void*                 outputs[LN_MAX_IO_SLOTS])
{
    for (int s = 0; s < LN_MAX_SERIAL_IO_SLOTS; s++) {
        int16_t tid = step->input_ids[s];
        if (tid >= 0 && (uint16_t)tid < eng->num_tensors && eng->runtime)
            inputs[s] = ln_get_tensor_ptr((ln_engine_t*)eng, &eng->runtime[tid]);
        tid = step->output_ids[s];
        if (tid >= 0 && (uint16_t)tid < eng->num_tensors && eng->runtime)
            outputs[s] = ln_get_tensor_ptr((ln_engine_t*)eng, &eng->runtime[tid]);
    }
}

/**
 * Execute an NPU delegate step:
 *   find HAL driver → load blob (idempotent) → build I/O → invoke.
 */
static ln_status_t execute_npu_delegate(ln_engine_t*       eng,
                                        const ln_op_step_t* step)
{
    if (step->npu_blob_idx >= eng->num_npu_blobs)
        return LN_ERR_RANGE;

    /* 1. 查找匹配的 HAL 驱动（compatible 匹配） */
    ln_hal_npu_driver_t* drv = ln_hal_npu_find_by_blob(
        eng->npu_blobs,
        eng->num_npu_blobs,
        step->npu_blob_idx);
    if (!drv || !drv->initialized)
        return LN_ERR_NO_KERNEL;

    /* 2. 从 .ln 的 npu_blobs 段获取 blob 数据（XIP from Flash） */
    uint32_t        blob_size = 0;
    const uint8_t*  blob_data = ln_get_npu_blob_data(
        eng, step->npu_blob_idx, &blob_size);
    if (!blob_data)
        return LN_ERR_RANGE;

    /* 3. 加载 blob（幂等，驱动内部跳过重复加载） */
    if (drv->api && drv->api->load_blob) {
        ln_status_t st = drv->api->load_blob(
            (ln_hal_npu_ctx_t*)drv->ctx,
            blob_data,
            blob_size);
        if (st != LN_OK) return st;
    }

    /* 4. 构建 I/O 并调用 HAL invoke */
    if (!drv->api || !drv->api->invoke)
        return LN_ERR_NO_KERNEL;

    void* inputs[LN_MAX_IO_SLOTS]  = {NULL};
    void* outputs[LN_MAX_IO_SLOTS] = {NULL};
    build_io_arrays(eng, step, inputs, outputs);

    return drv->api->invoke(
        (ln_hal_npu_ctx_t*)drv->ctx,
        (void* const*)inputs,
        (void* const*)outputs);
}

/**
 * Execute a generic kernel step:
 *   resolve kernel (table + custom fallback) → build I/O → call kernel.
 */
static ln_status_t execute_generic_kernel(ln_engine_t*       eng,
                                          const ln_op_step_t* step)
{
    ln_kernel_func_t kernel = eng->kernel_table[step->opcode];

    /* OP_CUSTOM 或 kernel_table 未命中 → 从 custom_kernels 表查找 */
    if (step->opcode == OP_CUSTOM || !kernel) {
        const char* cname = NULL;
        if (eng->custom_names_blob && step->custom_name_len > 0) {
            /* 校验 custom_name_offset 不越界 */
            if (step->custom_name_offset > UINT32_MAX - step->custom_name_len)
                return LN_ERR_RANGE;
            if (step->custom_name_offset + step->custom_name_len > eng->custom_names_size)
                return LN_ERR_RANGE;
            cname = eng->custom_names_blob + step->custom_name_offset;
        }
        kernel = find_custom_kernel(eng, cname ? cname : "");
    }

    if (!kernel) return LN_ERR_NO_KERNEL;

    void* inputs[LN_MAX_IO_SLOTS]  = {NULL};
    void* outputs[LN_MAX_IO_SLOTS] = {NULL};
    build_io_arrays(eng, step, inputs, outputs);

    kernel(eng,
           step,
           (void* const*)inputs,
           (void* const*)outputs,
           eng->params_blob ? eng->params_blob + step->param_offset : NULL);

    return LN_OK;
}

/* =========================================================
 * 8. Core execution loop
 * ========================================================= */

/**
 * Eval: execute one inference pass using pre-planned tensors.
 * Can be called repeatedly after prepare() without re-planning memory.
 *
 * Inputs must be filled via ln_get_input() before each call.
 * Outputs are overwritten each time.
 */
ln_status_t ln_engine_eval(ln_engine_t* eng)
{
    if (!eng) return LN_ERR_BAD_PARAM;
    if (!eng->prepared) return LN_ERR_BAD_PARAM;  /* must call prepare() first */

    LN_DBG("eval", "starting inference: %u steps", eng->num_steps);

    for (uint16_t i = 0; i < eng->num_steps; i++) {
        const ln_op_step_t* step = &eng->plan[i];

        if (step->opcode == OP_NOP) continue;
        if (step->opcode >= LN_MAX_OPCODES) {
            LN_ERR("eval", "bad opcode %u at step %u", step->opcode, i);
            return LN_ERR_BAD_OPCODE;
        }

        ln_status_t st = (step->opcode == OP_NPU_DELEGATE)
            ? execute_npu_delegate(eng, step)
            : execute_generic_kernel(eng, step);

        if (st != LN_OK) {
            LN_ERR("eval", "step %u failed: opcode=%u status=%d", i, step->opcode, st);
            return st;
        }
    }

    LN_DBG("eval", "inference complete: %u steps OK", eng->num_steps);
    return LN_OK;
}

/**
 * Run: single-shot inference (backward compatible).
 * If prepare() was not called, calls it automatically.
 * For repeated inference, use ln_engine_eval() directly.
 */
ln_status_t ln_engine_run(ln_engine_t* eng)
{
    if (!eng) return LN_ERR_BAD_PARAM;

    /* Auto-prepare if not already done */
    if (!eng->prepared) {
        ln_status_t st = ln_engine_prepare(eng);
        if (st != LN_OK) return st;
    }

    return ln_engine_eval(eng);
}

/**
 * Reset: mark engine as unprepared, allowing prepare() to be called again.
 * Doesn't free arenas or model data — just clears the prepared flag
 * and zeroes output tensors.
 */
void ln_engine_reset(ln_engine_t* eng)
{
    if (!eng || !eng->prepared) return;

    /* Zero output tensors */
    for (uint16_t i = 0; i < eng->num_outputs; i++) {
        void* out = ln_get_output(eng, (uint8_t)i);
        if (out) {
            int16_t tid = eng->output_ids[i];
            if (tid >= 0 && tid < (int16_t)eng->num_tensors) {
                const ln_tensor_desc_t* desc = &eng->tensor_descs[tid];
                uint32_t sz = ln_desc_required_bytes(desc);
                memset(out, 0, sz);
            }
        }
    }

    eng->prepared = 0;
}

/* =========================================================
 * 9. Cleanup
 * ========================================================= */

void ln_engine_done(ln_engine_t* eng)
{
    if (!eng) return;
    ln_hal_npu_shutdown_all();
    memset(eng, 0, sizeof(ln_engine_t));
}

/* =========================================================
 * 10. Tensor access helpers
 * ========================================================= */

void* ln_get_input(ln_engine_t* eng, uint8_t input_idx)
{
    if (!eng || input_idx >= eng->num_inputs || !eng->runtime) return NULL;
    int16_t tid = eng->input_ids[input_idx];
    if (tid < 0 || (uint16_t)tid >= eng->num_tensors) return NULL;
    return ln_get_tensor_ptr(eng, &eng->runtime[tid]);
}

void* ln_get_output(ln_engine_t* eng, uint8_t output_idx)
{
    if (!eng || output_idx >= eng->num_outputs || !eng->runtime) return NULL;
    int16_t tid = eng->output_ids[output_idx];
    if (tid < 0 || (uint16_t)tid >= eng->num_tensors) return NULL;
    return ln_get_tensor_ptr(eng, &eng->runtime[tid]);
}

void* ln_get_tensor(ln_engine_t* eng, int16_t tensor_id)
{
    if (!eng || tensor_id < 0 || (uint16_t)tensor_id >= eng->num_tensors)
        return NULL;
    return ln_get_tensor_ptr(eng, &eng->runtime[tensor_id]);
}

const ln_tensor_desc_t* ln_get_tensor_desc(const ln_engine_t* eng,
                                           int16_t            tensor_id)
{
    if (!eng || tensor_id < 0 || (uint16_t)tensor_id >= eng->num_tensors)
        return NULL;
    return &eng->tensor_descs[tensor_id];
}

/* =========================================================
 * 11. NPU Delegate blob access（v2.4）
 * ========================================================= */

const uint8_t* ln_get_npu_blob_data(const ln_engine_t* eng,
                                    uint16_t            blob_idx,
                                    uint32_t*           out_size)
{
    if (!eng || blob_idx >= eng->num_npu_blobs || !eng->npu_blobs)
        return NULL;

    const ln_npu_blob_entry_t* entry = &eng->npu_blobs[blob_idx];

    /* blob 数据位于 npu_blobs 段基址 + entry->blob_offset */
    const uint8_t* base = (const uint8_t*)entry;
    /* 注意：npu_blobs 段起始 = entry 数组基址（因为 entries 排在段首） */
    const uint8_t* segment_base = base - (uint32_t)(blob_idx * sizeof(ln_npu_blob_entry_t));

    if (out_size)
        *out_size = entry->blob_size;

    return segment_base + entry->blob_offset;
}

const char* ln_get_npu_blob_compatible(const ln_engine_t* eng,
                                       uint16_t            blob_idx)
{
    if (!eng || blob_idx >= eng->num_npu_blobs || !eng->npu_blobs)
        return NULL;
    return eng->npu_blobs[blob_idx].npu_compatible;
}
