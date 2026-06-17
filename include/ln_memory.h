/**
 * ln_memory.h — Arena memory pool manager for LightNet
 *
 * Design:
 *   - Zero dynamic allocation (no malloc/free)
 *   - Caller provides arena base pointers + sizes
 *   - Tensors are placed at offsets within arenas by the planner
 *   - Supports multiple memory pools (CPU_RAM, NPU_RAM, DDR, FLASH)
 *
 * Usage:
 *   ln_arena_t arena;
 *   uint8_t cpu_heap[64 * 1024];  // 64KB SRAM
 *   ln_arena_init(&arena, MEM_CPU_RAM, cpu_heap, sizeof(cpu_heap));
 *   ln_engine_set_arena(engine, 0, MEM_CPU_RAM, cpu_heap, sizeof(cpu_heap));
 */

#ifndef LN_MEMORY_H
#define LN_MEMORY_H

#include <stdint.h>
#include <stddef.h>
#include "ln_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================
 * Arena handle
 * ========================================================= */
typedef struct {
    uint8_t        mem_space;   /* ln_mem_space_t */
    uint8_t        _pad[3];
    uint32_t       total_size;  /* total bytes */
    uint32_t       used;        /* bytes allocated so far */
    uint8_t*       base;        /* caller-provided buffer */
} ln_arena_t;

/* =========================================================
 * Arena API
 * ========================================================= */

/** Initialize an arena with a caller-provided buffer */
void ln_arena_init(ln_arena_t* arena,
                   uint8_t     mem_space,
                   uint8_t*    buffer,
                   uint32_t    size);

/** Allocate `nbytes` from arena, aligned to `align` (power of 2).
 *  Returns offset within arena, or -1 if OOM. */
int32_t ln_arena_alloc(ln_arena_t* arena, uint32_t nbytes, uint8_t align);

/** Reset arena (free all allocations). */
void ln_arena_reset(ln_arena_t* arena);

/** Get pointer to a tensor given arena base + offset */
static inline void* ln_arena_get_ptr(const ln_arena_t* arena, uint32_t offset) {
    return (void*)(arena->base + offset);
}

/** Get remaining free bytes in arena */
static inline uint32_t ln_arena_free_space(const ln_arena_t* arena) {
    return arena->total_size - arena->used;
}

/* =========================================================
 * Multi-arena manager (used by engine)
 * ========================================================= */

/** @deprecated Use ln_engine_set_arena() (declared in ln_runtime.h) instead.
 *  This function accepts uint8_t* buffer for legacy compatibility.
 *  Forwards to ln_engine_set_arena() internally. */
void ln_engine_register_arena(ln_engine_t* eng,
                             uint8_t      arena_id,
                             uint8_t      mem_space,
                             uint8_t*     buffer,
                             uint32_t     size);

/** Get a writable pointer to a tensor from its runtime placement.
 *  Use ln_get_tensor_ptr_const() for read-only access. */
void* ln_get_tensor_ptr(const ln_engine_t*       eng,
                        const ln_tensor_runtime_t* rt);

/** Get a read-only pointer to a tensor from its runtime placement.
 *  Prefer this over ln_get_tensor_ptr() when the caller only needs read access. */
const void* ln_get_tensor_ptr_const(const ln_engine_t*       eng,
                                    const ln_tensor_runtime_t* rt);

#ifdef __cplusplus
}
#endif

#endif /* LN_MEMORY_H */
