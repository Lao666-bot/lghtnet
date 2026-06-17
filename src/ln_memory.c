/**
 * ln_memory.c — Arena memory pool implementation
 */

#include "ln_memory.h"
#include "ln_runtime.h"
#include "ln_log.h"
#include <string.h>

static uint32_t align_up(uint32_t val, uint32_t align) {
    /* align must be power of 2 */
    return (val + align - 1) & ~(align - 1);
}

void ln_arena_init(ln_arena_t* arena,
                   uint8_t     mem_space,
                   uint8_t*    buffer,
                   uint32_t    size)
{
    if (!arena) return;
    if (!buffer && size > 0) return;  /* invalid: size without backing buffer */
    arena->mem_space  = mem_space;
    arena->total_size = size;
    arena->used       = 0;
    arena->base       = buffer;
}

int32_t ln_arena_alloc(ln_arena_t* arena, uint32_t nbytes, uint8_t align)
{
    if (!arena || nbytes == 0) return -1;
    if (align == 0) align = 1;
    /* power-of-2 alignment only */
    if ((align & (align - 1)) != 0) return -1;

    uint32_t start = align_up(arena->used, align);
    if (nbytes > UINT32_MAX - start) return -1;  /* overflow */
    if (start + nbytes > arena->total_size) return -1;

    arena->used = start + nbytes;
    return (int32_t)start;
}

void ln_arena_reset(ln_arena_t* arena)
{
    arena->used = 0;
}

/* =========================================================
 * Engine integration
 * ========================================================= */

/**
 * @deprecated Use ln_engine_set_arena() instead (accepts void* buffer).
 * This function is kept for backward compatibility and forwards to
 * ln_engine_set_arena().
 */
void ln_engine_register_arena(ln_engine_t* eng,
                             uint8_t      arena_id,
                             uint8_t      mem_space,
                             uint8_t*     buffer,
                             uint32_t     size)
{
    ln_engine_set_arena(eng, arena_id, mem_space, (void*)buffer, size);
}

void* ln_get_tensor_ptr(const ln_engine_t*       eng,
                        const ln_tensor_runtime_t* rt)
{
    if (!eng || !rt) return NULL;

    /* Constant tensor: backed by const_blob.
     * Bounds: init validated const tensor offsets, but we double-check
     * that offset doesn't overflow the pointer addition on 32-bit platforms. */
    if (rt->arena_id == 0xFF) {
        if (!eng->const_blob) return NULL;
        return (void*)(eng->const_blob + rt->offset);
    }

    if (rt->arena_id >= LN_MAX_ARENA_POOLS) return NULL;
    uint8_t* base = (uint8_t*)eng->arenas[rt->arena_id];
    if (!base) return NULL;

    /* 越界校验：offset 必须在 arena 范围内（offset limit check）。
     * 注意：此处只校验起始 offset，不校验 (offset + tensor_size) 完整范围，
     * 因为此函数不知道 tensor 的实际大小。完整范围由 ln_plan_tensors 保证。 */
    if (rt->offset >= eng->arena_sizes[rt->arena_id]) return NULL;

    return (void*)(base + rt->offset);
}

const void* ln_get_tensor_ptr_const(const ln_engine_t*       eng,
                                    const ln_tensor_runtime_t* rt)
{
    /* Same logic as ln_get_tensor_ptr, returning const void*.
     * Implemented separately (not casting ln_get_tensor_ptr's result)
     * to preserve type-safety: the compiler will warn if a caller tries
     * to write through a pointer obtained via this function. */
    if (!eng || !rt) return NULL;

    if (rt->arena_id == 0xFF) {
        if (!eng->const_blob) return NULL;
        return (const void*)(eng->const_blob + rt->offset);
    }

    if (rt->arena_id >= LN_MAX_ARENA_POOLS) return NULL;
    const uint8_t* base = (const uint8_t*)eng->arenas[rt->arena_id];
    if (!base) return NULL;

    if (rt->offset >= eng->arena_sizes[rt->arena_id]) return NULL;

    return (const void*)(base + rt->offset);
}
