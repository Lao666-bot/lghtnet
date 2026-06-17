/**
 * test_fvp_final.c — FVP Corstone-300 .ln 模型验证 (使用 ln_fvp_debug.h)
 *
 * FVP 启动参数: -C cpu0.semihosting-enable=1
 */

#include "ln_fvp_debug.h"

#define MODEL_BASE  ((const uint8_t*)0x31000000)
#define LN_MAGIC_V2 0x4C4E0002u

/* LightNet binary types */
typedef struct {
    uint32_t magic; uint32_t version; uint16_t num_steps;
    uint16_t num_tensors; uint32_t params_size; uint32_t consts_size;
    uint16_t num_inputs; uint16_t num_outputs;
    uint16_t custom_names_size; uint16_t flags;
    int16_t input_ids[4]; int16_t output_ids[4];
    uint32_t npu_blobs_offset; uint32_t plan_offset;
    uint16_t num_npu_blobs; uint16_t num_devices;
    uint32_t steps_offset; uint32_t tensors_offset;
    uint32_t params_offset; uint32_t _u[4];
} hdr_t;

typedef struct {
    char name[32]; char compat[32]; uint32_t size; uint32_t offset;
} blob_t;

typedef struct {
    int32_t shape[4]; uint8_t dtype; uint8_t mem_space;
    uint8_t is_const; uint8_t _pad;
    float scale; int32_t zero_point;
    uint32_t const_offset; uint32_t const_size; uint32_t required_bytes;
} td_t;

typedef struct {
    uint8_t opcode; uint8_t target_device; uint8_t memcopy_flags; uint8_t num_inputs;
    int16_t input_ids[8]; int16_t output_ids[8];
    uint32_t param_offset; uint16_t param_size;
    uint16_t custom_name_offset; uint16_t custom_name_len; uint16_t npu_blob_idx;
} os_t;

int main(void)
{
    DBG_INIT();
    DBG_PRINT("LightNet FVP Model Validation\n");
    DBG_PRINT("Model at 0x31000000\n\n");

    const hdr_t* h = (const hdr_t*)MODEL_BASE;

    /* 1: Magic */
    DBG_PRINT("[1/7] Header magic: got %x, expect %x\n", h->magic, LN_MAGIC_V2);
    DBG_ASSERT(h->magic == LN_MAGIC_V2);

    /* 2: Blobs */
    DBG_PRINT("[2/7] NPU blobs: %u\n", h->num_npu_blobs);
    DBG_ASSERT(h->num_npu_blobs > 0 && h->npu_blobs_offset > 0);

    /* 3: TFL3 */
    const blob_t* b = (const blob_t*)(MODEL_BASE + h->npu_blobs_offset);
    const uint8_t* blob_data = MODEL_BASE + h->npu_blobs_offset + b->offset;
    DBG_PRINT("[3/7] Blob '%s' (%u bytes), compat='%s'\n",
              b->name, b->size, b->compat);
    DBG_ASSERT(blob_data[4] == 'T' && blob_data[5] == 'F' &&
               blob_data[6] == 'L' && blob_data[7] == '3');

    /* 4: Steps */
    DBG_PRINT("[4/7] Steps: %u\n", h->num_steps);
    DBG_ASSERT(h->num_steps > 0);

    /* 5: Tensors */
    DBG_PRINT("[5/7] Tensors: %u\n", h->num_tensors);
    DBG_ASSERT(h->num_tensors > 0);

    /* 6: NPU delegate */
    const os_t* st = (const os_t*)(MODEL_BASE + h->steps_offset);
    int found_delegate = 0;
    for (uint16_t s = 0; s < h->num_steps; s++) {
        if (st[s].opcode == 27) {
            found_delegate = 1;
            DBG_ASSERT(st[s].npu_blob_idx < h->num_npu_blobs);
        }
    }
    DBG_PRINT("[6/7] NPU delegate step: %s\n", found_delegate ? "found" : "MISSING");
    DBG_ASSERT(found_delegate);

    /* 7: Tensor sanity + summary */
    const td_t* td = (const td_t*)(MODEL_BASE + h->tensors_offset);
    for (uint16_t t = 0; t < h->num_tensors; t++) {
        DBG_ASSERT(td[t].dtype <= 9);
        DBG_ASSERT(td[t].required_bytes <= 16*1024*1024);
    }

    DBG_PRINT("[7/7] All %u tensors sane\n", h->num_tensors);

    /* 打印模型概览 */
    DBG_PRINT("\n--- Model Summary ---\n");
    DBG_PRINT("  Version:  %x\n", h->version);
    DBG_PRINT("  Steps:    %u\n", h->num_steps);
    DBG_PRINT("  Tensors:  %u\n", h->num_tensors);
    DBG_PRINT("  Inputs:   %u  Outputs: %u\n", h->num_inputs, h->num_outputs);
    DBG_PRINT("  Params:   %u B  Consts: %u B\n", h->params_size, h->consts_size);
    DBG_PRINT("  NPU blob: %u B (compat: %s)\n", b->size, b->compat);
    DBG_PRINT("\n=== ALL TESTS PASSED ===\n");

    return _sh_exit(0);
}
