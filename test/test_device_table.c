/**
 * test_device_table.c — 设备表集成测试
 *
 * 测试场景：
 *   1. 模型含设备表 + 正确 arena → PASS
 *   2. 模型含设备表 + 缺失 NPU arena → LN_ERR_BAD_PARAM
 *   3. 模型含设备表 + arena 容量不足 → LN_ERR_BAD_PARAM
 *   4. devices_offset 越界 → LN_ERR_RANGE
 *   5. num_devices/devices_offset 不一致 → LN_ERR_BAD_PARAM
 *
 * 编译：
 *   gcc -std=c99 -Wall -Iinclude -Ikernels/cpu
 *       test/test_device_table.c
 *       src/ln_runtime.c src/ln_memory.c
 *       kernels/cpu/activation.c
 *       -o build/test_device_table.exe -lm
 */

#include <stdio.h>
#include <string.h>
#include "ln_types.h"
#include "ln_runtime.h"

static uint8_t model[4096] __attribute__((aligned(64)));
static uint8_t cpu_ram[8192] __attribute__((aligned(64)));
static uint8_t npu_ram[8192] __attribute__((aligned(64)));
static ln_tensor_runtime_t rt[16];

static int tests_run = 0, tests_pass = 0;

#define TEST(name, expect) do { \
    tests_run++; \
    ln_status_t _st = (expect); \
    int _ok = _st; \
    printf("  %s: %s\n", name, _ok ? "PASS" : "FAIL"); \
    if (_ok) tests_pass++; \
} while(0)

static void setup_model(int num_dev, uint32_t dev_off, int dev_sz) {
    memset(model, 0, sizeof(model));
    ln_model_header_t* hdr = (ln_model_header_t*)model;
    hdr->magic = LN_MAGIC; hdr->version = 2;
    hdr->num_devices = (uint16_t)num_dev;
    hdr->devices_offset = dev_off;
    hdr->tensors_offset = 256;
    hdr->num_tensors = 1;

    /* Write device entries if within model */
    if (dev_off > 0 && dev_off + dev_sz <= (int)sizeof(model)) {
        ln_device_info_t* dev = (ln_device_info_t*)(model + dev_off);
        if (dev_sz >= 16) {
            dev[0].device_id = DEVICE_NPU;
            dev[0].mem_space = MEM_NPU_RAM;
            dev[0].available = 1;
            dev[0].mem_base  = 0x30000000;
            dev[0].mem_size  = 4096;
            dev[0].alignment = 64;
            dev[0].arena_id   = 1;   /* NPU 设备映射到 arena[1] */
            dev[0].cap_flags  = LN_CAP_DMA | LN_CAP_FLOAT;
        }
    }
}

static ln_status_t try_prepare(int have_npu, uint32_t npu_sz) {
    ln_engine_t eng;
    memset(&eng, 0, sizeof(eng));
    ln_status_t st = ln_engine_init(&eng, model, sizeof(model));
    if (st != LN_OK) return st;
    eng.runtime = rt;
    ln_engine_set_arena(&eng, 0, MEM_CPU_RAM, cpu_ram, sizeof(cpu_ram));
    if (have_npu)
        ln_engine_set_arena(&eng, 1, MEM_NPU_RAM, npu_ram, npu_sz);
    return ln_engine_prepare(&eng);
}

int main(void)
{
    printf("=== Device Table Integration Tests ===\n\n");

    /* Test 1: Valid device table + correct arenas */
    printf("[1] Normal case\n");
    setup_model(1, 512, 16);
    TEST("init+prepare(OK)", try_prepare(1, 4096) == LN_OK);

    /* Test 2: Missing NPU arena */
    printf("[2] Missing NPU arena\n");
    setup_model(1, 512, 16);
    TEST("prepare(no NPU)→BAD_PARAM", try_prepare(0, 0) == LN_ERR_BAD_PARAM);

    /* Test 3: Undersized NPU arena */
    printf("[3] Undersized NPU arena\n");
    setup_model(1, 512, 16);
    TEST("prepare(NPU 128B)→BAD_PARAM", try_prepare(1, 512) == LN_ERR_BAD_PARAM);

    /* Test 4: devices_offset out of model bounds */
    printf("[4] Truncated device table\n");
    setup_model(1, 4088, 16);  /* 4088 + 16 = 4104 > 4096 */
    TEST("init→RANGE", ln_engine_init(
        &(ln_engine_t){0}, model, sizeof(model)) == LN_ERR_RANGE);

    /* Test 5: num_devices=0 but devices_offset>0 */
    printf("[5] Inconsistent header\n");
    setup_model(0, 512, 0);  /* 0 devices but offset set */
    memset(&model[offsetof(ln_model_header_t, devices_offset)], 0, 0); /* ... */
    /* Actually set explicitly: */
    {
        ln_model_header_t tmp;
        memset(&tmp, 0, sizeof(tmp));
        tmp.magic = LN_MAGIC; tmp.version = 2;
        tmp.num_devices = 0;
        tmp.devices_offset = 512;
        tmp.tensors_offset = 256;
        /* reconstruct model */
        memset(model, 0, sizeof(model));
        memcpy(model, &tmp, sizeof(tmp));
    }
    {
        ln_engine_t eng2;
        memset(&eng2, 0, sizeof(eng2));
        ln_status_t s = ln_engine_init(&eng2, model, sizeof(model));
        TEST("init→BAD_PARAM", s == LN_ERR_BAD_PARAM);
    }

    /* Test 6: num_devices>0 but devices_offset=0 */
    printf("[6] num_devices>0, offset=0\n");
    {
        ln_model_header_t tmp;
        memset(&tmp, 0, sizeof(tmp));
        tmp.magic = LN_MAGIC; tmp.version = 2;
        tmp.num_devices = 2;
        tmp.devices_offset = 0;
        tmp.tensors_offset = 256;
        memset(model, 0, sizeof(model));
        memcpy(model, &tmp, sizeof(tmp));
    }
    {
        ln_engine_t eng3;
        memset(&eng3, 0, sizeof(eng3));
        TEST("init→BAD_PARAM", ln_engine_init(&eng3, model, sizeof(model)) == LN_ERR_BAD_PARAM);
    }

    /* Test 7: Legacy model (num_devices=0, offset=0) — backward compat */
    printf("[7] Legacy model (no device table)\n");
    setup_model(0, 0, 0);
    {
        ln_engine_t eng4;
        memset(&eng4, 0, sizeof(eng4));
        ln_status_t s = ln_engine_init(&eng4, model, sizeof(model));
        TEST("init(legacy)→OK", s == LN_OK);
        if (s == LN_OK) {
            eng4.runtime = rt;
            ln_engine_set_arena(&eng4, 0, MEM_CPU_RAM, cpu_ram, sizeof(cpu_ram));
            TEST("prepare(legacy)→OK", ln_engine_prepare(&eng4) == LN_OK);
        }
    }

    printf("\n=== Results: %d/%d PASS ===\n", tests_pass, tests_run);
    return (tests_pass == tests_run) ? 0 : 1;
}
