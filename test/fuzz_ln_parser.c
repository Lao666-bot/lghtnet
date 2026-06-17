/**
 * fuzz_ln_parser.c — libFuzzer harness for ln_engine_init()
 *
 * 目的：对 .ln 二进制模型解析器做 fuzzing，确保损坏/恶意输入不会导致 crash。
 *
 * 用法：
 *   # 安装 clang + libFuzzer
 *   clang -g -O1 -fsanitize=fuzzer,address,undefined \
 *       -I../include -I../kernels/cpu \
 *       test/fuzz_ln_parser.c src/ln_runtime.c src/ln_memory.c \
 *       hal/src/ln_hal_npu_framework.c kernels/cpu/activation.c \
 *       -o build/fuzz_ln_parser.exe
 *
 *   # 运行（发现 crash 后自动保存最小复现用例）
 *   mkdir -p build/crashes
 *   build/fuzz_ln_parser.exe build/crashes -max_len=65536
 *
 *   # 复现 crash：
 *   build/fuzz_ln_parser.exe crash-xxxxxx
 *
 * CI 集成：
 *   bash ci.sh sanitize    # 构建 + 短时间 fuzzing
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

/* LightNet includes */
#include "ln_runtime.h"
#include "ln_kernels.h"
#include "ln_kernel_utils.h"   /* ln_desc_numel, ln_dtype_bytes */

/* 最大模型文件大小（128KB，覆盖典型 .ln 文件） */
#define MAX_FUZZ_SIZE (128 * 1024)

/* Runtime buffer：给 fuzzer 足够的 arena 空间做 prepare */
static uint8_t   arena_buf[256 * 1024] __attribute__((aligned(4)));
static ln_tensor_runtime_t rt[128];
static ln_custom_kernel_t  custom_buf[4];

/* 核心逻辑：解析并执行一个 .ln 模型，检测是否 crash */
static int fuzz_one(const uint8_t* data, size_t size)
{
    if (size < sizeof(ln_model_header_t)) return 0;
    if (size > MAX_FUZZ_SIZE) return 0;

    ln_engine_t eng;
    memset(&eng, 0, sizeof(eng));

    /* Step 1: init — 解析输入（fuzzing 主目标） */
    ln_status_t st = ln_engine_init(&eng, data, (uint32_t)size);
    if (st != LN_OK) {
        ln_engine_done(&eng);
        return 0;
    }

    /* Step 2: 准备运行时 */
    eng.runtime = rt;
    ln_register_all_cpu_kernels(&eng);
    eng.custom_kernels = custom_buf;
    eng.max_custom_kernels = 4;
    ln_engine_set_arena(&eng, 0, MEM_CPU_RAM, arena_buf, sizeof(arena_buf));

    st = ln_engine_prepare(&eng);
    if (st != LN_OK) {
        ln_engine_done(&eng);
        return 0;
    }

    /* Step 3: 推理（零数据输入，只验证流程不出错） */
    for (uint8_t idx = 0; idx < eng.num_inputs; idx++) {
        void* in = ln_get_input(&eng, idx);
        if (in) {
            const ln_tensor_desc_t* desc = ln_get_tensor_desc(&eng, eng.input_ids[idx]);
            if (desc) {
                uint32_t sz = ln_desc_required_bytes(desc);
                if (sz == 0) {
                    int32_t sh[LN_MAX_TENSOR_DIM];
                    ln_desc_get_shape(desc, sh);
                    sz = (uint32_t)ln_desc_numel(desc) * (uint32_t)ln_dtype_bytes(desc->dtype);
                    if (sz == 0) sz = 4;
                }
                if (sz <= sizeof(arena_buf)) {
                    memset(in, 0, sz);
                }
            }
        }
    }

    ln_engine_run(&eng);
    ln_engine_done(&eng);
    return 0;
}

#ifdef STANDALONE_FUZZ
/* Standalone mode: reads model file from argv[1] */
int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.ln>\n", argv[0]);
        return 1;
    }

    FILE* f = fopen(argv[1], "rb");
    if (!f) {
        fprintf(stderr, "Cannot open: %s\n", argv[1]);
        return 1;
    }

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);

    if (fsize <= 0 || (size_t)fsize > MAX_FUZZ_SIZE) {
        fprintf(stderr, "File too large: %ld\n", fsize);
        fclose(f);
        return 1;
    }

    uint8_t* buf = (uint8_t*)malloc((size_t)fsize);
    if (!buf) {
        fclose(f);
        return 1;
    }

    size_t nread = fread(buf, 1, (size_t)fsize, f);
    fclose(f);

    if (nread != (size_t)fsize) {
        free(buf);
        return 1;
    }

    int rc = fuzz_one(buf, nread);
    free(buf);

    if (rc == 0) {
        printf("OK: model parsed and executed without crash\n");
    }
    return rc;
}
#else
#ifdef __cplusplus
extern "C"
#endif
int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size)
{
    return fuzz_one(data, size);
}
#endif
