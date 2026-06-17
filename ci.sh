#!/bin/bash
# LightNet Local CI Script
# Usage: bash ci.sh          (run all tests)
#        bash ci.sh quick    (compile only, skip run)
#        bash ci.sh arm      (ARM cross-compile + QEMU)

set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p build

CI_FLAGS="-std=c99 -Wall -Werror -Wno-unused-parameter -Wno-comment -Wno-type-limits -Wno-format-truncation -Waddress-of-packed-member -Ihal/include -Icompiler/include"
RT_SRC="src/ln_runtime.c src/ln_memory.c hal/src/ln_hal_npu_framework.c"

# --------------------------------------------------
# ARM compiler and QEMU — use env vars, fallback to PATH
#   LIGHTNET_ARM_GCC  e.g. arm-none-eabi-gcc
#   LIGHTNET_QEMU     e.g. qemu-system-arm
# --------------------------------------------------
ARM_GCC="${LIGHTNET_ARM_GCC:-arm-none-eabi-gcc}"
QEMU="${LIGHTNET_QEMU:-qemu-system-arm}"

# Verify they are actually usable (env var may point to a bad path)
if ! command -v "$ARM_GCC" &>/dev/null && ! [ -x "$ARM_GCC" ]; then
    ARM_GCC=""
fi
if ! command -v "$QEMU" &>/dev/null && ! [ -x "$QEMU" ]; then
    QEMU=""
fi

RUN_TESTS=true
DO_ARM=false
DO_SANITIZE=false
if [ "$1" = "quick" ];    then RUN_TESTS=false; fi
if [ "$1" = "arm" ];      then DO_ARM=true; fi
if [ "$1" = "sanitize" ]; then DO_SANITIZE=true; RUN_TESTS=false; fi

pass=0
fail=0

run_step() {
    local name="$1"; shift
    echo ">>> $name ..."
    local output rc
    set +e
    output=$("$@" 2>&1)
    rc=$?
    set -e
    echo "$output" | tail -3
    if [ $rc -eq 0 ]; then
        echo "    [PASS] $name"
        pass=$((pass + 1))
    else
        echo "    [FAIL] $name (exit code=$rc)"
        fail=$((fail + 1))
    fi
    echo ""
}

echo "============================================"
echo " LightNet CI — $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================"
echo ""

# ---- PC Compiler Tests ----
echo "--- PC Compiler ---"

run_step "test_pc_pipeline (build)" \
    gcc $CI_FLAGS -Iinclude -Ikernel/pc/include \
        test/test_pc_pipeline.c kernel/pc/src/*.c compiler/src/ln_compiler_npu_framework.c \
        compiler/vendors/arm/ln_compiler_npu_ethosu.c \
        -o build/test_pc_pipeline.exe -lm

if $RUN_TESTS; then
    run_step "test_pc_pipeline (run)" build/test_pc_pipeline.exe
fi

run_step "test_pass (build)" \
    gcc $CI_FLAGS -Iinclude -Ikernel/pc/include \
        test/test_pass.c kernel/pc/src/*.c compiler/src/ln_compiler_npu_framework.c \
        compiler/vendors/arm/ln_compiler_npu_ethosu.c \
        -o build/test_pass.exe -lm

if $RUN_TESTS; then
    run_step "test_pass (run)" build/test_pass.exe
fi

# ---- Runtime Tests ----
echo "--- Runtime ---"

# 先生成一个测试用 .ln 模型
# NOTE: test_full_demo uses OP_CUSTOM by design (demonstrates custom op fusion).
# demo.ln produced by full_demo is NOT suitable for test_e2e.
# Use gen_std_model to generate a standard model (no OP_CUSTOM).
run_step "gen_test_model (build)" \
    gcc $CI_FLAGS -Iinclude -Ikernel/pc/include \
        test/test_full_demo.c kernel/pc/src/*.c compiler/src/ln_compiler_npu_framework.c \
        compiler/vendors/arm/ln_compiler_npu_ethosu.c \
        -o build/test_full_demo.exe -lm

# Run full_demo to generate demo.ln (for reference, not for test_e2e)
if $RUN_TESTS; then
    run_step "gen_test_model (run)" build/test_full_demo.exe
fi

# 标准模型生成器（无自定义算子，用于 test_e2e）
run_step "gen_std_model (build)" \
    gcc $CI_FLAGS -Iinclude -Ikernel/pc/include \
        test/gen_std_model.c kernel/pc/src/*.c compiler/src/ln_compiler_npu_framework.c \
        compiler/vendors/arm/ln_compiler_npu_ethosu.c \
        -o build/gen_std_model.exe -lm

if $RUN_TESTS; then
    run_step "gen_std_model (run)" build/gen_std_model.exe
fi

run_step "test_e2e (build)" \
    gcc $CI_FLAGS -Iinclude -Ikernels/cpu \
        test/test_e2e.c $RT_SRC kernels/cpu/*.c \
        -o build/test_e2e.exe -lm

if $RUN_TESTS; then
    run_step "test_e2e (run)" bash -c "cd build && ./test_e2e.exe std_model.ln"
fi

run_step "test_custom_op (build)" \
    gcc $CI_FLAGS -Iinclude -Ikernels/cpu \
        test/test_custom_op.c $RT_SRC \
        kernels/cpu/activation.c kernels/cpu/elementwise.c kernels/cpu/softmax.c \
        kernels/cpu/reshape.c kernels/cpu/memcopy.c \
        -o build/test_custom_op.exe -lm

if $RUN_TESTS; then
    run_step "test_custom_op (run)" build/test_custom_op.exe
fi

run_step "test_device_table (build)" \
    gcc $CI_FLAGS -Iinclude -Ikernels/cpu \
        test/test_device_table.c $RT_SRC \
        kernels/cpu/activation.c \
        -o build/test_device_table.exe -lm

run_step "test_real_model (build)" \
    gcc $CI_FLAGS -Iinclude -Ikernels/cpu \
        test/test_real_model.c $RT_SRC \
        kernels/cpu/*.c -o build/test_real_model.exe -lm

run_step "test_model_lifecycle (build)" \
    gcc $CI_FLAGS -Iinclude -Ikernels/cpu \
        test/test_model_lifecycle.c $RT_SRC \
        kernels/cpu/*.c hal/vendors/arm/ln_hal_npu_ethosu.c hal/vendors/st/ln_hal_npu_stm32ai.c \
        -o build/test_model_lifecycle.exe -lm

if $RUN_TESTS; then
    run_step "test_device_table (run)" build/test_device_table.exe
fi

# ---- Lifecycle verification (v2.4) ----
run_step "gen_test_model_v2.4 (run)" bash -c "cd kernel/pc/tools && python ln_format.py"

# ---- Kernel correctness (v2.4) ----
run_step "test_kernel_correctness (build)" \
    gcc $CI_FLAGS -Iinclude -Ikernels/cpu \
        test/test_kernel_correctness.c $RT_SRC \
        kernels/cpu/*.c -o build/test_kernel_correctness.exe -lm
if $RUN_TESTS; then
    run_step "test_kernel_correctness (run)" build/test_kernel_correctness.exe
fi

if $RUN_TESTS; then
    run_step "test_model_lifecycle (run)" build/test_model_lifecycle.exe kernel/pc/tools/test_model.ln
fi

# ---- ARM Cross-Compile + QEMU (optional) ----
if $DO_ARM; then
    echo "--- ARM ---"

    if [ -z "$ARM_GCC" ]; then
        echo "    [SKIP] arm-none-eabi-gcc not found"
    else
        run_step "test_arm_npu (build Cortex-M3)" \
            "$ARM_GCC" -mcpu=cortex-m3 -mthumb -std=c99 \
                -Wall -Werror -Wno-unused-parameter -Waddress-of-packed-member \
                -nostdlib -ffreestanding -fno-builtin \
                -ffunction-sections -fdata-sections -Wl,--gc-sections \
                -Iinclude -Ihal/include -Ikernels/cpu -T test/mps2.ld \
                test/arm_startup.c test/test_arm_npu_qemu.c \
                $RT_SRC \
                kernels/cpu/conv2d.c kernels/cpu/activation.c \
                kernels/cpu/memcopy.c kernels/cpu/reshape.c \
                hal/vendors/arm/ln_hal_npu_ethosu.c \
                -lgcc -o build/test_arm_npu.elf

        if [ -n "$QEMU" ] && $RUN_TESTS; then
            run_step "test_arm_npu (run QEMU)" \
                "$QEMU" -machine mps2-an385 -cpu cortex-m3 \
                    -semihosting -nographic -kernel build/test_arm_npu.elf
        fi
    fi
fi

# ---- Sanitize + Fuzz (optional) ----
if $DO_SANITIZE; then
    echo "--- Sanitizer & Fuzz ---"

    # Detect sanitizer support (ASAN not available on MinGW)
    SAN_AVAILABLE=false
    SAN_FLAGS="-g -O1 -std=c99 -Wall -Wno-unused-parameter -Wno-comment -Wno-type-limits"
    SAN_FLAGS="$SAN_FLAGS -Iinclude -Ikernels/cpu -Isrc"

    if echo "int main(){}" | gcc -x c - -fsanitize=address -o /dev/null 2>/dev/null; then
        SAN_AVAILABLE=true
        SAN_FLAGS="$SAN_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer"
    else
        echo "  [INFO] -fsanitize not supported by this compiler; building without sanitizer"
    fi

    run_step "asan_runtime (build)" \
        gcc $SAN_FLAGS $CI_FLAGS \
            test/test_e2e.c $RT_SRC kernels/cpu/*.c \
            -o build/test_e2e_san.exe -lm

    if [ -x build/test_e2e_san.exe ]; then
        if $SAN_AVAILABLE; then
            run_step "asan_runtime (run)" \
                bash -c "cd build && ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 ./test_e2e_san.exe std_model.ln 2>&1"
        else
            echo "  [SKIP] asan_runtime (run) — sanitizer not available"
        fi
    fi

    # Fuzz harness (build only — long runs are manual)
    run_step "fuzz_parser (build)" \
        gcc $SAN_FLAGS $CI_FLAGS \
            -DSTANDALONE_FUZZ \
            test/fuzz_ln_parser.c $RT_SRC kernels/cpu/*.c \
            -o build/fuzz_ln_parser.exe -lm

    if [ -x build/fuzz_ln_parser.exe ]; then
        echo "  [INFO] fuzz_ln_parser build OK"
        echo "  [INFO] Usage: build/fuzz_ln_parser.exe <model.ln>"
    fi
fi

# ---- Summary ----
echo "============================================"
echo " PASS: $pass  FAIL: $fail"
echo "============================================"
if [ $fail -gt 0 ]; then exit 1; fi
