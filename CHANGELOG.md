# Changelog

All notable changes to LightNet will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `ln_log.h`: 5-level compile-time logging system (ERROR/WARN/INFO/DEBUG/VERBOSE)
- `ln_fvp_debug.h`: semihosting-based debug library for FVP (printf, hexdump, assertions, CPU snapshots)
- `ln_get_tensor_ptr_const()`: const-correct tensor accessor
- `test/fuzz_ln_parser.c`: libFuzzer harness for `.ln` model parser
- `ci.sh sanitize`: ASAN/UBSAN + fuzz harness build mode
- `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `CHANGELOG.md`
- `.github/ISSUE_TEMPLATE/`, `.github/PULL_REQUEST_TEMPLATE.md`

### Changed
- `ci.sh`: ARM_GCC and QEMU paths replaced with `LIGHTNET_ARM_GCC` / `LIGHTNET_QEMU` env vars
- `ln_engine_run()`: refactored into `build_io_arrays()` + `execute_npu_delegate()` + `execute_generic_kernel()`
- `conv2d.c`: IC tiling optimization (TILE_IC=4), loop reorder N→IC_tile→OC→OH→OW
- `ln_engine_register_arena()`: deprecated, forwards to `ln_engine_set_arena()`
- `.ln` format: v2.4 with NPU delegate blob support

### Fixed
- FVP boot: linker changed from BRAM (0x11000000) to ITCM (0x00000000) for correct reset vector
- FVP semihosting: `cpu0.semihosting-enable=1` required for I/O on 2024 FVP builds

## [v2.3] — 2026-06-07

### Added
- Memory reuse plan (PC pre-computed arena offsets in `.ln` file)
- Device table embedded in model (self-describing, no DTS macros needed at runtime)
- `ln_plan_tensors()`: PC plan path + legacy sequential bump allocator fallback
- Device table validation tests (8 boundary conditions)

### Changed
- `ln_tensor_runtime_t`: added `arena_id` field (v2.1)
- `ln_op_step_t`: expanded from 40B to 48B (v2.1, 8 I/O slots)
- `ln_model_header_t`: 80B with 6 segment offsets (v3)

## [v2.0] — 2026-06-05

### Added
- `OP_CUSTOM` support with `ln_custom_kernel_t` registration
- `OP_NPU_DELEGATE` support via HAL abstraction layer
- Arm Ethos-U and STM32CubeAI NPU compiler backends
- INT8 Conv2D and FullyConnected kernels (symmetric quantization)
- BatchNorm kernel (inference mode: merge into scale/bias)
- Broadcast support in elementwise Add/Mul
- `ln_engine_init()` v2 header with `custom_names_size`

### Architecture
- HAL driver model (Zephyr-style vtable)
- NPU delegate blob embedding in `.ln` file
- Tensor lifetime safety: alignment checks, bounds validation, overflow detection
