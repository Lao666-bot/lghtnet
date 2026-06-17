# Contributing to LightNet

Thank you for your interest in contributing! LightNet is an embedded AI inference engine targeting MCUs with 128KB–1MB SRAM.

## Code Style

- **C99** standard, no C11/C23 features that break GCC 4.x/ARMCC compatibility
- **Tabs for indentation** (not spaces), 4-column tab stops
- **PascalCase** for types (`LnIRGraph`), **snake_case** for functions (`ln_engine_init`)
- Always use `{ }` even for single-line `if` bodies
- Header comments use `/** */` Javadoc style
- Include guards: `LN_<MODULE>_H`

## Safety Rules (CRITICAL)

LightNet runs on bare-metal MCUs with no MMU. Every PR must follow:

1. **Zero heap allocation** — no `malloc`, no `calloc`. All memory is caller-provided.
2. **Packed struct access** — always use `memcpy`-based safe wrappers (see `ln_types.h`), never directly dereference fields in `#pragma pack(1)` structs.
3. **Bounds checking** — any offset/pointer arithmetic must verify against `arena_sizes[]` or `model_size`.
4. **Overflow detection** — `offset + size < offset` guard before any pointer advance.

## Pull Request Process

1. Fork the repo and create your branch from `main`.
2. Add or update tests as needed.
3. Run `bash ci.sh` locally — all 18 steps must PASS.
4. If you changed kernel code, also run `bash ci.sh arm` (requires ARM GCC).
5. Update `CHANGELOG.md` under `[Unreleased]`.
6. Submit a PR with a clear description of what changed and why.

## Commit Messages

```
module: short description (max 72 chars)

Optional longer explanation of why the change is needed
and what trade-offs were considered.
```

Examples:
```
runtime: split ln_engine_run into execute_npu_delegate + execute_generic_kernel
conv2d: add IC tiling (TILE_IC=4) for better cache reuse on Cortex-M
ci: replace hardcoded ARM GCC path with LIGHTNET_ARM_GCC env var
```

## Testing

- **PC tests** (`bash ci.sh`): x86 host build, full pipeline validation
- **ARM tests** (`bash ci.sh arm`): Cortex-M3 cross-compile + QEMU
- **Sanitizer** (`bash ci.sh sanitize`): ASAN/UBSAN + fuzz harness build
- **FVP** (manual): Corstone-300 + Ethos-U55 validation

## Architecture

Read `doc/architecture.html` for the full design document. Quick summary:

```
model.onnx  →  PC compiler (TVM-style)  →  model.ln  →  embedded runtime (TF Lite-style)
                      ↑                                        ↑
                 my_board.dts                           main.c (~30 lines)
```

The PC compiler does all the heavy work (shape inference, memory planning, device assignment). The embedded runtime is a lightweight executor with zero dynamic allocation.

## Questions?

Open a [GitHub Discussion](https://github.com/lightnet-ai/lightnet/discussions) or file an issue.
