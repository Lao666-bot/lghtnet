# Security Policy

## Reporting a Vulnerability

LightNet is an embedded AI inference engine that runs on bare-metal MCUs. Security vulnerabilities in this type of software can have serious implications for IoT devices.

**Please do NOT file a public issue for security vulnerabilities.**

Instead, email the maintainers at `security@lightnet.ai` with:

- A clear description of the vulnerability
- Steps to reproduce
- Affected versions
- Any suggested fixes (optional)

We will respond within 48 hours with an initial assessment and a timeline for a fix.

## Supported Versions

| Version | Supported          |
|---------|-------------------|
| v2.x    | ✅ Active support |
| v1.x    | ❌ End of life    |

## Security Design Principles

LightNet follows these principles to minimize attack surface on embedded devices:

1. **Zero dynamic allocation** — no `malloc`/`free`, eliminating heap overflow and use-after-free
2. **Fixed-size buffers** — all memory is caller-provided with explicit size limits
3. **Bounds checking** — every pointer dereference is bounds-verified against arena sizes
4. **Input validation** — `.ln` model files are fully validated in `ln_engine_init()` before execution
5. **No external dependencies** — the runtime has zero third-party code dependencies
6. **Packed struct safety** — all access to serialized data uses `memcpy`-based wrappers to prevent unaligned access faults

## Known Attack Surfaces

| Surface | Risk | Mitigation |
|---------|------|------------|
| Malformed `.ln` file | HIGH | Full header + tensor + step validation in `ln_engine_init()`; fuzz harness in `test/fuzz_ln_parser.c` |
| Custom kernel registration | MEDIUM | Array bounds, NULL checks, max kernel count limit |
| NPU blob injection | MEDIUM | Blob size + offset validation against file boundaries |
| Integer overflow in tensor sizes | MEDIUM | Multiplication overflow checks in `ln_plan_tensors()` |
| Stack overflow (deep recursion) | LOW | Iterative loops, no recursion in runtime path |

## Acknowledgments

We appreciate the security research community's contributions. Security researchers who responsibly disclose vulnerabilities will be acknowledged here (with permission).
