## Description

A clear and concise description of what this PR changes and why.

## Type of Change

- [ ] Bug fix
- [ ] New feature
- [ ] Performance optimization
- [ ] Refactoring (no functional change)
- [ ] Documentation update
- [ ] CI / build system
- [ ] Test coverage

## Testing

- [ ] `bash ci.sh` PASS (18/18 for full, 10/10 for quick)
- [ ] `bash ci.sh arm` PASS (ARM cross-compile + QEMU)
- [ ] `bash ci.sh sanitize` PASS (ASAN/UBSAN + fuzz)
- [ ] FVP test: `build/run_smoke.bat` or `build/run_fvp.bat` PASS

## Safety Checklist

For changes to runtime or kernels:

- [ ] No heap allocation (`malloc`/`calloc`) introduced
- [ ] All packed struct access uses `memcpy`-based safe wrappers
- [ ] Bounds checking on all pointer arithmetic
- [ ] Overflow detection on `offset + size`
- [ ] ARM alignment rules respected (no unaligned access on Cortex-M0/M0+)

## Changelog

Add a line under `[Unreleased]` in `CHANGELOG.md`:

```
- <module>: <description>
```

## Related Issues

Closes #
