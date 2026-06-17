# LN Runtime 防御式修复报告
## 2026-06-06

### 修改范围
`C:\Users\k\Desktop\scriptsc\MCU_Code\my_infra\my_infra\`

---

## 1. 常量规范化（ln_types.h）

### 新增常量
```c
#define LN_MAX_SERIAL_IO_SLOTS  4   /* 序列化格式固定 4 个 IO 槽 */
#define LN_MAX_CUSTOM_KERNELS   32   /* 自定义 kernel 注册表上限 */
```

### 修改点
- `ln_op_step_t.input_ids[4]` → `input_ids[LN_MAX_SERIAL_IO_SLOTS]`
- `ln_op_step_t.output_ids[4]` → `output_ids[LN_MAX_SERIAL_IO_SLOTS]`
- 删除"无奈的补丁"注释，替换为清晰的原因说明

### 设计意图
- `LN_MAX_IO_SLOTS = 8`：引擎运行时本地数组大小
- `LN_MAX_SERIAL_IO_SLOTS = 4`：`.ln` 文件序列化格式限制（ln_op_step_t 固定 32 字节）
- `LN_MAX_CUSTOM_KERNELS = 32`：合理上限，256 过大（OT64 设备通常 <10 个自定义算子）

---

## 2. 防御式 NULL 检查（ln_runtime.c）

### ln_register_custom_kernel()
```c
/* 修改前 */
if (!eng || !name || eng->num_custom_kernels >= LN_MAX_OPCODES) return;
ln_custom_kernel_t* ck = &eng->custom_kernels[...];  // ← NULL 崩溃

/* 修改后 */
if (!eng || !name || !eng->custom_kernels) return;     // ← NULL 防御
if (eng->num_custom_kernels >= LN_MAX_CUSTOM_KERNELS) return;
ln_custom_kernel_t* ck = &eng->custom_kernels[...];
```

### find_custom_kernel()
```c
/* 修改前 */
for (uint16_t i = 0; i < eng->num_custom_kernels; i++) {
    if (strcmp(eng->custom_kernels[i].name, name) == 0)  // ← NULL 崩溃

/* 修改后 */
if (!eng || !eng->custom_kernels || !name) return NULL;   // ← NULL 防御
for (uint16_t i = 0; i < eng->num_custom_kernels; i++) {
```

---

## 3. 序列化 IO 槽统一（ln_runtime.c / ln_runtime.h）

### ln_engine_run() 中的循环
```c
/* 修改前 */
/*
 * 【无奈的补丁】for (s < 4) 硬编码了 4，不是 LN_MAX_IO_SLOTS(8)。
 * ...（8 行注释）
 */
for (int s = 0; s < 4; s++) {   // ← 硬编码

/* 修改后 */
/* ln_op_step_t 序列化格式中 input_ids/output_ids 固定为
 * LN_MAX_SERIAL_IO_SLOTS(4) 个槽位（32 字节固定大小限制）。
 * 引擎运行时本地数组大小为 LN_MAX_IO_SLOTS(8)，
 * 但此处只读取序列化格式中实际存在的槽位。 */
for (int s = 0; s < LN_MAX_SERIAL_IO_SLOTS; s++) {  // ← 用常量
```

### ln_runtime.h 文档
- 新增完整 Lifecycle & Call Order 注释（8 步初始化顺序）
- 明确 `eng->runtime` 和 `eng->arenas` 必须在 `prepare()` 之前设置
- 明确 `eng->custom_kernels` 必须由调用方预分配并赋值
- `ln_plan_tensors()` 和 `ln_engine_prepare()` 声明处加 `★ 调用前必须满足` 注释

---

## 4. 编译验证

```
gcc -Iinclude -c src/ln_runtime.c -o build/ln_runtime.o  ✅
gcc -Iinclude -c src/ln_memory.c  -o build/ln_memory.o  ✅
```

`kernel/pc/src/` 子目录有预先存在的编译错误（`#include <stdio.h>` 缺失、`LN_MAX_OP_OUTPUTS` 未定义等），与本次修改无关。

---

## 5. 未修改项

| 项目 | 原因 |
|------|------|
| ln_pass.c / ln_pattern.c 中 TODO | 用户明确要求"pass 这个问题暂时不管" |
| 可视化依赖 Graphviz | 低优先级，用户表示"我可以生成" |
| Python onnx_to_ln.py | 序列号常量独立维护，需单独确认是否用 `LN_MAX_SERIAL_IO_SLOTS` |

---

## 6. 建议后续行动

1. **Python 端同步**：检查 `onnx_to_ln.py` / `ln_format.py` 是否硬编码了 `4`，改为从 `ln_types.h` 读取 `LN_MAX_SERIAL_IO_SLOTS`（或单独定义 `LN_MAX_SERIAL_IO_SLOTS = 4`）
2. **kernel/pc 子目录修复**：补充 `#include <stdio.h>`、定义 `LN_MAX_OP_OUTPUTS`、统一 `LN_OP_CUSTOM` / `OP_CUSTOM` 命名
3. **单元测试**：为 `ln_register_custom_kernel(NULL)` 和 `find_custom_kernel(NULL, ...)` 添加测试用例
