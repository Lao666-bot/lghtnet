# LightNet

从零开始写一个支持 CPU+NPU 异构计算的 AI 推理框架。PC 端做编译和优化，嵌入式端只负责执行。

```
你的模型           编译器 (Python)             板子 (C)
model.onnx  ──→  形状推断 / Pass / Codegen  ──→  model.ln  ──→  init → prepare → eval
                       ↑                                    ↑
                  my_board.dts                      main.c (30行)
```

---

## 为什么写这个

市面上嵌入式推理框架很多（TFLite Micro, TinyMaix, stm32ai），但多数要不闭源、要不太大看不懂。LightNet 的目标不是性能极致，而是**让一个学生能读完所有代码，理解一个异构推理框架从头到尾是怎么搭起来的**。

16K 行 C，3K 行 Python，每层都有注释。能跑在 PC 上调试，也能交叉编译到 ARM Cortex-M。

---

## 目录

```
include/                 公共头文件
   ln_types.h             所有数据结构（packed, 对齐校验）
   ln_runtime.h           引擎 API (init/prepare/eval/done)
   ln_memory.h            张量指针访问
   ln_log.h               编译时日志（5级）

src/                     嵌入式运行时
   ln_runtime.c           引擎主循环 (init/prepare/eval)
   ln_memory.c            静态 arena 分配 + bounds 校验

kernels/cpu/             CPU 算子（fp32 + int8）
   conv2d.c, depthwise_conv.c, fully_connected.c
   pool2d.c, activation.c, softmax.c, batch_norm.c
   elementwise.c, concat.c, transpose.c, reshape.c
   matmul.c, global_avg_pool.c, memcopy.c
   squeeze.c, slice.c, pad.c, gather.c, split.c

kernel/pc/               编译器（TVM 风格 Pass 管线）
   src/                    图构建、形状推断、Pass、codegen
   tools/                  DTS 解析、ONNX→ln 转换、ln 格式读写

compiler/                NPU 编译器后端
   vendors/arm/           Ethos-U Vela 集成
   vendors/st/            STM32CubeAI stub

hal/                     NPU 硬件抽象层（vtable 驱动模型）

test/                    测试（18 个文件）
   test_kernel_correctness.c   算子数值正确性
   test_pc_pipeline.c          编译器全链路
   test_e2e.c                  端到端推理
   test_arm_npu_qemu.c         ARM QEMU 多设备
   fuzz_ln_parser.c            libFuzzer

ci.sh                    本地 CI（编译 + 运行 + sanitize）
```

---

## 5 分钟跑起来

```bash
# PC 端
bash ci.sh          # 编译并跑所有测试
```

```
PASS: 18  FAIL: 0
```

```c
// 嵌入式用
#include "ln_runtime.h"
#include "ln_kernels.h"

static uint8_t arena[128 * 1024];  // 你自己管 SRAM
ln_engine_t eng = {0};

ln_engine_init(&eng, model_ln, model_ln_size);
ln_register_all_cpu_kernels(&eng);
ln_engine_set_arena(&eng, 0, MEM_CPU_RAM, arena, sizeof(arena));
eng.runtime = rt;                  // ln_tensor_runtime_t[128]
ln_engine_prepare(&eng);           // 一次性内存规划

float* in  = ln_get_input(&eng, 0);
float* out = ln_get_output(&eng, 0);
// 填 in → ln_engine_eval(&eng) → 读 out → ln_engine_eval(&eng) ...
```

---

## 适配新板子

改 `my_board.dts` 里的 SRAM 地址/大小，重新跑 `lightnet.py compile` 生成新的 `.ln`。固件 C 代码不动。

---

## 已知限制

- 没有 ARM SIMD（不如 TinyMaix 快）
- 没有量化校准工具
- 算子融合只到 2-node
- 内存复用是顺序分配，不做 liveness 回收

这些都是 v3 想做的事。欢迎 PR。
