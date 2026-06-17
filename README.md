# LightNet — 嵌入式 AI 推理引擎

[![CI](https://github.com/lightnet-ai/lightnet/actions/workflows/ci.yml/badge.svg)](https://github.com/lightnet-ai/lightnet/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![C99](https://img.shields.io/badge/C-99-brightgreen.svg)](https://en.wikipedia.org/wiki/C99)

针对 128KB~1MB SRAM 的 MCU，支持 CPU+NPU 异构计算的推理框架。

## 一分钟理解

```
你的模型            PC 端（TVM 风格）            板子端（TF Lite 风格）
model.onnx  ──→  形状推断+Pass优化+Codegen  ──→  model.ln  ──→  加载→推理→输出
                      ↑                                    ↑
                 my_board.dts                          main.c (~30行)
                (硬件描述：地址/对齐/算子能力)
```

**核心思想：PC 端做完所有重活，板子端只是个轻量执行器。** 零动态分配、零运行时决策。

---

## 目录结构

```
├── include/                    # 公共头文件（运行时 + PC 端共用）
│   ├── ln_types.h              #   所有数据结构定义（单一真相源）
│   ├── ln_runtime.h            #   运行时 API
│   ├── ln_memory.h             #   张量指针访问
│   ├── ln_op_params.h          #   算子参数结构体
│   ├── ln_dts.h                #   DTS 设备树 API
│   └── ln_dts_gen.h            #   自动生成：DTS 宏常量
│
├── src/                        # 嵌入式运行时
│   ├── ln_runtime.c            #   引擎主循环（init/prepare/run）
│   └── ln_memory.c             #   张量指针访问 + bounds 校验
│
├── kernels/cpu/                # CPU 算子实现
│   ├── conv2d.c                #   Conv2D (fp32 + dilation)
│   ├── conv2d_int8.c           #   Conv2D INT8 量化
│   ├── pool2d.c                #   MaxPool/AvgPool
│   ├── fully_connected.c       #   全连接
│   ├── fc_int8.c               #   全连接 INT8
│   ├── activation.c            #   ReLU/ReLU6/Tanh/Sigmoid
│   ├── softmax.c               #   Softmax
│   ├── concat.c                #   Concat
│   ├── elementwise.c           #   Add/Mul
│   ├── transpose.c             #   Transpose
│   ├── squeeze.c               #   Squeeze
│   ├── reshape.c               #   Reshape
│   ├── global_avg_pool.c       #   GlobalAveragePool
│   ├── memcopy.c               #   DMA 数据搬运
│   ├── ln_kernels.h/c          #   注册入口
│   ├── ln_kernel_utils.h       #   安全访问器 + 工具函数
│   └── ln_backend_cmsis.h      #   ARM CMSIS-NN 加速后端
│
├── kernel/pc/                  # PC 编译器端
│   ├── src/
│   │   ├── ln_graph.c          #   图创建/删除/拓扑排序
│   │   ├── ln_shape_infer.c    #   形状推断 (required_bytes)
│   │   ├── ln_pass.c           #   Pass 框架（注册/调度）
│   │   ├── ln_pass_device_assign.c  # 设备分配（DTS 驱动）
│   │   ├── ln_pass_memory_reuse.c   # 内存复用（liveness）
│   │   ├── ln_pattern.c        #   模式匹配 + 融合规则
│   │   ├── ln_codegen.c        #   IR → .ln 二进制
│   │   ├── ln_op_meta.c        #   算子元数据
│   │   ├── ln_graph_dump.c     #   调试打印
│   │   └── ln_dts.c            #   DTS 遍历 API
│   │
│   ├── tools/
│   │   ├── boards/my_board.dts #   硬件设备树（你改这个）
│   │   ├── dts_parser.py       #   .dts → ln_dts_gen.h
│   │   ├── onnx_to_ln.py       #   ONNX → .ln 转换器
│   │   └── ln_format.py        #   .ln 二进制读写
│   │
│   └── test/
│       └── example_custom_op.c #   自定义算子示例
│
├── test/                       # 测试
│   ├── test_pc_pipeline.c      #   PC 端全链路 (123项)
│   ├── test_pass.c             #   Pass 优化验证
│   ├── test_e2e.c              #   端到端推理
│   ├── test_custom_op.c        #   自定义算子
│   ├── test_device_table.c     #   设备表校验 (8项)
│   ├── test_full_demo.c        #   全栈演示
│   ├── test_arm_npu_qemu.c     #   ARM QEMU 双NPU验证
│   ├── arm_startup.c           #   Cortex-M3 启动代码
│   └── mps2.ld                 #   MPS2 链接脚本
│
├── lightnet.py                 # 一站式 CLI 工具
├── ci.sh                       # 本地 CI 脚本
└── .github/workflows/ci.yml    # GitHub Actions
```

---

## 快速开始

### 1. 配置硬件（一次）

创建你的板子设备树 `my_board.dts`：

```dts
/ {
    cpu@20000000 {
        device_type = "cpu";
        reg = <0x20000000 0x00040000>;   // SRAM 地址和大小
        alignment = <4>;
    };

    npu@30000000 {
        device_type = "npu";
        reg = <0x30000000 0x00080000>;   // NPU 地址和大小
        alignment = <64>;
    };

    op_caps {
        conv2d  = <&npu@30000000>;       // 算子在哪个设备上跑
        pool2d  = <&npu@30000000>;
        relu    = <&cpu@20000000>;
        softmax = <&cpu@20000000>;
    };
};
```

### 2. 编译模型

```bash
# 一条命令
python lightnet.py compile model.onnx --board my_board.dts -o model.ln
```

PC 端自动完成的：
- 形状推断 → 每个张量多大
- Pass 优化 → Conv+BN 融合、死代码消除、常量折叠
- 设备分配 → Conv→NPU, ReLU→CPU, 插入 MemCopy
- 内存复用 → 不重叠的张量共用内存
- Codegen → model.ln

### 3. 嵌入式端

```c
#include "ln_types.h"
#include "ln_runtime.h"
#include "ln_kernels.h"

// Arena 分配（和 DTS 声明一一对应）
static uint8_t   cpu_sram[256*1024] __attribute__((aligned(4)));
static uint8_t   npu_sram[512*1024] __attribute__((aligned(64)));
static ln_tensor_runtime_t rt[128];

// 模型嵌入固件
extern const uint8_t model_ln[];
extern const uint32_t model_ln_size;

int main(void) {
    ln_engine_t eng = {0};
    eng.runtime = rt;

    ln_engine_init(&eng, model_ln, model_ln_size);   // 解析 .ln
    ln_register_all_cpu_kernels(&eng);                 // 注册算子
    ln_engine_set_arena(&eng, 0, MEM_CPU_RAM, cpu_sram, sizeof(cpu_sram));
    ln_engine_set_arena(&eng, 1, MEM_NPU_RAM, npu_sram, sizeof(npu_sram));
    ln_engine_prepare(&eng);                           // 内存规划

    // 喂输入
    float* in = ln_get_tensor_ptr(&eng, &eng.runtime[eng.input_ids[0]]);
    for (int i = 0; i < INPUT_SIZE; i++) in[i] = your_data[i];

    ln_engine_run(&eng);                               // 推理

    // 取输出
    float* out = ln_get_tensor_ptr(&eng, &eng.runtime[eng.output_ids[0]]);
    // 使用 out[]
}
```

### 4. 编译固件

```bash
arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb \
  -Iinclude -Ikernels/cpu \
  main.c src/*.c kernels/cpu/*.c \
  -T linker.ld -o firmware.elf
```

---

## 架构设计

### 数据流

```
my_board.dts → dts_parser.py → ln_dts_gen.h ─┐
                                               ├→ PC 编译器 → model.ln
model.onnx → onnx_to_ln.py ────────────────────┘         │
                                                          ▼
                                              嵌入式运行时（固件不变）
                                              init → prepare → run
```

### 模型自描述

`model.ln` 自带设备表，运行时不需要 DTS 宏：

```
header ──→ [steps] [tensors] [params] [consts] [plan] [device_table]
                                                          ↑
                                           arena_id 已写入，0 决策
```

### 安全设计

```
编译期：30 个 _Static_assert 对齐断言
访问期：memcpy 安全包装（从不直接读 packed 字段）
运行时：arena 基址对齐检测 + bounds 校验
```

---

## API 速查

### 引擎生命周期

```c
ln_engine_init(&eng, data, size)     // 解析 .ln header
ln_engine_set_arena(&eng, id, ms, buf, sz)  // 绑定物理内存
ln_engine_set_custom_kernels(&eng, buf, max) // 自定义 kernel 缓冲区
ln_register_custom_kernel(&eng, name, func)  // 注册自定义算子
ln_engine_prepare(&eng)              // 内存规划 + 设备校验
ln_engine_run(&eng)                  // 推理
```

### 张量操作

```c
void* ptr = ln_get_tensor_ptr(&eng, &runtime[tid]);
// 返回张量 tid 的绝对物理地址 = arena_base + offset
```

### 自定义算子

```c
// 1. 定义 kernel
void my_kernel(const ln_engine_t* ctx, const ln_op_step_t* step,
               void* const* inputs, void* const* outputs, const void* params) {
    // 你的实现
}

// 2. 注册
ln_engine_set_custom_kernels(&eng, custom_buf, 8);
ln_register_custom_kernel(&eng, "MyOp", my_kernel);

// 3. PC 端构建图时
ln_graph_add_node(g, "my_node", OP_CUSTOM, "MyOp", ...);
```

### 自定义 Pass

```c
// 1. 定义 pass
static ln_status_t my_pass(LnIRGraph* g, void* opts) {
    // 遍历图，修改节点
    return LN_OK;
}

// 2. 注册
ln_pass_register("my_pass", "description", my_pass, 0, 1, 1);
my_pass(graph, NULL);
```

### 张量布局查询

```c
// PC 端
t->required_bytes   // 张量大小
t->mem_space        // 放哪个 arena (MEM_CPU_RAM / MEM_NPU_RAM)
t->is_constant      // 是否权重/常量

// 运行时
runtime[tid].arena_id   // 0=CPU, 1=NPU, 2=DDR, 0xFF=Flash
runtime[tid].offset     // arena 内偏移
ln_get_tensor_ptr(&eng, &runtime[tid])  // 绝对物理地址
```

---

## 集成 CMSIS-NN

```c
#define LN_USE_CMSIS_NN
#include "ln_backend_cmsis.h"
// 注册 CMSIS-NN 加速的 kernel
ln_register_all_cmsis_kernels(&eng);
```

---

## 测试

```bash
bash ci.sh         # 全部测试（编译+运行）
bash ci.sh quick   # 仅编译
bash ci.sh arm     # 含 ARM QEMU
bash ci.sh sanitize # 含 sanitizer + fuzz harness 构建
```

**ARM 交叉编译环境变量：**

```bash
# 默认从 PATH 查找，也可手动指定
export LIGHTNET_ARM_GCC=/path/to/arm-none-eabi-gcc
export LIGHTNET_QEMU=/path/to/qemu-system-arm
bash ci.sh arm
```

---

## 调试日志

LightNet 内置 5 级编译时日志系统 (`include/ln_log.h`)，设计参考 TFLite Micro ErrorReporter：

```c
#define LN_LOG_LEVEL LN_LOG_DEBUG
#include "ln_log.h"

LN_ERR("arena", "OOM: arena %u", id);       // 错误（总是输出）
LN_WRN("runtime", "step %u retry", idx);    // 警告
LN_INF("init", "%u tensors loaded", n);     // 关键信息
LN_DBG("conv2d", "tile ic0=%d", ic0);       // 调试详情
LN_VBS("memcpy", "src=%p len=%u", p, n);    // 极端细节
```

低于编译时级别的日志代码被编译器完全剔除，**零运行时开销**。默认后端为 semihosting（ARM），可重定义为 UART 或 ITM。

---

## 换板子只需改什么

| 场景 | 改动 |
|------|------|
| SRAM 大小不同 | 改 `.dts` 的 `reg`，重新生成 `.ln` |
| 加了新 NPU | 改 `.dts` 添节点 `npu@50000000`，重新生成 `.ln` |
| 不同架构 MCU | 改 `.dts`，重新生成 `.ln` + 重编译固件 |
| 只换模型 | 跑 `lightnet.py compile`，固件不变 |

**固件的 C 代码不需要改。**
