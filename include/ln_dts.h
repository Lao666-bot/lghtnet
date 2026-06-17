/**
 * ln_dts.h — LightNet Device Tree (仿 Zephyr Devicetree 风格)
 *
 * =========================================================
 * 架构：编译期静态解析，运行时零开销
 * =========================================================
 *
 * Zephyr 的做法：
 *   DTS 源文件 → dtc → .dtb → gen_defines.py → devicetree_generated.h
 *   最终产物是 C 宏：DT_REG_ADDR(DT_NODELABEL(sram0)) → 0x20000000
 *
 * LightNet 简化版（C99，无 dtc 依赖）：
 *   1. 用户在头文件中用宏声明硬件（仿 DTS 源文件语法）
 *   2. PC 编译器在 ONNX→.ln 转换时读取 DTS 结构体，做内存规划
 *   3. 嵌入式运行时通过宏获取编译期固定的硬件参数（无运行时 DTS 解析）
 *
 * 三层 API：
 *
 *   [A] 声明层（仿 DTS 源文件）
 *       LN_DTS_CPU("cpu@0", 0x20000000, 256K, 4)
 *       LN_DTS_NPU("npu@0", 0x30000000, 512K, 64, DMA_CH1)
 *
 *   [B] PC 编译器 API（程序化遍历）
 *       const ln_dts_t* dts = ln_dts_from_nodes(nodes, 2);
 *       const ln_dts_node_t* npu = ln_dts_find_by_id(dts, DEVICE_NPU);
 *       uint32_t npu_base = npu->mem_base;
 *
 *   [C] 运行时宏（零开销编译期常量，仿 Zephyr DT_* 宏）
 *       #define LN_DTS_CPU_SRAM_BASE  LN_DTS_PROP_BY_ID(DEVICE_CPU, mem_base)
 *       → uint8_t* arena = (uint8_t*)LN_DTS_CPU_SRAM_BASE;
 *
 * =========================================================
 */

#ifndef LN_DTS_H
#define LN_DTS_H

#include <stdint.h>
#include <stddef.h>
#include "ln_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================
 * 1. 常量
 * ========================================================= */

#define LN_DTS_NAME_MAX     28   /* 节点名最大长度 */
#define LN_DTS_COMPAT_MAX   24   /* compatible 字符串最大长度 */
#define LN_DTS_MAX_NODES    8    /* 最大设备数 */

#define LN_DMA_CH_NONE      0xFF
#define LN_DMA_CH_AUTO      0xFE

#define LN_DTS_STATUS_OKAY     0
#define LN_DTS_STATUS_DISABLED 1

/* =========================================================
 * 2. DTS 节点 — 仿 Zephyr 的 device tree node
 *
 * 对应 Zephyr 中的：
 *   DT_NODELABEL(cpu0) → 节点标识符
 *   DT_PROP(cpu0, reg) → {(base << 32) | size, ...}
 *   DT_PROP(cpu0, dmas) → {channel, ...}
 *
 * 嵌入式端：节点数组在 Flash 中（const），PC 编译器遍历做内存规划。
 * 运行时通过宏直接引用，不访问此结构体。
 * ========================================================= */

typedef struct {
    /* ── 标识 (仿 DTS node name + compatible) ── */
    char        name[LN_DTS_NAME_MAX];         /* "cpu@0", "npu@40001000" */
    char        compatible[LN_DTS_COMPAT_MAX];  /* "lightnet,cpu-v1" */

    /* ── 硬件属性 (仿 DTS reg / dmas / clocks / interrupts / resets) ── */
    uint8_t     device_id;       /* ln_device_id_t */
    uint8_t     mem_space;       /* ln_mem_space_t */
    uint8_t     dma_channel;     /* DMA 通道；LN_DMA_CH_NONE=无 */
    uint8_t     alignment;       /* 内存对齐（power of 2） */

    uint32_t    mem_base;        /* 控制寄存器物理基址 (reg[0])，仿 RK3588 reg 语义 */
    uint32_t    mem_size;        /* 控制寄存器大小 (reg[1]) */

    /* ── v2.4: 仿 RK3588 style 硬件接口属性 ── */
    uint8_t     irq_num;         /* 中断号（NVIC IRQ# 或 GIC SPI#）；0xFF=无 */
    uint8_t     irq_priority;    /* 中断优先级（0=最高） */
    uint8_t     clock_id;        /* 时钟门控 ID / PLL 选择；0xFF=无 */
    uint8_t     reset_id;        /* 复位控制 bit；0xFF=无 */

    /* ── v2.4: memory-region phandle 引用 ── */
    char        memory_region[LN_DTS_NAME_MAX];  /* phandle 标签如 "npu_sram"；空=用 reg 做数据内存 */

    uint8_t     status;          /* okay / disabled */
    uint8_t     _pad[3];
} ln_dts_node_t;

/* =========================================================
 * 3. 设备树容器
 * ========================================================= */

typedef struct {
    const ln_dts_node_t* nodes;
    uint8_t               num_nodes;
    uint8_t               num_enabled;   /* status=okay 的节点数 */
    uint8_t               _pad[2];
} ln_dts_t;

/* =========================================================
 * 4. PC 编译器 API — 程序化遍历
 * ========================================================= */

/** 从静态节点数组构建 DTS。返回 &dts 便于链式调用。 */
const ln_dts_t* ln_dts_init(ln_dts_t* dts,
                              const ln_dts_node_t* nodes,
                              uint8_t num);

/** 按 device_id 查找；返回 NULL 如果不存在或 disabled。 */
const ln_dts_node_t* ln_dts_find_by_id(const ln_dts_t* dts, uint8_t device_id);

/** 按 compatible 查找。仿 Zephyr DT_COMPAT_GET_ANY_STATUS_OKAY。 */
const ln_dts_node_t* ln_dts_find_by_compat(const ln_dts_t* dts,
                                              const char* compatible);

/** 获取节点的节点索引（也是 arena_id）。 */
int ln_dts_node_index(const ln_dts_t* dts, uint8_t device_id);

/** 验证：无重复 device_id、内存区域合法、alignment 是 2 的幂。 */
int ln_dts_validate(const ln_dts_t* dts);

/* =========================================================
 * 5. 声明宏 — 仿 DTS 源文件语法
 *
 * 用法（放在某个头文件或 .c 中）：
 *
 *   #define MY_DTS_NODES \
 *       LN_DTS_CPU("cpu@0", 0x20000000, 256*1024, 4), \
 *       LN_DTS_NPU("npu@0", 0x30000000, 512*1024, 64, 1)
 *
 *   static const ln_dts_node_t my_nodes[] = { MY_DTS_NODES };
 *   static ln_dts_t my_dts;
 *
 *   void init_hardware(void) {
 *       ln_dts_init(&my_dts, my_nodes, 2);
 *   }
 * ========================================================= */

#define LN_IRQ_NONE      0xFF
#define LN_CLK_NONE      0xFF
#define LN_RST_NONE      0xFF

#define LN_DTS_CPU(_name, _base, _size, _align) \
    { _name, "lightnet,cpu-v1", DEVICE_CPU, MEM_CPU_RAM, \
      LN_DMA_CH_NONE, _align, _base, _size, \
      LN_IRQ_NONE, 0, LN_CLK_NONE, LN_RST_NONE, "", \
      LN_DTS_STATUS_OKAY, {0} }

#define LN_DTS_NPU(_name, _base, _size, _align, _dma) \
    { _name, "lightnet,npu-v1", DEVICE_NPU, MEM_NPU_RAM, \
      _dma, _align, _base, _size, \
      LN_IRQ_NONE, 0, LN_CLK_NONE, LN_RST_NONE, "", \
      LN_DTS_STATUS_OKAY, {0} }

/* v2.4: 完整 NPU 声明 — 仿 RK3588 style，含 clocks/interrupts/resets/memory_region */
#define LN_DTS_NPU_V2(_name, _base, _size, _align, _dma, \
                       _irq, _irq_pri, _clk, _rst, _mem_region) \
    { _name, "lightnet,npu-v2", DEVICE_NPU, MEM_NPU_RAM, \
      _dma, _align, _base, _size, \
      _irq, _irq_pri, _clk, _rst, _mem_region, \
      LN_DTS_STATUS_OKAY, {0} }

#define LN_DTS_DSP(_name, _base, _size, _align) \
    { _name, "lightnet,dsp-v1", DEVICE_DSP, MEM_DDR, \
      LN_DMA_CH_NONE, _align, _base, _size, \
      LN_IRQ_NONE, 0, LN_CLK_NONE, LN_RST_NONE, "", \
      LN_DTS_STATUS_OKAY, {0} }

#define LN_DTS_DDR(_name, _base, _size, _align) \
    { _name, "lightnet,ddr-v1", DEVICE_CPU, MEM_DDR, \
      LN_DMA_CH_NONE, _align, _base, _size, \
      LN_IRQ_NONE, 0, LN_CLK_NONE, LN_RST_NONE, "", \
      LN_DTS_STATUS_OKAY, {0} }

/* SRAM / 内存区域节点 — 作为 NPU 的 memory-region phandle 目标 */
#define LN_DTS_SRAM(_name, _base, _size, _align, _label) \
    { _name, "lightnet,sram-v1", DEVICE_NONE, MEM_NPU_RAM, \
      LN_DMA_CH_NONE, _align, _base, _size, \
      LN_IRQ_NONE, 0, LN_CLK_NONE, LN_RST_NONE, _label, \
      LN_DTS_STATUS_OKAY, {0} }

/* =========================================================
 * 6. 运行时宏 — Zephyr 风格编译期常量
 *
 * 这些是快捷宏。完整用法需要先在某个头文件定义：
 *
 *   #define DTS_NODES  LN_DTS_CPU(...), LN_DTS_NPU(...)
 *   #include "ln_dts_gen.h"  // 展开 DTS_NODES 生成 DT_* 宏
 *
 * 简化版（直接定义常量）：
 *
 *   #define LN_DTS_CPU_BASE   0x20000000
 *   #define LN_DTS_CPU_SIZE   0x00040000
 *   #define LN_DTS_NPU_BASE   0x30000000
 *   #define LN_DTS_NPU_SIZE   0x00080000
 *   #define LN_DTS_NPU_ALIGN  64
 *
 * 对于小型 MCU 项目，直接 #define 常量是最简单的方式。
 * 对于需要 PC 编译器遍历的场景，使用第 4 节的 API。
 * ========================================================= */

#ifdef __cplusplus
}
#endif

#endif /* LN_DTS_H */
