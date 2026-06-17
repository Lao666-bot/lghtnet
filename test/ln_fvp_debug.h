/**
 * ln_fvp_debug.h — FVP 裸机调试工具库 (semihosting-based)
 *
 * 基于 ARM Semihosting 实现 printf、hex dump、寄存器快照、断言等调试功能。
 * 零依赖，不依赖 stdlib，适用于 CADI-only FVP（不支持 GDB 连接）。
 *
 * 用法：
 *   #include "ln_fvp_debug.h"
 *   int main(void) {
 *       DBG_INIT();                        // 打印启动横幅
 *       DBG_PRINT("magic=0x%x\n", h->magic);
 *       DBG_ASSERT(h->num_steps > 0);      // 失败时打印并退出
 *       DBG_DUMP((uint32_t*)0x31000000, 16); // hex dump
 *   }
 *
 * FVP 启动参数:
 *   -C cpu0.semihosting-enable=1
 */

#ifndef LN_FVP_DEBUG_H
#define LN_FVP_DEBUG_H

#include <stdint.h>
#include <stdarg.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================
 * Semihosting primitives (ARM standard SVC numbers)
 * ========================================================= */

static inline void _sh_writec(char c) {
    __asm volatile(
        "mov r0, #0x03\n"
        "mov r1, %0\n"
        "bkpt #0xAB\n"
        : : "r"(&c) : "r0", "r1", "memory"
    );
}

static inline void _sh_write0(const char* s) {
    __asm volatile(
        "mov r0, #0x04\n"
        "mov r1, %0\n"
        "bkpt #0xAB\n"
        : : "r"(s) : "r0", "r1", "memory"
    );
}

static inline int _sh_exit(int code) {
    uint32_t block[2] = { 0x20026, (uint32_t)code };
    __asm volatile(
        "mov r0, #0x18\n"
        "mov r1, %0\n"
        "bkpt #0xAB\n"
        : : "r"(block) : "r0", "r1", "memory"
    );
    return code;
}

/* =========================================================
 * 格式化输出（微型 printf，无需 stdlib）
 * ========================================================= */

/** 打印字符串后换行 */
static inline void dbg_puts(const char* s) {
    _sh_write0(s);
    _sh_writec('\n');
}

/** 打印十进制无符号整数 */
static void dbg_putu(uint32_t n) {
    char buf[12];
    int i = 10;
    buf[11] = '\0';
    if (n == 0) { _sh_writec('0'); return; }
    while (n > 0 && i >= 0) { buf[i--] = (char)('0' + (n % 10)); n /= 10; }
    i++;
    while (i <= 10) _sh_writec(buf[i++]);
}

/** 打印十进制有符号整数 */
static void dbg_putd(int32_t n) {
    if (n < 0) { _sh_writec('-'); n = -n; }
    dbg_putu((uint32_t)n);
}

/** 打印十六进制（固定8位，带 0x 前缀） */
static void dbg_putx(uint32_t n) {
    _sh_write0("0x");
    for (int shift = 28; shift >= 0; shift -= 4) {
        int d = (n >> shift) & 0xF;
        _sh_writec((char)(d < 10 ? '0' + d : 'A' + d - 10));
    }
}

/** 微型 printf：支持 %d %u %x %s %c %% */
static void dbg_printf(const char* fmt, ...) {
    va_list va;
    va_start(va, fmt);

    for (const char* p = fmt; *p; p++) {
        if (*p == '%') {
            p++;
            switch (*p) {
            case 'd': dbg_putd(va_arg(va, int32_t));  break;
            case 'u': dbg_putu(va_arg(va, uint32_t)); break;
            case 'x': dbg_putx(va_arg(va, uint32_t)); break;
            case 's': _sh_write0(va_arg(va, const char*)); break;
            case 'c': _sh_writec((char)va_arg(va, int));   break;
            case '%': _sh_writec('%'); break;
            case '\0': return;
            default:  _sh_writec(*p); break;
            }
        } else {
            _sh_writec(*p);
        }
    }
    va_end(va);
}

/* =========================================================
 * 数据可视化
 * ========================================================= */

/** 打印 32 位值及其二进制（方便看寄存器位域）*/
static void dbg_putx_bits(uint32_t n) {
    dbg_putx(n);
    _sh_write0(" [");
    for (int i = 31; i >= 0; i--) {
        _sh_writec((n & (1u << i)) ? '1' : '0');
        if (i % 4 == 0 && i > 0) _sh_writec(' ');
    }
    _sh_writec(']');
}

/** 标准的 hex dump */
static void dbg_hexdump(const void* addr, uint32_t nbytes) {
    const uint8_t* p = (const uint8_t*)addr;
    for (uint32_t row = 0; row < nbytes; row += 16) {
        dbg_putx((uint32_t)(uintptr_t)(p + row));
        _sh_write0("  ");
        for (uint32_t col = 0; col < 16 && (row + col) < nbytes; col++) {
            uint8_t b = p[row + col];
            _sh_writec("0123456789ABCDEF"[b >> 4]);
            _sh_writec("0123456789ABCDEF"[b & 0xF]);
            _sh_writec(' ');
        }
        _sh_write0(" |");
        for (uint32_t col = 0; col < 16 && (row + col) < nbytes; col++) {
            uint8_t b = p[row + col];
            _sh_writec((b >= 32 && b < 127) ? (char)b : '.');
        }
        _sh_writec('|');
        _sh_writec('\n');
    }
}

/* =========================================================
 * CPU 状态快照
 * ========================================================= */

/** 读取当前 MSP（主栈指针） */
static inline uint32_t dbg_read_msp(void) {
    uint32_t msp;
    __asm volatile("mrs %0, msp" : "=r"(msp));
    return msp;
}

/** 读取当前 PSP（进程栈指针） */
static inline uint32_t dbg_read_psp(void) {
    uint32_t psp;
    __asm volatile("mrs %0, psp" : "=r"(psp));
    return psp;
}

/** 读取 CONTROL 寄存器 */
static inline uint32_t dbg_read_control(void) {
    uint32_t ctrl;
    __asm volatile("mrs %0, control" : "=r"(ctrl));
    return ctrl;
}

/** 读取 PRIMASK（1 = 中断屏蔽） */
static inline uint32_t dbg_read_primask(void) {
    uint32_t primask;
    __asm volatile("mrs %0, primask" : "=r"(primask));
    return primask;
}

/** 读取 FAULTMASK */
static inline uint32_t dbg_read_faultmask(void) {
    uint32_t fm;
    __asm volatile("mrs %0, faultmask" : "=r"(fm));
    return fm;
}

/** 打印 CPU 关键寄存器快照 */
static void dbg_cpu_snapshot(void) {
    dbg_puts("--- CPU Snapshot ---");
    dbg_printf("  MSP=0x%x  PSP=0x%x\n", dbg_read_msp(), dbg_read_psp());
    dbg_printf("  CONTROL=0x%x  PRIMASK=%u  FAULTMASK=%u\n",
               dbg_read_control(), dbg_read_primask(), dbg_read_faultmask());

    /* 尝试从异常栈帧读取 PC/LR（仅当从异常中调用时有效） */
    uint32_t* frame = (uint32_t*)dbg_read_msp();
    dbg_puts("  Stack frame (if in exception):");
    dbg_printf("    R0=0x%x  R1=0x%x  R2=0x%x  R3=0x%x\n",
               frame[0], frame[1], frame[2], frame[3]);
    dbg_printf("    R12=0x%x  LR=0x%x  PC=0x%x  xPSR=0x%x\n",
               frame[4], frame[5], frame[6], frame[7]);
}

/* =========================================================
 * 断言与检查点
 * ========================================================= */

/** 断言：cond 为假时打印消息和 CPU 快照后退出 */
#define dbg_assert(cond) do { \
    if (!(cond)) { \
        dbg_puts("\n!!! ASSERTION FAILED !!!"); \
        dbg_printf("  File: %s, Line: %u\n", __FILE__, __LINE__); \
        dbg_printf("  Condition: %s\n", #cond); \
        dbg_cpu_snapshot(); \
        _sh_exit(99); \
    } \
} while(0)

/** 检查点：无侵入式标记（类似 printf 但不影响逻辑） */
#define DBG_CHECKPOINT(msg)  dbg_printf("  [%s:%u] %s\n", __FILE__, __LINE__, msg)

/* =========================================================
 * 便捷宏
 * ========================================================= */

/** 启动时打印识别信息 */
#define DBG_INIT()  dbg_puts("\n=== LightNet Debug Console ===\n")

#define DBG_PRINT(fmt, ...)  dbg_printf(fmt, ##__VA_ARGS__)
#define DBG_ASSERT(cond)     dbg_assert(cond)
#define DBG_DUMP(ptr, len)   dbg_hexdump((const void*)(ptr), (len))
#define DBG_SNAPSHOT()       dbg_cpu_snapshot()

#define DBG_PASS(msg)  dbg_puts("[PASS] " msg)
#define DBG_FAIL(msg)  dbg_puts("[FAIL] " msg); _sh_exit(1)

#ifdef __cplusplus
}
#endif

#endif /* LN_FVP_DEBUG_H */
