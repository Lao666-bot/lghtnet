/**
 * ln_log.h — LightNet 运行时日志系统
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * 设计参考 TensorFlow Lite Micro ErrorReporter + Zephyr LOG_MODULE:
 *   - 5 级日志: ERROR / WARN / INFO / DEBUG / VERBOSE
 *   - 编译时全局级别控制（LN_LOG_LEVEL），低于该级别代码被完全剔除
 *   - 运行时模块级过滤（可选）
 *   - 零依赖，纯 C99，嵌入式友好
 *   - 默认输出到 semihosting / UART（由平台宏控制）
 *
 * 用法:
 *   #define LN_LOG_LEVEL LN_LOG_DEBUG   // 在编译时设置
 *   #include "ln_log.h"
 *
 *   LN_LOG_ERR("arena", "OOM: arena %d, requested %u", id, nbytes);
 *   LN_LOG_WRN("runtime", "unexpected opcode %d at step %d", op, idx);
 *   LN_LOG_INF("init", "model loaded: %u steps, %u tensors", ns, nt);
 *   LN_LOG_DBG("conv2d", "tile: ic0=%d, ic_end=%d, N=%d", ic0, ie, N);
 *   LN_LOG_VBS("memcpy", "src=%p dst=%p len=%u", s, d, n);
 *
 * 编译时禁用所有日志:
 *   #define LN_LOG_LEVEL LN_LOG_NONE
 *
 * 集成到现有 kernel:
 *   在每个 .c 文件顶部 #include "ln_log.h" 即可，零代码改动。
 *
 * License: Apache-2.0
 */

#ifndef LN_LOG_H
#define LN_LOG_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================
 * 日志级别定义
 * ========================================================= */

#define LN_LOG_NONE     0   /* 禁用所有日志 */
#define LN_LOG_ERROR    1   /* 致命错误 */
#define LN_LOG_WARN     2   /* 警告 */
#define LN_LOG_INFO     3   /* 关键信息 */
#define LN_LOG_DEBUG    4   /* 调试详情 */
#define LN_LOG_VERBOSE  5   /* 极端细节 */

#ifndef LN_LOG_LEVEL
/* 默认：release 关闭 debug，debug 开启 info */
#ifdef NDEBUG
#define LN_LOG_LEVEL  LN_LOG_WARN
#else
#define LN_LOG_LEVEL  LN_LOG_INFO
#endif
#endif

/* =========================================================
 * 输出后端（平台相关）
 * 
 * 用户可以定义 LN_LOG_PUTS(str) 和 LN_LOG_PUTC(ch) 宏
 * 来重定向输出。默认使用 semihosting。
 * ========================================================= */

#ifndef LN_LOG_PUTC
/* ARM semihosting SYS_WRITEC = 0x03 */
#if defined(__arm__) || defined(__aarch64__)
#define LN_LOG_PUTC(c) do { \
    char _c = (char)(c); \
    __asm volatile("mov r0, #0x03\n" "mov r1, %0\n" "bkpt #0xAB\n" \
        :: "r"(&_c) : "r0", "r1", "memory"); \
} while(0)
#else
/* PC host: 使用 putchar（测试专用） */
#include <stdio.h>
#define LN_LOG_PUTC(c) putchar((int)(c))
#endif
#endif

#ifndef LN_LOG_PUTS
#if defined(__arm__) || defined(__aarch64__)
#define LN_LOG_PUTS(s) do { \
    __asm volatile("mov r0, #0x04\n" "mov r1, %0\n" "bkpt #0xAB\n" \
        :: "r"(s) : "r0", "r1", "memory"); \
} while(0)
#else
#include <stdio.h>
#define LN_LOG_PUTS(s) fputs((s), stdout)
#endif
#endif

/* =========================================================
 * 内部格式化辅助
 * ========================================================= */

static inline void _ln_log_putu(uint32_t n) {
    char buf[12]; int i = 10;
    buf[11] = '\0';
    if (n == 0) { LN_LOG_PUTC('0'); return; }
    while (n > 0 && i >= 0) { buf[i--] = (char)('0' + (n % 10)); n /= 10; }
    i++;
    while (i <= 10) LN_LOG_PUTC(buf[i++]);
}

static inline void _ln_log_putx(uint32_t n) {
    for (int shift = 28; shift >= 0; shift -= 4) {
        int d = (n >> shift) & 0xF;
        LN_LOG_PUTC((char)(d < 10 ? '0' + d : 'A' + d - 10));
    }
}

static inline void _ln_log_putd(int32_t n) {
    if (n < 0) { LN_LOG_PUTC('-'); n = -n; }
    _ln_log_putu((uint32_t)n);
}

/* =========================================================
 * 日志宏 — 编译时条件编译，零运行时开销
 * ========================================================= */

#if LN_LOG_LEVEL >= LN_LOG_ERROR
#define _LN_LOG_ERR(tag, fmt, ...) do { \
    LN_LOG_PUTS("[ERR] "); LN_LOG_PUTS(tag); LN_LOG_PUTS(": "); \
    _ln_log_impl(fmt, ##__VA_ARGS__); LN_LOG_PUTC('\n'); \
} while(0)
#else
#define _LN_LOG_ERR(tag, fmt, ...) ((void)0)
#endif

#if LN_LOG_LEVEL >= LN_LOG_WARN
#define _LN_LOG_WRN(tag, fmt, ...) do { \
    LN_LOG_PUTS("[WRN] "); LN_LOG_PUTS(tag); LN_LOG_PUTS(": "); \
    _ln_log_impl(fmt, ##__VA_ARGS__); LN_LOG_PUTC('\n'); \
} while(0)
#else
#define _LN_LOG_WRN(tag, fmt, ...) ((void)0)
#endif

#if LN_LOG_LEVEL >= LN_LOG_INFO
#define _LN_LOG_INF(tag, fmt, ...) do { \
    LN_LOG_PUTS("[INF] "); LN_LOG_PUTS(tag); LN_LOG_PUTS(": "); \
    _ln_log_impl(fmt, ##__VA_ARGS__); LN_LOG_PUTC('\n'); \
} while(0)
#else
#define _LN_LOG_INF(tag, fmt, ...) ((void)0)
#endif

#if LN_LOG_LEVEL >= LN_LOG_DEBUG
#define _LN_LOG_DBG(tag, fmt, ...) do { \
    LN_LOG_PUTS("[DBG] "); LN_LOG_PUTS(tag); LN_LOG_PUTS(": "); \
    _ln_log_impl(fmt, ##__VA_ARGS__); LN_LOG_PUTC('\n'); \
} while(0)
#else
#define _LN_LOG_DBG(tag, fmt, ...) ((void)0)
#endif

#if LN_LOG_LEVEL >= LN_LOG_VERBOSE
#define _LN_LOG_VBS(tag, fmt, ...) do { \
    LN_LOG_PUTS("[VBS] "); LN_LOG_PUTS(tag); LN_LOG_PUTS(": "); \
    _ln_log_impl(fmt, ##__VA_ARGS__); LN_LOG_PUTC('\n'); \
} while(0)
#else
#define _LN_LOG_VBS(tag, fmt, ...) ((void)0)
#endif

/* =========================================================
 * 简化宏 — 不区分 tag
 * ========================================================= */

#define LN_LOG_ERR(fmt, ...)  _LN_LOG_ERR("lightnet", fmt, ##__VA_ARGS__)
#define LN_LOG_WRN(fmt, ...)  _LN_LOG_WRN("lightnet", fmt, ##__VA_ARGS__)
#define LN_LOG_INF(fmt, ...)  _LN_LOG_INF("lightnet", fmt, ##__VA_ARGS__)
#define LN_LOG_DBG(fmt, ...)  _LN_LOG_DBG("lightnet", fmt, ##__VA_ARGS__)
#define LN_LOG_VBS(fmt, ...)  _LN_LOG_VBS("lightnet", fmt, ##__VA_ARGS__)

/* 带标签的模块日志（推荐） */
#define LN_ERR(tag, fmt, ...)  _LN_LOG_ERR(tag, fmt, ##__VA_ARGS__)
#define LN_WRN(tag, fmt, ...)  _LN_LOG_WRN(tag, fmt, ##__VA_ARGS__)
#define LN_INF(tag, fmt, ...)  _LN_LOG_INF(tag, fmt, ##__VA_ARGS__)
#define LN_DBG(tag, fmt, ...)  _LN_LOG_DBG(tag, fmt, ##__VA_ARGS__)
#define LN_VBS(tag, fmt, ...)  _LN_LOG_VBS(tag, fmt, ##__VA_ARGS__)

/* =========================================================
 * 微型格式化引擎（支持 %d %u %x %s %c %%）
 * ========================================================= */

static inline void _ln_log_impl(const char* fmt, ...) {
    const char* p = fmt;
    /* 用 char* 指针模拟 va_list 在 -nostdlib 下 */
    const char** argp = &fmt + 1; /* 指向第一个可变参数 */
    int argi = 0;

    while (*p) {
        if (*p == '%' && *(p+1)) {
            p++;
            switch (*p) {
            case 'd': {
                int32_t v = (int32_t)(uintptr_t)argp[argi++];
                _ln_log_putd(v);
                break;
            }
            case 'u': {
                uint32_t v = (uint32_t)(uintptr_t)argp[argi++];
                _ln_log_putu(v);
                break;
            }
            case 'x': {
                uint32_t v = (uint32_t)(uintptr_t)argp[argi++];
                LN_LOG_PUTS("0x");
                _ln_log_putx(v);
                break;
            }
            case 'p': {
                uint32_t v = (uint32_t)(uintptr_t)argp[argi++];
                LN_LOG_PUTS("0x");
                _ln_log_putx(v);
                break;
            }
            case 's': {
                const char* s = (const char*)(uintptr_t)argp[argi++];
                if (s) LN_LOG_PUTS(s); else LN_LOG_PUTS("(null)");
                break;
            }
            case 'c':
                LN_LOG_PUTC((char)(uintptr_t)argp[argi++]);
                break;
            case '%':
                LN_LOG_PUTC('%');
                break;
            default:
                LN_LOG_PUTC('%');
                LN_LOG_PUTC(*p);
                break;
            }
            p++;
        } else {
            LN_LOG_PUTC(*p++);
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* LN_LOG_H */
