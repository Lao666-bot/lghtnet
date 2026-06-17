/**
 * arm_startup.c — Minimal Cortex-M3 startup for QEMU semihosting
 *
 * Provides vector table, Reset_Handler, and minimal libc stubs
 * (memset, memcpy) since we compile with -nostdlib.
 */

#include <stdint.h>
#include <stddef.h>

/* Main entry (defined in test file) */
extern int main(void);

/* =========================================================
 * Minimal memcpy / memset for -nostdlib
 * ========================================================= */
void* memcpy(void* dst, const void* src, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    while (n--) *d++ = *s++;
    return dst;
}
void* memset(void* dst, int c, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    while (n--) *d++ = (uint8_t)c;
    return dst;
}

/* strncpy / strcmp — needed by ln_runtime.c (custom kernel lookup) */
char* strncpy(char* dst, const char* src, size_t n) {
    size_t i;
    for (i = 0; i < n && src[i]; i++) dst[i] = src[i];
    for (; i < n; i++) dst[i] = '\0';
    return dst;
}
int strcmp(const char* a, const char* b) {
    while (*a && *a == *b) { a++; b++; }
    return *(const unsigned char*)a - *(const unsigned char*)b;
}

/* __errno stub — needed by libm */
int* __errno(void) { static int e = 0; return &e; }

/* Weak tanhf stub — conv2d.c may reference it via ln_act_apply */
float __attribute__((weak)) tanhf(float x) { return x; }
float __attribute__((weak)) expf(float x) { return 1.0f; }

/* =========================================================
 * Semihosting exit handler for Default_Handler
 * ========================================================= */
void Default_Handler(void) {
    __asm__ volatile (
        "ldr r0, =0x18\n"
        "ldr r1, =0x20026\n"
        "bkpt 0xAB\n"
    );
    while(1);
}

void Reset_Handler(void) {
    main();
    Default_Handler(); /* semihosting exit */
}

/* Vector table — must be placed at 0x00000000 */
__attribute__((section(".vectors")))
const uint32_t vector_table[] = {
    (uint32_t)0x20010000,           /* [0] Initial SP — top of 64KB SRAM */
    (uint32_t)&Reset_Handler,       /* [1] Reset */
    (uint32_t)&Default_Handler,     /* [2] NMI */
    (uint32_t)&Default_Handler,     /* [3] HardFault */
    (uint32_t)&Default_Handler,     /* [4] MemManage */
    (uint32_t)&Default_Handler,     /* [5] BusFault */
    (uint32_t)&Default_Handler,     /* [6] UsageFault */
    0, 0, 0, 0,                     /* 7-10 reserved */
    (uint32_t)&Default_Handler,     /* [11] SVCall */
    (uint32_t)&Default_Handler,     /* [12] DebugMonitor */
    0,                               /* [13] reserved */
    (uint32_t)&Default_Handler,     /* [14] PendSV */
    (uint32_t)&Default_Handler,     /* [15] SysTick */
};
