/**
 * test_fvp_debug_demo.c — ln_fvp_debug.h 完整功能演示
 *
 * 编译: arm-none-eabi-gcc -mcpu=cortex-m33 -mthumb -g -Og -std=c99
 *         -nostdlib -ffreestanding -T test/corstone300_bram.ld
 *         test/startup_cm55.s test/test_fvp_debug_demo.c -lgcc
 *         -o build/test_fvp_demo.elf
 *
 * FVP:  -C cpu0.semihosting-enable=1 -a build/test_fvp_demo.elf
 */

#include "ln_fvp_debug.h"

static void demo_all_features(void)
{
    /* ---- printf 风格格式化 ---- */
    DBG_PRINT("=== Feature Demo ===\n");
    DBG_PRINT("Signed:   %d\n", -42);
    DBG_PRINT("Unsigned: %u\n", 65535);
    DBG_PRINT("Hex:      %x\n", 0xDEADBEEF);
    DBG_PRINT("String:   %s\n", "hello from FVP");
    DBG_PRINT("Percent:  %%\n");

    /* ---- 十六进制 dump ---- */
    static const uint8_t data[] = {
        0x4C, 0x4E, 0x00, 0x02,  /* LN v2 magic */
        0x00, 0x01, 0x00, 0x01,  /* some counters */
        0x54, 0x46, 0x4C, 0x33,  /* TFL3 magic */
        0x48, 0x65, 0x6C, 0x6C, 0x6F  /* "Hello" */
    };
    DBG_PRINT("\nHex dump of %u bytes at 0x%x:\n", (uint32_t)sizeof(data), (uint32_t)(uintptr_t)data);
    DBG_DUMP(data, sizeof(data));

    /* ---- 位域可视化 ---- */
    uint32_t reg = 0x40000000 | (3 << 8) | (0xAB << 0);
    DBG_PRINT("\nRegister bits:\n  ");
    dbg_putx_bits(reg);
    _sh_writec('\n');

    /* ---- CPU 快照 ---- */
    DBG_PRINT("\n");
    DBG_SNAPSHOT();

    /* ---- 断言 ---- */
    DBG_ASSERT(1 == 1);
    DBG_PRINT("\nAssertions work.\n");
}

int main(void)
{
    DBG_INIT();

    DBG_PRINT("Build: %s %s\n", __DATE__, __TIME__);
    DBG_PRINT("CPU: Cortex-M55 (FVP Corstone-300)\n");
    DBG_PRINT("Debug: semihosting, no GDB needed\n\n");

    demo_all_features();

    DBG_PRINT("\n=== Demo Complete ===\n");
    return _sh_exit(0);
}
