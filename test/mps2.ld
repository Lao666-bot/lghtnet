/*
 * mps2.ld — Minimal linker script for ARM MPS2-AN385 / Cortex-M3 QEMU semihosting
 *
 * MPS2 AN385 memory map:
 *   ZBT SSRAM1 (code+data):  0x00000000 - 0x0003FFFF (256KB)
 *   ZBT SSRAM2/3 (stack):    0x20000000 - 0x203FFFFF (4MB)
 */

MEMORY
{
    FLASH (rx)  : ORIGIN = 0x00000000, LENGTH = 256K
    RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 192K
}

ENTRY(Reset_Handler)

SECTIONS
{
    .vectors : ALIGN(4)
    {
        KEEP(*(.vectors))
        . = ALIGN(4);
    } > FLASH

    .text : ALIGN(4)
    {
        *(.text .text.* .gnu.linkonce.t.*)
        *(.glue_7) *(.glue_7t)
        . = ALIGN(4);
        KEEP(*(.init))
        KEEP(*(.fini))
    } > FLASH

    .rodata : ALIGN(4)
    {
        *(.rodata .rodata.* .gnu.linkonce.r.*)
    } > FLASH

    .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } > FLASH
    .ARM.exidx : {
        __exidx_start = .;
        *(.ARM.exidx* .gnu.linkonce.armexidx.*)
        __exidx_end = .;
    } > FLASH

    __etext = .;

    .data : AT (__etext)
    {
        __data_start = .;
        *(.data .data.*)
        . = ALIGN(4);
        __data_end = .;
    } > RAM

    .bss (NOLOAD) :
    {
        __bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(4);
        __bss_end = .;
    } > RAM

    __StackTop = ORIGIN(RAM) + LENGTH(RAM);
}
