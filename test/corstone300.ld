/*
 * corstone300.ld — Corstone-300 link script (boot from ITCM)
 */

MEMORY
{
    ITCM  (rx)  : ORIGIN = 0x00000000, LENGTH = 512K
    DTCM  (rw)  : ORIGIN = 0x20000000, LENGTH = 512K
    BRAM  (rwx) : ORIGIN = 0x11000000, LENGTH = 1M
    SRAM  (rw)  : ORIGIN = 0x31000000, LENGTH = 2M
}

ENTRY(Reset_Handler)

SECTIONS
{
    .text 0x00000000 :
    {
        KEEP(*(.vectors))
        *(.text*)
        *(.rodata*)
        . = ALIGN(4);
    } > ITCM

    .data : AT(ADDR(.text) + SIZEOF(.text))
    {
        _data_start = .;
        *(.data*)
        . = ALIGN(4);
        _data_end = .;
    } > DTCM

    .bss :
    {
        _bss_start = .;
        *(.bss*)
        *(COMMON)
        . = ALIGN(4);
        _bss_end = .;
    } > DTCM

    .stack (NOLOAD) :
    {
        . = ALIGN(8);
        _stack_start = .;
        . += 64K;
        _stack_top = .;
    } > DTCM

    .model_arena (NOLOAD) :
    {
        . = ALIGN(8);
        _arena_start = .;
    } > SRAM
}
