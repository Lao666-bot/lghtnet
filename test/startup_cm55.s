/*
 * startup_cm55.s — Cortex-M55 startup for Corstone-300 FVP
 * Uses .cpu cortex-m33 for broader GCC as compatibility.
 */

    .syntax unified
    .cpu cortex-m33
    .thumb

    .section .vectors, "a"
    .align 2

    .globl __vector_table
__vector_table:
    .word _stack_top
    .word Reset_Handler
    .word NMI_Handler
    .word HardFault_Handler
    .word MemManage_Handler
    .word BusFault_Handler
    .word UsageFault_Handler
    .word 0
    .word 0
    .word 0
    .word 0
    .word SVC_Handler
    .word 0
    .word 0
    .word PendSV_Handler
    .word SysTick_Handler

    .text
    .thumb_func
    .globl Reset_Handler
Reset_Handler:
    ldr r0, =_bss_start
    ldr r1, =_bss_end
    mov r2, #0
    cmp r0, r1
    beq 2f
1:  str r2, [r0], #4
    cmp r0, r1
    bne 1b
2:
    bl main
    b .

    .weak NMI_Handler
    .weak HardFault_Handler
    .weak MemManage_Handler
    .weak BusFault_Handler
    .weak UsageFault_Handler
    .weak SVC_Handler
    .weak PendSV_Handler
    .weak SysTick_Handler

    .thumb_func
NMI_Handler: b .
    .thumb_func
HardFault_Handler: b .
    .thumb_func
MemManage_Handler: b .
    .thumb_func
BusFault_Handler: b .
    .thumb_func
UsageFault_Handler: b .
    .thumb_func
SVC_Handler: bx lr
    .thumb_func
PendSV_Handler: bx lr
    .thumb_func
SysTick_Handler: bx lr

    .end
