/* Minimal start-up for Cortex-A9 core 0, entered by xsdb after ps7_init (MMU and caches off). */
    .section .text.boot, "ax"
    .global _start
    .arm
_start:
    cpsid   if
    ldr     sp, =_stack_top
    ldr     r0, =__bss_start
    ldr     r1, =__bss_end
    mov     r2, #0
1:  cmp     r0, r1
    strlo   r2, [r0], #4
    blo     1b
    bl      main
2:  wfe
    b       2b
