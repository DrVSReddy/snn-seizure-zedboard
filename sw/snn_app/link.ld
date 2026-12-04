/* Program in DDR at 1 MB; input blob, status and results live higher up (see main.c). */
ENTRY(_start)
MEMORY { DDR (rwx) : ORIGIN = 0x00100000, LENGTH = 15M }
SECTIONS {
    .text : { *(.text.boot) *(.text*) *(.rodata*) } > DDR
    .data : { *(.data*) } > DDR
    .bss (NOLOAD) : ALIGN(8) {
        __bss_start = .;
        *(.bss*) *(COMMON)
        . = ALIGN(8);
        __bss_end = .;
        . = . + 0x10000;
        _stack_top = .;
    } > DDR
}
