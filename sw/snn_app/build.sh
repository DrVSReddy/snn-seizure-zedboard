#!/bin/sh
# Builds snn_app.elf with the ARM GCC shipped with Vivado/Vitis 2025.1.
set -e
GCC=${ARM_GCC:-/c/Xilinx/2025.1/gnu/aarch32/nt/gcc-arm-none-eabi/bin/arm-none-eabi-gcc.exe}
cd "$(dirname "$0")"
"$GCC" -mcpu=cortex-a9 -marm -O2 -ffreestanding -nostdlib -mno-unaligned-access -Wall -Wextra \
    -T link.ld startup.S main.c -o snn_app.elf
echo "built $(pwd)/snn_app.elf"
