/* Bare-metal test program for the SNN core on the ZedBoard (Cortex-A9 core 0, no OS, no BSP).
 *
 * The laptop (xsdb, hardware/board/run_board.tcl) writes an input blob to DDR at IN_ADDR, starts this
 * program and later reads the results from OUT_ADDR. Blob layout (little-endian uint32):
 *   [0] magic 0x534E4E31  [1] n_win  [2] theta1  [3] theta2  [4] gate_thr  [5] n_bypass
 *   [6..] W1: 288 words of 96 bit (3 uint32 each), W2: 512 x 3, wd: 64, gate: 18,
 *   then steps: n_win x 128 x 5 uint32 (bits 143:0 of each step, 4.5 words used).
 * Pass 0 runs the first n_bypass windows with the gate bypassed, pass 1 all windows with gating.
 * Results: OUT_ADDR + pass * OUT_PASS, 8 uint32 per window:
 *   g, gate_on, d, l1_spikes, l2_spikes, in_events, core_cycles, status.
 * STAT_ADDR: [0] 0x444F4E45 when finished (or 0xBAD00000 | code on error), [1] pass, [2] window,
 *   [3..4] global-timer ticks of pass 0, [5..6] of pass 1 (timer clock = CPU clock / 2).
 */
#include <stdint.h>

#define SNN_BASE   0x40000000u   /* from build_board.tcl: ADDRESS 0x40000000 RANGE 0x1000 */
#define IN_ADDR    0x10000000u
#define OUT_ADDR   0x18000000u
#define OUT_PASS   0x01000000u
#define STAT_ADDR  0x17F00000u
#define GTIMER     0xF8F00200u

#define REG(o) (*(volatile uint32_t *)(SNN_BASE + (o)))
#define MEM(a) ((volatile uint32_t *)(a))

enum { CTRL = 0x00, STATUS = 0x04, THETA1 = 0x08, THETA2 = 0x0C, GATE_THR = 0x10, WADDR = 0x14,
       WDATA0 = 0x18, WCOMMIT = 0x24, STEP0 = 0x28, STEP_PUSH = 0x3C, RES_G = 0x40, RES_D = 0x44,
       RES_ON = 0x48, RES_L1 = 0x4C, RES_L2 = 0x50, RES_EV = 0x54, RES_CYC = 0x58, RES_ACK = 0x5C,
       RES_COUNT = 0x60, ID = 0x64 };

static volatile uint32_t *const stat = MEM(STAT_ADDR);

static void fail(uint32_t code) {
    stat[0] = 0xBAD00000u | code;
    for (;;) __asm__ volatile("wfe");
}

static uint64_t gtimer(void) {
    uint32_t hi, lo;
    do {
        hi = MEM(GTIMER)[1];
        lo = MEM(GTIMER)[0];
    } while (hi != MEM(GTIMER)[1]);
    return ((uint64_t)hi << 32) | lo;
}

static void load_table(uint32_t sel, uint32_t n, uint32_t words_per_entry, const volatile uint32_t *src) {
    for (uint32_t a = 0; a < n; a++) {
        REG(WADDR) = (sel << 16) | a;
        REG(WDATA0) = src[a * words_per_entry];
        REG(WDATA0 + 4) = words_per_entry > 1 ? src[a * words_per_entry + 1] : 0;
        REG(WDATA0 + 8) = words_per_entry > 2 ? src[a * words_per_entry + 2] : 0;
        REG(WCOMMIT) = 1;
    }
}

int main(void) {
    const volatile uint32_t *in = MEM(IN_ADDR);
    for (int i = 0; i < 8; i++) stat[i] = 0;
    MEM(GTIMER)[2] = 1;                                   /* enable the global timer */

    if (in[0] != 0x534E4E31u) fail(1);
    if (REG(ID) != 0x534E4E01u) fail(2);
    uint32_t n_win = in[1], n_bypass = in[5];

    const volatile uint32_t *p = in + 6;
    REG(CTRL) = 1;                                        /* hold the core in reset while loading */
    load_table(0, 288, 3, p); p += 288 * 3;
    load_table(1, 512, 3, p); p += 512 * 3;
    load_table(2, 64, 1, p);  p += 64;
    load_table(3, 18, 1, p);  p += 18;
    const volatile uint32_t *steps = p;
    REG(THETA1) = in[2];
    REG(THETA2) = in[3];
    REG(GATE_THR) = in[4];

    for (uint32_t pass = 0; pass < 2; pass++) {
        uint32_t bypass = pass == 0, nw = pass == 0 ? n_bypass : n_win;
        volatile uint32_t *out = MEM(OUT_ADDR + pass * OUT_PASS);
        REG(CTRL) = 1 | (bypass << 1);
        REG(CTRL) = bypass << 1;
        stat[1] = pass;
        uint64_t t0 = gtimer();
        for (uint32_t w = 0; w < nw; w++) {
            stat[2] = w;
            const volatile uint32_t *s = steps + w * 128u * 5u;
            for (uint32_t t = 0; t < 128; t++, s += 5) {
                REG(STEP0) = s[0];
                REG(STEP0 + 4) = s[1];
                REG(STEP0 + 8) = s[2];
                REG(STEP0 + 12) = s[3];
                REG(STEP0 + 16) = s[4];
                uint32_t guard = 0;
                while (!(REG(STATUS) & 1u))
                    if (++guard > 10000000u) fail(3);
                REG(STEP_PUSH) = 1;
            }
            uint32_t guard = 0;
            while (!(REG(STATUS) & 2u))
                if (++guard > 100000000u) fail(4);
            volatile uint32_t *o = out + w * 8u;
            o[0] = REG(RES_G);  o[1] = REG(RES_ON); o[2] = REG(RES_D);  o[3] = REG(RES_L1);
            o[4] = REG(RES_L2); o[5] = REG(RES_EV); o[6] = REG(RES_CYC); o[7] = REG(STATUS);
            REG(RES_ACK) = 1;
        }
        uint64_t dt = gtimer() - t0;
        stat[3 + 2 * pass] = (uint32_t)dt;
        stat[4 + 2 * pass] = (uint32_t)(dt >> 32);
        if (REG(RES_COUNT) != nw) fail(5);
    }
    stat[0] = 0x444F4E45u;
    for (;;) __asm__ volatile("wfe");
}
