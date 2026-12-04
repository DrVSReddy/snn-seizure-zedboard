// Glitch-free clock gate.
// Synthesis (Vivado defines SYNTHESIS): a BUFGCE global clock buffer with clock enable, so the gated
// clock tree stops toggling while ce is low.
// Simulation of the RTL: the equivalent latch-based model (ce is captured while clk is low).
// The gate-level netlist (write_verilog -mode funcsim) contains the BUFGCE primitive itself.
`timescale 1ns / 1ps
module clk_gate (
    input  wire clk,
    input  wire ce,
    output wire gclk
);
`ifdef SYNTHESIS
    BUFGCE u_bufgce (.I(clk), .CE(ce), .O(gclk));
`else
    reg en_l = 1'b1;
    always @(clk or ce) if (!clk) en_l = ce;
    assign gclk = clk & en_l;
`endif
endmodule
