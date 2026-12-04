// Waveform testbench for the paper figure fig_wave (RTL, clock-gated snn_core).
// Feeds two windows of chb01_03 with GAP idle cycles between steps, as in real-time operation where
// a step arrives every 31.25 ms: window WA (rejected by the gate) and window WB (passed to the SNN).
// Dumps a few signals to wave.vcd and prints the results, which must match hw_out_gated.txt.
`timescale 1ns / 1ps
module tb_wave;
    parameter VEC = "vec/";
    parameter WA = 485, WB = 756, GAP = 6;
    localparam T = 128, MAXW = 4096;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg  [31:0]  params [0:4];
    reg  [143:0] steps  [0:MAXW*T-1];
    reg          step_valid = 0;
    wire         step_ready;
    reg  [143:0] step_counts = 0;
    wire         res_valid, res_gate_on, overflow;
    wire signed [31:0] res_g, res_d;
    wire [31:0]  res_l1, res_l2, res_ev, res_cyc;

    snn_core #(.W1_FILE({VEC, "w1.mem"}), .W2_FILE({VEC, "w2.mem"}), .WD_FILE({VEC, "wd.mem"}),
               .GW_FILE({VEC, "gw.mem"})) dut (
        .clk(clk), .rst(rst), .step_valid(step_valid), .step_ready(step_ready), .step_counts(step_counts),
        .gate_bypass(1'b0), .theta1(params[1][15:0]), .theta2(params[2][15:0]), .gate_thr(params[3]),
        .res_valid(res_valid), .res_gate_on(res_gate_on), .res_g(res_g), .res_d(res_d),
        .res_l1_spikes(res_l1), .res_l2_spikes(res_l2), .res_in_events(res_ev), .res_cycles(res_cyc),
        .overflow(overflow), .w_we(1'b0), .w_sel(2'd0), .w_addr(10'd0), .w_data(96'd0));

    // signals for the figure
    wire       gclk  = dut.gclk;
    wire       ce    = dut.ce;
    wire [2:0] st    = dut.st;
    wire [1:0] l1_state = dut.u_l1.state;
    wire [1:0] l2_state = dut.u_l2.state;

    task run_window(input integer w);
        integer t;
        begin
            for (t = 0; t < T; t = t + 1) begin
                repeat (GAP) @(negedge clk);
                step_counts = steps[w*T + t];
                step_valid = 1;
                while (!step_ready) @(negedge clk);
                @(negedge clk);
                step_valid = 0;
            end
            while (!res_valid) @(posedge clk);
            $display("WINDOW %0d g %0d on %0d d %0d l1 %0d l2 %0d ev %0d cyc %0d", w, res_g, res_gate_on, res_d,
                     res_l1, res_l2, res_ev, res_cyc);
            repeat (20) @(negedge clk);
        end
    endtask

    initial begin
        $readmemh({VEC, "params.mem"}, params);
        $readmemh({VEC, "steps.mem"}, steps);
        $dumpfile("wave.vcd");
        $dumpvars(0, clk, gclk, ce, rst, step_valid, step_ready, st, l1_state, l2_state, res_valid, res_gate_on);
        repeat (5) @(posedge clk);
        rst <= 0;
        run_window(WA);
        run_window(WB);
        $finish;
    end
endmodule
