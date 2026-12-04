// Testbench: feeds every window of an exported recording to snn_core and compares the results with
// the integer software model (expected.mem from export_vectors.py).
//   bypass=1   run the SNN on every window and compare d (and spike counts) on all of them
//   bypass=0   normal gating: compare gate score, gate decision and d (0 when the gate is off)
// Prints one summary line beginning with "RESULT".
`timescale 1ns / 1ps
module tb_snn_core;
    parameter VEC   = "vec/";      // run_xsim.sh copies the selected vector folder here
    parameter MAXW  = 4096;
    localparam T = 128;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;          // 100 MHz

    reg  [31:0]  params [0:4];
    reg  [143:0] steps  [0:MAXW*T-1];
    reg  [31:0]  expv   [0:MAXW*4-1];
    integer n_win, bypass;
    reg  [31:0]  mode [0:0];

    reg          step_valid = 0;
    wire         step_ready;
    reg  [143:0] step_counts = 0;
    wire         res_valid, res_gate_on, overflow;
    wire signed [31:0] res_g, res_d;
    wire [31:0]  res_l1, res_l2, res_ev, res_cyc;

    snn_core #(.W1_FILE({VEC, "w1.mem"}), .W2_FILE({VEC, "w2.mem"}), .WD_FILE({VEC, "wd.mem"}),
               .GW_FILE({VEC, "gw.mem"})) dut (
        .clk(clk), .rst(rst), .step_valid(step_valid), .step_ready(step_ready), .step_counts(step_counts),
        .gate_bypass(bypass[0]), .theta1(params[1][15:0]), .theta2(params[2][15:0]), .gate_thr(params[3]),
        .res_valid(res_valid), .res_gate_on(res_gate_on), .res_g(res_g), .res_d(res_d),
        .res_l1_spikes(res_l1), .res_l2_spikes(res_l2), .res_in_events(res_ev), .res_cycles(res_cyc),
        .overflow(overflow), .w_we(1'b0), .w_sel(2'd0), .w_addr(10'd0), .w_data(96'd0));

    integer w, t, err_g, err_on, err_d, err_s, n_on, fd;
    reg signed [31:0] eg, ed;
    reg [31:0] el1, el2;
    reg exp_on;
    reg [63:0] cyc_sum, cyc_on_sum, cyc_max;

    initial begin
        $readmemh({VEC, "params.mem"}, params);
        $readmemh({VEC, "steps.mem"}, steps);
        $readmemh({VEC, "expected.mem"}, expv);
        n_win = params[0];
        $readmemh({VEC, "mode.mem"}, mode);   // run_xsim.sh writes the bypass flag (the .bat wrappers split "+A=B")
        bypass = mode[0];
        err_g = 0; err_on = 0; err_d = 0; err_s = 0; n_on = 0;
        cyc_sum = 0; cyc_on_sum = 0; cyc_max = 0;
        fd = $fopen(bypass ? "hw_out_bypass.txt" : "hw_out_gated.txt", "w");
        repeat (5) @(posedge clk);
        rst <= 0;
        for (w = 0; w < n_win; w = w + 1) begin
            // drive on the falling edge; the step is taken on the next rising edge with ready high
            for (t = 0; t < T; t = t + 1) begin
                @(negedge clk);
                step_counts = steps[w*T + t];
                step_valid = 1;
                while (!step_ready) @(negedge clk);
                @(posedge clk);
            end
            @(negedge clk);
            step_valid = 0;
            while (!res_valid) @(posedge clk);
            eg = expv[w*4]; ed = expv[w*4+1]; el1 = expv[w*4+2]; el2 = expv[w*4+3];
            exp_on = bypass ? 1'b1 : (eg >= $signed(params[3]));
            if (res_g !== eg) err_g = err_g + 1;
            if (res_gate_on !== exp_on) err_on = err_on + 1;
            if (res_d !== (exp_on ? ed : 0)) err_d = err_d + 1;
            if (exp_on && (res_l1 !== el1 || res_l2 !== el2)) err_s = err_s + 1;
            if (res_gate_on) begin n_on = n_on + 1; cyc_on_sum = cyc_on_sum + res_cyc; end
            cyc_sum = cyc_sum + res_cyc;
            if (res_cyc > cyc_max) cyc_max = res_cyc;
            $fdisplay(fd, "%0d %0d %0d %0d %0d %0d %0d %0d", w, res_g, res_gate_on, res_d, res_l1, res_l2,
                      res_ev, res_cyc);
            if ((err_g | err_on | err_d | err_s) != 0 && w < 3)
                $display("window %0d: g %0d/%0d on %0d/%0d d %0d/%0d l1 %0d/%0d l2 %0d/%0d", w, res_g, eg,
                         res_gate_on, exp_on, res_d, ed, res_l1, el1, res_l2, el2);
        end
        $fclose(fd);
        $display("RESULT bypass=%0d windows=%0d gate_on=%0d err_g=%0d err_on=%0d err_d=%0d err_spk=%0d overflow=%0d cyc_mean=%0d cyc_mean_on=%0d cyc_max=%0d",
                 bypass, n_win, n_on, err_g, err_on, err_d, err_s, overflow, cyc_sum / n_win,
                 n_on ? cyc_on_sum / n_on : 0, cyc_max);
        $finish;
    end
endmodule
