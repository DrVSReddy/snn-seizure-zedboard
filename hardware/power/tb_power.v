// Gate-level (routed netlist) testbench for activity-based power analysis of snn_core.
// Loads the weights through the write port (as on the board), then runs the windows back to back
// and checks every result against expected.mem, as tb_snn_core.v does.
// vec/mode.mem: [0] bypass flag, [1] number of windows (0 = all), [2] idle cycles (if > 0: no windows,
// the core stays idle out of reset for that many cycles; used to estimate idle power).
// Prints "LOAD_DONE <time>" when weight loading ends and "RESULT ... t_start_ns t_end_ns" at the end;
// power_sim.tcl records switching activity (SAIF) only between those two points.
`timescale 1ns / 1ps
module tb_power;
    localparam T = 128, MAXW = 4096;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;          // 100 MHz

    reg  [31:0]  params [0:4];
    reg  [143:0] steps  [0:MAXW*T-1];
    reg  [31:0]  expv   [0:MAXW*4-1];
    reg  [95:0]  w1 [0:287];
    reg  [95:0]  w2 [0:511];
    reg  [31:0]  wd [0:63];
    reg  [31:0]  gw [0:17];
    reg  [31:0]  mode [0:2];
    integer n_win, bypass;

    reg          step_valid = 0;
    wire         step_ready;
    reg  [143:0] step_counts = 0;
    wire         res_valid, res_gate_on, overflow;
    wire [31:0]  res_g, res_d, res_l1, res_l2, res_ev, res_cyc;
    reg          w_we = 0;
    reg  [1:0]   w_sel = 0;
    reg  [9:0]   w_addr = 0;
    reg  [95:0]  w_data = 0;
    reg          byp = 0;
    reg  [15:0]  th1 = 0, th2 = 0;
    reg  [31:0]  gthr = 0;

    snn_core dut (
        .clk(clk), .rst(rst), .step_valid(step_valid), .step_ready(step_ready), .step_counts(step_counts),
        .gate_bypass(byp), .theta1(th1), .theta2(th2), .gate_thr(gthr),
        .res_valid(res_valid), .res_gate_on(res_gate_on), .res_g(res_g), .res_d(res_d),
        .res_l1_spikes(res_l1), .res_l2_spikes(res_l2), .res_in_events(res_ev), .res_cycles(res_cyc),
        .overflow(overflow), .w_we(w_we), .w_sel(w_sel), .w_addr(w_addr), .w_data(w_data));

    task wr(input [1:0] sel, input [9:0] a, input [95:0] d);
        begin
            @(negedge clk); w_we = 1; w_sel = sel; w_addr = a; w_data = d;
        end
    endtask

    integer i, w, t, errs, n_on;
    reg signed [31:0] eg, ed;
    reg exp_on;
    reg [63:0] cyc_sum;
    time t0, t1;

    initial begin
        $readmemh("vec/params.mem", params);
        $readmemh("vec/steps.mem", steps);
        $readmemh("vec/expected.mem", expv);
        $readmemh("vec/w1.mem", w1);
        $readmemh("vec/w2.mem", w2);
        $readmemh("vec/wd.mem", wd);
        $readmemh("vec/gw.mem", gw);
        $readmemh("vec/mode.mem", mode);
        bypass = mode[0];
        n_win = (mode[1] != 0 && mode[1] < params[0]) ? mode[1] : params[0];
        byp = bypass[0]; th1 = params[1][15:0]; th2 = params[2][15:0]; gthr = params[3];
        errs = 0; n_on = 0; cyc_sum = 0;
        repeat (30) @(posedge clk);  // wait until glbl GSR (100 ns) is released
        // weight loading, core held in reset (the write port is independent of rst)
        for (i = 0; i < 288; i = i + 1) wr(0, i, w1[i]);
        for (i = 0; i < 512; i = i + 1) wr(1, i, w2[i]);
        for (i = 0; i < 64;  i = i + 1) wr(2, i, {88'd0, wd[i][7:0]});
        for (i = 0; i < 18;  i = i + 1) wr(3, i, {88'd0, gw[i][7:0]});
        @(negedge clk); w_we = 0;
        repeat (4) @(negedge clk);
        rst = 0;
        @(negedge clk);
        t0 = $time;
        $display("LOAD_DONE %0t", t0);
        $stop;                       // power_sim.tcl starts SAIF logging here
        if (mode[2] != 0) begin
            repeat (mode[2]) @(negedge clk);
            n_win = 0;
        end
        for (w = 0; w < n_win; w = w + 1) begin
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
            eg = expv[w*4]; ed = expv[w*4+1];
            exp_on = bypass ? 1'b1 : (eg >= $signed(params[3]));
            if ($signed(res_g) !== eg || res_gate_on !== exp_on || $signed(res_d) !== (exp_on ? ed : 0) ||
                (exp_on && (res_l1 !== expv[w*4+2] || res_l2 !== expv[w*4+3])))
                errs = errs + 1;
            if (res_gate_on) n_on = n_on + 1;
            cyc_sum = cyc_sum + res_cyc;
            if (w < 3) $display("win %0d g %0d on %0d d %0d l1 %0d l2 %0d ev %0d cyc %0d", w, $signed(res_g), res_gate_on, $signed(res_d), res_l1, res_l2, res_ev, res_cyc);
            if (w % 50 == 0) $display("window %0d errs %0d", w, errs);
        end
        @(negedge clk);
        t1 = $time;
        $display("RESULT bypass=%0d windows=%0d gate_on=%0d mismatched_windows=%0d overflow=%0d cyc_mean=%0d t_start_ps=%0t t_end_ps=%0t",
                 bypass, n_win, n_on, errs, overflow, n_win ? cyc_sum / n_win : 0, t0, t1);
        $stop;                       // power_sim.tcl closes the SAIF here
    end
endmodule
