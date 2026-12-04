// Testbench for snn_axi: an AXI4-Lite master does what the ARM program does (load all weights through
// the registers, then per window push 128 steps and read the result) and compares with expected.mem.
// Pass 1: gate bypass on the first NB windows. Pass 2: normal gating on all windows.
`timescale 1ns / 1ps
module tb_snn_axi;
    parameter VEC = "vec/";
    parameter NB  = 20;
    parameter MAXW = 4096;
    localparam T = 128;

    reg clk = 0, aresetn = 0;
    always #5 clk = ~clk;

    reg  [7:0]  awaddr = 0, araddr = 0;
    reg         awvalid = 0, wvalid = 0, bready = 1, arvalid = 0, rready = 1;
    reg  [31:0] wdata_r = 0;
    wire        awready, wready, bvalid, arready, rvalid;
    wire [1:0]  bresp, rresp;
    wire [31:0] rdata;

    snn_axi dut (
        .s_axi_aclk(clk), .s_axi_aresetn(aresetn),
        .s_axi_awaddr(awaddr), .s_axi_awprot(3'd0), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata_r), .s_axi_wstrb(4'hf), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arprot(3'd0), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready));

    task wr(input [7:0] a, input [31:0] d);
        begin
            @(negedge clk); awaddr = a; wdata_r = d; awvalid = 1; wvalid = 1;
            @(posedge clk); while (!awready) @(posedge clk);
            @(negedge clk); awvalid = 0; wvalid = 0;
            while (!bvalid) @(posedge clk);
            @(posedge clk);
        end
    endtask

    task rd(input [7:0] a, output [31:0] d);
        begin
            @(negedge clk); araddr = a; arvalid = 1;
            @(posedge clk); while (!arready) @(posedge clk);
            @(negedge clk); arvalid = 0;
            while (!rvalid) @(posedge clk);
            d = rdata;
            @(posedge clk);
        end
    endtask

    reg [31:0]  params [0:4];
    reg [143:0] steps  [0:MAXW*T-1];
    reg [31:0]  expv   [0:MAXW*4-1];
    reg [95:0]  w1 [0:287];
    reg [95:0]  w2 [0:511];
    reg [7:0]   wd [0:63];
    reg [7:0]   gw [0:17];

    integer i, w, t, pass, nwin, errs, n_on;
    reg [31:0] v, g, d, on, l1, l2, id;
    reg signed [31:0] eg;
    reg exp_on;

    task load_word(input [1:0] sel, input [9:0] addr, input [95:0] word);
        begin
            wr(8'h14, {14'd0, sel, 6'd0, addr});
            wr(8'h18, word[31:0]); wr(8'h1C, word[63:32]); wr(8'h20, word[95:64]);
            wr(8'h24, 32'd1);
        end
    endtask

    initial begin
        $readmemh({VEC, "params.mem"}, params);
        $readmemh({VEC, "steps.mem"}, steps);
        $readmemh({VEC, "expected.mem"}, expv);
        $readmemh({VEC, "w1.mem"}, w1);
        $readmemh({VEC, "w2.mem"}, w2);
        $readmemh({VEC, "wd.mem"}, wd);
        $readmemh({VEC, "gw.mem"}, gw);
        repeat (5) @(posedge clk);
        aresetn = 1;
        rd(8'h64, id);
        if (id !== 32'h534E4E01) $display("ERROR: ID register reads %h", id);
        for (i = 0; i < 288; i = i + 1) load_word(2'd0, i, w1[i]);
        for (i = 0; i < 512; i = i + 1) load_word(2'd1, i, w2[i]);
        for (i = 0; i < 64;  i = i + 1) load_word(2'd2, i, {88'd0, wd[i]});
        for (i = 0; i < 18;  i = i + 1) load_word(2'd3, i, {88'd0, gw[i]});
        wr(8'h08, params[1]); wr(8'h0C, params[2]); wr(8'h10, params[3]);
        for (pass = 0; pass < 2; pass = pass + 1) begin
            wr(8'h00, pass == 0 ? 32'h3 : 32'h1);   // reset, select mode
            wr(8'h00, pass == 0 ? 32'h2 : 32'h0);   // release
            nwin = pass == 0 ? NB : params[0];
            errs = 0; n_on = 0;
            for (w = 0; w < nwin; w = w + 1) begin
                for (t = 0; t < T; t = t + 1) begin
                    wr(8'h28, steps[w*T+t][31:0]);   wr(8'h2C, steps[w*T+t][63:32]);
                    wr(8'h30, steps[w*T+t][95:64]);  wr(8'h34, steps[w*T+t][127:96]);
                    wr(8'h38, {16'd0, steps[w*T+t][143:128]});
                    v = 0; while (!v[0]) rd(8'h04, v);
                    wr(8'h3C, 32'd1);
                end
                v = 0; while (!v[1]) rd(8'h04, v);
                rd(8'h40, g); rd(8'h44, d); rd(8'h48, on); rd(8'h4C, l1); rd(8'h50, l2);
                wr(8'h5C, 32'd1);
                eg = expv[w*4];
                exp_on = (pass == 0) ? 1'b1 : (eg >= $signed(params[3]));
                if (g !== expv[w*4] || on[0] !== exp_on || d !== (exp_on ? expv[w*4+1] : 32'd0) ||
                    (exp_on && (l1 !== expv[w*4+2] || l2 !== expv[w*4+3]))) begin
                    errs = errs + 1;
                    if (errs < 4) $display("pass %0d window %0d: g %0d d %0d on %0d (expected g %0d d %0d)", pass, w,
                                           g, d, on, expv[w*4], expv[w*4+1]);
                end
                if (on[0]) n_on = n_on + 1;
            end
            rd(8'h60, v);
            $display("RESULT_AXI pass=%0d bypass=%0d windows=%0d gate_on=%0d errors=%0d res_count=%0d", pass,
                     pass == 0, nwin, n_on, errs, v);
        end
        $finish;
    end
endmodule
