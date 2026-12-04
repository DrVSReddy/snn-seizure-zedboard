// Activity-gated SNN core for one 4-s window (T = 128 steps of 36 spike counts).
//
//   1. LOAD  accept T steps (valid/ready), store them, and accumulate the 18 gate features
//            f_c = sum_t (UP_c + DOWN_c);
//   2. GATE  g = sum_c f_c * gw_c (8-bit weights); the SNN runs only if g >= gate_thr
//            (or gate_bypass = 1, used to test the SNN on every window);
//   3. RUN   for t = 0..T-1: layer 1 step, layer 2 step on the layer-1 spikes, readout
//            d += wd_i for every layer-2 spike i (wd = Wo[1] - Wo[0]);
//   4. DONE  one result pulse: gate score, gate decision, d, spike statistics, cycle count.
// A window with the gate off returns d = 0 (the classifier output is set to 0, as in the paper).
// Bit-exact with train_snn_qat.int_forward and the gate of train_snn_qat.py.
//
// Low-power idle (CLOCK_GATING = 1): the core's clock runs only while there is work - a step being
// accepted, a weight write, reset, processing (st != C_LOAD) or the cycle after the result pulse. Between
// steps the clock tree and all registers and BRAMs are stopped (BUFGCE, clk_gate.v). Every skipped edge
// is one on which no register would change, so results and cycle counts are identical to CLOCK_GATING = 0.
// The step-buffer and weight BRAMs are read-enabled only on the cycles that use the data.
//
// Weight loading: INIT files for simulation, or the write port (w_sel: 0 = layer 1, 1 = layer 2,
// 2 = readout wd, 3 = gate weights).
`timescale 1ns / 1ps
module snn_core #(
    parameter N_CH    = 18,
    parameter N_IN    = 36,
    parameter H1      = 128,
    parameter H2      = 64,
    parameter T       = 128,
    parameter CW      = 4,
    parameter LANES   = 16,
    parameter WBITS   = 6,
    parameter UBITS   = 16,
    parameter K       = 3,
    parameter W1_FILE = "",
    parameter W2_FILE = "",
    parameter WD_FILE = "",
    parameter GW_FILE = "",
    parameter CLOCK_GATING = 1
) (
    input  wire                    clk,
    input  wire                    rst,
    // window input: T steps
    input  wire                    step_valid,
    output wire                    step_ready,
    input  wire [N_IN*CW-1:0]      step_counts,
    // configuration
    input  wire                    gate_bypass,
    input  wire [UBITS-1:0]        theta1,
    input  wire [UBITS-1:0]        theta2,
    input  wire signed [31:0]      gate_thr,
    // result
    output reg                     res_valid,
    output reg                     res_gate_on,
    output reg  signed [31:0]      res_g,
    output reg  signed [31:0]      res_d,
    output reg  [31:0]             res_l1_spikes,
    output reg  [31:0]             res_l2_spikes,
    output reg  [31:0]             res_in_events,
    output reg  [31:0]             res_cycles,
    output wire                    overflow,
    // weight write port
    input  wire                    w_we,
    input  wire [1:0]              w_sel,
    input  wire [9:0]              w_addr,
    input  wire [LANES*WBITS-1:0]  w_data
);
    localparam TW = $clog2(T);
    localparam FW = 11;           // gate feature: at most 1023 spikes per channel per window

    // ---------------------------------------------------------------- clock gate
    // ce uses inputs from the free-running domain (rst, step_valid, w_we) and registers of the gated
    // domain (st, res_valid); res_valid keeps the clock for one more edge so that the pulse returns to 0.
    wire gclk;
    reg  [2:0] st;
    wire ce = rst | step_valid | w_we | (st != 3'd0) | res_valid;
    generate
        if (CLOCK_GATING) begin : g_cg
            clk_gate u_cg (.clk(clk), .ce(ce), .gclk(gclk));
        end else begin : g_nocg
            assign gclk = clk;
        end
    endgenerate

    // ---------------------------------------------------------------- small weight tables
    reg signed [7:0] wd [0:H2-1];
    reg signed [7:0] gw [0:N_CH-1];
    initial begin
        if (WD_FILE != "") $readmemh(WD_FILE, wd);
        if (GW_FILE != "") $readmemh(GW_FILE, gw);
    end
    always @(posedge gclk) if (w_we) begin
        if (w_sel == 2'd2) wd[w_addr[5:0]] <= w_data[7:0];
        if (w_sel == 2'd3) gw[w_addr[4:0]] <= w_data[7:0];
    end

    // ---------------------------------------------------------------- step buffer
    (* ram_style = "block" *) reg [N_IN*CW-1:0] sbuf [0:T-1];
    reg [TW-1:0]      t_wr, t_rd;
    reg [N_IN*CW-1:0] sbuf_q;
    always @(posedge gclk) begin
        if (step_valid && step_ready) sbuf[t_wr] <= step_counts;
        if (st == 3'd2) sbuf_q <= sbuf[t_rd];     // read enable: only in C_ADDR, where sbuf_q is loaded
    end

    // ---------------------------------------------------------------- layers
    reg  l_clear, l1_start, l2_start;
    wire l1_done, l2_done, ovf1, ovf2;
    wire [H1-1:0] s1;
    wire [H2-1:0] s2;
    wire [31:0]   ev1, ev2;

    lif_layer #(.N_IN(N_IN), .N_OUT(H1), .CW(CW), .LANES(LANES), .WBITS(WBITS), .UBITS(UBITS),
                .K(K), .INIT_FILE(W1_FILE)) u_l1 (
        .clk(gclk), .rst(rst), .clear(l_clear), .start(l1_start), .in_counts(sbuf_q), .theta(theta1),
        .done(l1_done), .out_spikes(s1), .overflow(ovf1), .events(ev1),
        .w_we(w_we && w_sel == 2'd0), .w_addr(w_addr[8:0]), .w_data(w_data));

    lif_layer #(.N_IN(H1), .N_OUT(H2), .CW(1), .LANES(LANES), .WBITS(WBITS), .UBITS(UBITS),
                .K(K), .INIT_FILE(W2_FILE)) u_l2 (
        .clk(gclk), .rst(rst), .clear(l_clear), .start(l2_start), .in_counts(s1), .theta(theta2),
        .done(l2_done), .out_spikes(s2), .overflow(ovf2), .events(ev2),
        .w_we(w_we && w_sel == 2'd1), .w_addr(w_addr[8:0]), .w_data(w_data));

    assign overflow = ovf1 | ovf2;

    // ---------------------------------------------------------------- readout find-first-set
    reg [H2-1:0] ro_work;
    reg [5:0]    ro_ffs;
    integer f;
    always @* begin
        ro_ffs = 0;
        for (f = H2 - 1; f >= 0; f = f - 1) if (ro_work[f]) ro_ffs = f;
    end

    // ---------------------------------------------------------------- control
    localparam C_LOAD = 3'd0, C_GATE = 3'd1, C_ADDR = 3'd2, C_L1 = 3'd3, C_L2 = 3'd4, C_RO = 3'd5,
               C_DONE = 3'd6;
    reg [FW-1:0] feat [0:N_CH-1];
    reg [4:0]    gc;
    reg signed [31:0] gacc, dacc;
    reg [31:0] cyc, l2cnt;
    reg        l1_wait, l2_wait;
    integer c;

    assign step_ready = (st == C_LOAD);

    always @(posedge gclk) begin
        res_valid <= 1'b0; l_clear <= 1'b0; l1_start <= 1'b0; l2_start <= 1'b0;
        if (rst) begin
            st <= C_LOAD; t_wr <= 0; t_rd <= 0;
            for (c = 0; c < N_CH; c = c + 1) feat[c] <= 0;
        end else begin
            if (st != C_LOAD) cyc <= cyc + 1;
            case (st)
            C_LOAD: if (step_valid) begin
                for (c = 0; c < N_CH; c = c + 1)
                    feat[c] <= feat[c] + step_counts[c*CW +: CW] + step_counts[(c+N_CH)*CW +: CW];
                t_wr <= t_wr + 1;
                if (t_wr == T - 1) begin
                    st <= C_GATE; gc <= 0; gacc <= 0; cyc <= 0;
                end
            end
            // one gate multiply-add per cycle
            C_GATE: begin
                if (gc < N_CH) begin
                    gacc <= gacc + $signed({1'b0, feat[gc]}) * gw[gc];
                    gc <= gc + 1;
                end else begin
                    res_g <= gacc;
                    res_gate_on <= gate_bypass || (gacc >= gate_thr);
                    dacc <= 0; l2cnt <= 0; t_rd <= 0;
                    if (gate_bypass || (gacc >= gate_thr)) begin
                        l_clear <= 1'b1; st <= C_ADDR;
                    end else
                        st <= C_DONE;
                end
            end
            C_ADDR: begin                     // sbuf_q <= sbuf[t_rd] on this edge
                st <= C_L1; l1_wait <= 1'b0;
            end
            C_L1: begin
                if (!l1_wait) begin l1_start <= 1'b1; l1_wait <= 1'b1; end
                else if (l1_done) begin st <= C_L2; l2_wait <= 1'b0; end
            end
            C_L2: begin
                if (!l2_wait) begin l2_start <= 1'b1; l2_wait <= 1'b1; end
                else if (l2_done) begin st <= C_RO; ro_work <= s2; end
            end
            // event-driven readout: one layer-2 spike per cycle
            C_RO: begin
                if (|ro_work) begin
                    dacc <= dacc + wd[ro_ffs];
                    l2cnt <= l2cnt + 1;
                    ro_work[ro_ffs] <= 1'b0;
                end else if (t_rd == T - 1) begin
                    st <= C_DONE;
                end else begin
                    t_rd <= t_rd + 1; st <= C_ADDR;
                end
            end
            C_DONE: begin
                res_valid <= 1'b1;
                res_d <= res_gate_on ? dacc : 0;
                res_l1_spikes <= res_gate_on ? ev2 : 0;
                res_l2_spikes <= res_gate_on ? l2cnt : 0;
                res_in_events <= res_gate_on ? ev1 : 0;
                res_cycles <= cyc;
                for (c = 0; c < N_CH; c = c + 1) feat[c] <= 0;
                t_wr <= 0;
                st <= C_LOAD;
            end
            endcase
        end
    end
endmodule
