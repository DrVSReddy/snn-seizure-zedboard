// Event-driven LIF layer, bit-exact with train_snn_qat.int_forward (one time step per call).
//
//   u[t] = u[t-1] - (u[t-1] >>> K) + sum_j c_j[t] * W[:, j] - theta * s[t-1]
//   s[t] = (u[t] >= theta)
//
// Neurons are processed in GROUPS of LANES in parallel. For each group the layer visits only the
// inputs with a non-zero count (find-first-set on a mask): one weight-word read and LANES
// multiply-adds per input event and group (3-stage pipeline). Cycles per step = GROUPS * (events + 4) + 1.
//
// Weight memory: word address j*GROUPS + g holds neurons g*LANES .. g*LANES+LANES-1 of input j,
// lane i in bits [WBITS*i +: WBITS] (two's complement). Loaded from INIT_FILE ($readmemh) or
// through the write port (w_we, w_addr, w_data), e.g. from the ARM.
//
// Membranes are UBITS wide in storage. The accumulator is ABITS wide; if a final membrane does not
// fit in UBITS the sticky flag `overflow` is set (checked by the testbench).
`timescale 1ns / 1ps
module lif_layer #(
    parameter N_IN      = 36,
    parameter N_OUT     = 128,
    parameter CW        = 4,          // bits per input count (layer 1: 0..8, layer 2: 0..1)
    parameter LANES     = 16,
    parameter WBITS     = 6,
    parameter UBITS     = 16,
    parameter ABITS     = 20,
    parameter K         = 3,
    parameter INIT_FILE = "",
    parameter AW        = $clog2(N_IN * (N_OUT / LANES))
) (
    input  wire                       clk,
    input  wire                       rst,
    input  wire                       clear,      // zero membranes and spikes (window start, idle only)
    input  wire                       start,      // one pulse per time step, in_counts valid
    input  wire [N_IN*CW-1:0]         in_counts,
    input  wire [UBITS-1:0]           theta,      // 2^m
    output reg                        done,       // one pulse: out_spikes valid
    output wire [N_OUT-1:0]           out_spikes,
    output reg                        overflow,
    output reg  [31:0]                events,     // input events processed since clear (statistics)
    input  wire                       w_we,
    input  wire [AW-1:0]              w_addr,
    input  wire [LANES*WBITS-1:0]     w_data
);
    localparam GROUPS = N_OUT / LANES;
    localparam DEPTH  = N_IN * GROUPS;
    localparam JW     = (N_IN > 1) ? $clog2(N_IN) : 1;
    localparam GW     = (GROUPS > 1) ? $clog2(GROUPS) : 1;

    // ---------------------------------------------------------------- input mask and find-first-set
    reg  [N_IN*CW-1:0] cnt;
    reg  [N_IN-1:0]    mask, work;
    wire [N_IN-1:0]    nz;
    genvar gv;
    generate
        for (gv = 0; gv < N_IN; gv = gv + 1) begin : g_nz
            assign nz[gv] = |in_counts[gv*CW +: CW];
        end
    endgenerate

    reg [JW-1:0] ffs;
    integer f;
    always @* begin
        ffs = 0;
        for (f = N_IN - 1; f >= 0; f = f - 1) if (work[f]) ffs = f;
    end

    reg [GW-1:0] g;
    wire [AW-1:0] rd_addr = ffs * GROUPS + g;

    // ---------------------------------------------------------------- memories
    (* ram_style = "block" *) reg [LANES*WBITS-1:0] wmem [0:DEPTH-1];
    initial if (INIT_FILE != "") $readmemh(INIT_FILE, wmem);
    reg [LANES*WBITS-1:0] r_data;
    wire rd_en;                    // read enable: only when an input event is issued (S_ACC with work)
    always @(posedge clk) begin
        if (w_we) wmem[w_addr] <= w_data;
        if (rd_en) r_data <= wmem[rd_addr];
    end

    (* ram_style = "distributed" *) reg [LANES*UBITS-1:0] umem [0:GROUPS-1];
    reg [GROUPS-1:0] fresh;       // group not yet written since clear: its membranes read as 0
    reg [N_OUT-1:0]  spk;         // s[t-1] before a group is updated, s[t] after
    assign out_spikes = spk;

    // ---------------------------------------------------------------- datapath
    localparam S_IDLE = 2'd0, S_INIT = 2'd1, S_ACC = 2'd2, S_WB = 2'd3;
    reg [1:0]    state;
    assign rd_en = (state == S_ACC) && (|work);
    reg          pend;            // the weight word of the previous event is in r_data
    reg [CW-1:0] pend_c;
    reg signed [ABITS-1:0] acc [0:LANES-1];

    wire [LANES*UBITS-1:0] uword = fresh[g] ? {LANES*UBITS{1'b0}} : umem[g];
    reg  [LANES*UBITS-1:0] wbword;
    reg  [LANES-1:0]       wbspk;
    reg                    wbovf;
    localparam signed [ABITS-1:0] UMAX = (1 <<< (UBITS - 1)) - 1;
    localparam signed [ABITS-1:0] UMIN = -(1 <<< (UBITS - 1));
    wire signed [ABITS-1:0] th = $signed({{(ABITS-UBITS){1'b0}}, theta});
    integer b;
    always @* begin
        wbovf = 1'b0;
        for (b = 0; b < LANES; b = b + 1) begin
            wbword[b*UBITS +: UBITS] = acc[b][UBITS-1:0];
            wbspk[b] = (acc[b] >= th);
            if (acc[b] > UMAX || acc[b] < UMIN) wbovf = 1'b1;
        end
    end

    integer i;
    reg                    pend2;          // prod holds the product of the previous event
    reg signed [CW+WBITS:0] prod [0:LANES-1];
    reg signed [UBITS-1:0] ui;
    reg signed [WBITS-1:0] wi;

    always @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            state <= S_IDLE; pend <= 1'b0; pend2 <= 1'b0; overflow <= 1'b0; spk <= 0; events <= 0; g <= 0;
            fresh <= {GROUPS{1'b1}};
        end else begin
            case (state)
            S_IDLE: begin
                if (clear) begin
                    fresh <= {GROUPS{1'b1}}; spk <= 0; overflow <= 1'b0; events <= 0;
                end else if (start) begin
                    cnt <= in_counts; mask <= nz; g <= 0; state <= S_INIT;
                end
            end
            // leak and reset by subtraction: acc = u - (u >>> K) - theta * s[t-1]
            S_INIT: begin
                for (i = 0; i < LANES; i = i + 1) begin
                    ui = uword[i*UBITS +: UBITS];
                    acc[i] <= ui - (ui >>> K) - (spk[g*LANES + i] ? th : 0);
                end
                work <= mask; pend <= 1'b0; pend2 <= 1'b0; state <= S_ACC;
            end
            // one input event per cycle, three-stage pipeline:
            //   issue  (address and count with the event)
            //   mult   (word in r_data: prod = count * weight)
            //   add    (acc += prod)
            S_ACC: begin
                if (pend2)
                    for (i = 0; i < LANES; i = i + 1) acc[i] <= acc[i] + prod[i];
                if (pend)
                    for (i = 0; i < LANES; i = i + 1) begin
                        wi = r_data[i*WBITS +: WBITS];
                        prod[i] <= $signed({1'b0, pend_c}) * wi;
                    end
                pend2 <= pend;
                if (|work) begin
                    pend_c <= cnt[ffs*CW +: CW];
                    work[ffs] <= 1'b0;
                    pend <= 1'b1;
                    if (g == 0) events <= events + 1;   // count each input event once, not per group
                end else begin
                    pend <= 1'b0;
                    if (!pend && !pend2) state <= S_WB;   // last product was added on the previous edge
                end
            end
            S_WB: begin
                umem[g] <= wbword;
                fresh[g] <= 1'b0;
                spk[g*LANES +: LANES] <= wbspk;
                if (wbovf) overflow <= 1'b1;
                if (g == GROUPS - 1) begin
                    state <= S_IDLE; done <= 1'b1;
                end else begin
                    g <= g + 1; state <= S_INIT;
                end
            end
            endcase
        end
    end
endmodule
