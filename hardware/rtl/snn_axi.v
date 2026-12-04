// AXI4-Lite slave around snn_core, for the Zynq PS (M_AXI_GP0).
//
// Register map (byte offsets, 32-bit registers):
//   0x00 CTRL      RW  [0] soft reset of the core (1 = held in reset), [1] gate bypass
//   0x04 STATUS    RO  [0] step_ready, [1] result pending, [2] membrane overflow (sticky)
//   0x08 THETA1    RW  [15:0] layer-1 threshold 2^m1
//   0x0C THETA2    RW  [15:0] layer-2 threshold 2^m2
//   0x10 GATE_THR  RW  signed gate threshold (integer, g >= GATE_THR turns the SNN on)
//   0x14 WADDR     RW  [9:0] weight address, [17:16] table (0 W1, 1 W2, 2 wd, 3 gate)
//   0x18 WDATA0    RW  weight word bits 31:0
//   0x1C WDATA1    RW  bits 63:32
//   0x20 WDATA2    RW  bits 95:64
//   0x24 WCOMMIT   WO  any write: store WDATA at WADDR
//   0x28..0x38 STEP0..STEP4  RW  one time step, 36 x 4-bit counts (STEP4 holds bits 143:128)
//   0x3C STEP_PUSH WO  any write: pass the step to the core (ignored unless step_ready)
//   0x40 RES_G     RO  gate score          0x44 RES_D   RO  readout d (0 if gate off)
//   0x48 RES_ON    RO  gate decision       0x4C RES_L1  RO  layer-1 spikes in the window
//   0x50 RES_L2    RO  layer-2 spikes      0x54 RES_EV  RO  input events (layer 1)
//   0x58 RES_CYC   RO  core cycles from the last step to the result
//   0x5C RES_ACK   WO  any write: clear "result pending"
//   0x60 RES_COUNT RO  results produced since reset
//   0x64 ID        RO  0x534E4E01
`timescale 1ns / 1ps
module snn_axi #(
    parameter C_S_AXI_ADDR_WIDTH = 8
) (
    input  wire        s_axi_aclk,
    input  wire        s_axi_aresetn,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] s_axi_awaddr,
    input  wire [2:0]  s_axi_awprot,
    input  wire        s_axi_awvalid,
    output reg         s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output reg         s_axi_wready,
    output reg  [1:0]  s_axi_bresp,
    output reg         s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] s_axi_araddr,
    input  wire [2:0]  s_axi_arprot,
    input  wire        s_axi_arvalid,
    output reg         s_axi_arready,
    output reg  [31:0] s_axi_rdata,
    output reg  [1:0]  s_axi_rresp,
    output reg         s_axi_rvalid,
    input  wire        s_axi_rready
);
    wire clk = s_axi_aclk;

    // ---------------------------------------------------------------- registers
    reg  [1:0]   ctrl;
    reg  [15:0]  theta1, theta2;
    reg  [31:0]  gate_thr;
    reg  [17:0]  waddr;
    reg  [95:0]  wdata;
    reg  [143:0] step;
    reg          w_we, step_valid;
    reg          res_pending;
    reg  [31:0]  res_count;
    reg  [31:0]  r_g, r_d, r_l1, r_l2, r_ev, r_cyc;
    reg          r_on;

    wire core_rst = ~s_axi_aresetn | ctrl[0];
    wire step_ready, res_valid, res_gate_on, overflow;
    wire signed [31:0] res_g, res_d;
    wire [31:0] res_l1, res_l2, res_ev, res_cyc;

    snn_core u_core (
        .clk(clk), .rst(core_rst),
        .step_valid(step_valid), .step_ready(step_ready), .step_counts(step),
        .gate_bypass(ctrl[1]), .theta1(theta1), .theta2(theta2), .gate_thr(gate_thr),
        .res_valid(res_valid), .res_gate_on(res_gate_on), .res_g(res_g), .res_d(res_d),
        .res_l1_spikes(res_l1), .res_l2_spikes(res_l2), .res_in_events(res_ev), .res_cycles(res_cyc),
        .overflow(overflow),
        .w_we(w_we), .w_sel(waddr[17:16]), .w_addr(waddr[9:0]), .w_data(wdata));

    // ---------------------------------------------------------------- write channel
    // Address and data are accepted together; one write per transaction.
    wire [5:0] wa = s_axi_awaddr[7:2];
    always @(posedge clk) begin
        w_we <= 1'b0;
        step_valid <= 1'b0;
        if (!s_axi_aresetn) begin
            s_axi_awready <= 1'b0; s_axi_wready <= 1'b0; s_axi_bvalid <= 1'b0; s_axi_bresp <= 2'b00;
            ctrl <= 2'b01; theta1 <= 0; theta2 <= 0; gate_thr <= 0; waddr <= 0; wdata <= 0; step <= 0;
            res_pending <= 1'b0; res_count <= 0;
        end else begin
            if (res_valid) begin
                res_pending <= 1'b1; res_count <= res_count + 1;
                r_g <= res_g; r_d <= res_d; r_on <= res_gate_on; r_l1 <= res_l1; r_l2 <= res_l2;
                r_ev <= res_ev; r_cyc <= res_cyc;
            end
            if (ctrl[0]) begin res_pending <= 1'b0; res_count <= 0; end

            if (s_axi_awvalid && s_axi_wvalid && !s_axi_awready && !s_axi_bvalid) begin
                s_axi_awready <= 1'b1; s_axi_wready <= 1'b1;
                case (wa)
                6'h00: ctrl <= s_axi_wdata[1:0];
                6'h02: theta1 <= s_axi_wdata[15:0];
                6'h03: theta2 <= s_axi_wdata[15:0];
                6'h04: gate_thr <= s_axi_wdata;
                6'h05: waddr <= s_axi_wdata[17:0];
                6'h06: wdata[31:0] <= s_axi_wdata;
                6'h07: wdata[63:32] <= s_axi_wdata;
                6'h08: wdata[95:64] <= s_axi_wdata;
                6'h09: w_we <= 1'b1;
                6'h0A: step[31:0] <= s_axi_wdata;
                6'h0B: step[63:32] <= s_axi_wdata;
                6'h0C: step[95:64] <= s_axi_wdata;
                6'h0D: step[127:96] <= s_axi_wdata;
                6'h0E: step[143:128] <= s_axi_wdata[15:0];
                6'h0F: step_valid <= step_ready;
                6'h17: if (!res_valid) res_pending <= 1'b0;
                default: ;
                endcase
            end else begin
                s_axi_awready <= 1'b0; s_axi_wready <= 1'b0;
            end
            if (s_axi_awready) begin s_axi_bvalid <= 1'b1; s_axi_bresp <= 2'b00; end
            else if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 1'b0;
        end
    end

    // ---------------------------------------------------------------- read channel
    wire [5:0] ra = s_axi_araddr[7:2];
    always @(posedge clk) begin
        if (!s_axi_aresetn) begin
            s_axi_arready <= 1'b0; s_axi_rvalid <= 1'b0; s_axi_rresp <= 2'b00; s_axi_rdata <= 0;
        end else begin
            if (s_axi_arvalid && !s_axi_arready && !s_axi_rvalid) begin
                s_axi_arready <= 1'b1;
                s_axi_rvalid <= 1'b1;
                case (ra)
                6'h00: s_axi_rdata <= {30'd0, ctrl};
                6'h01: s_axi_rdata <= {29'd0, overflow, res_pending, step_ready};
                6'h02: s_axi_rdata <= {16'd0, theta1};
                6'h03: s_axi_rdata <= {16'd0, theta2};
                6'h04: s_axi_rdata <= gate_thr;
                6'h05: s_axi_rdata <= {14'd0, waddr};
                6'h06: s_axi_rdata <= wdata[31:0];
                6'h07: s_axi_rdata <= wdata[63:32];
                6'h08: s_axi_rdata <= wdata[95:64];
                6'h0A: s_axi_rdata <= step[31:0];
                6'h0B: s_axi_rdata <= step[63:32];
                6'h0C: s_axi_rdata <= step[95:64];
                6'h0D: s_axi_rdata <= step[127:96];
                6'h0E: s_axi_rdata <= {16'd0, step[143:128]};
                6'h10: s_axi_rdata <= r_g;
                6'h11: s_axi_rdata <= r_d;
                6'h12: s_axi_rdata <= {31'd0, r_on};
                6'h13: s_axi_rdata <= r_l1;
                6'h14: s_axi_rdata <= r_l2;
                6'h15: s_axi_rdata <= r_ev;
                6'h16: s_axi_rdata <= r_cyc;
                6'h18: s_axi_rdata <= res_count;
                6'h19: s_axi_rdata <= 32'h534E4E01;
                default: s_axi_rdata <= 32'hDEADBEEF;
                endcase
            end else begin
                s_axi_arready <= 1'b0;
                if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
            end
        end
    end
endmodule
