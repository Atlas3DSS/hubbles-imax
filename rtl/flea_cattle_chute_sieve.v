// flea_cattle_chute_sieve.v — 1-Cycle Zero-Multiplier Constant-Flow Cattle-Chute Prefill Sieve
//
// Hardware prefix-compaction valve (Blelloch 1990 / Gilbert 1968 constant-flow steering /
// Clos 1953 / Karol et al. 1987 HoL-blocking prevention):
//   - Accepts up to 8 incoming candidate lanes (e.g. 4 primary + 1..4 normally-closed standby lanes,
//     gated by `active_mouth_mask` to test S=0/1/2/4 standby configurations!).
//   - Applies 1-bit nogood shutters (`nogood_mask[i] == 1` => slam lane i SHUT before GPU prefill!).
//   - Compacts the FIRST 4 surviving open lanes (`out_sel0..3`, `out_valid[3:0]`) into a strictly
//     FIXED-WIDTH W=4 static CUDA-graph prefill tensor with ZERO multipliers and 1-cycle latency!
//   - Whenever a primary gate slams shut, a normally-closed standby gate swings open automatically,
//     maintaining exact constant flow (W=4) with zero GPU tensor-core bubble.
//   - Asserts `backpressure_alert = 1` strictly when surviving lanes < 4 (honest storm sensor;
//     never feeds a nogood lane to artificially keep W=4 full!).
//   - Exact Toggle-OFF = 0 bypass when enable == 0 (passes primary lanes 0..3 unchanged).
//
// Licensed under Apache-2.0. certifies_zero_unknowns = false.

`timescale 1ns/1ps

module flea_cattle_chute_sieve (
    input  wire       enable,
    input  wire [7:0] active_mouth_mask, // 1 = chute slot physically populated (e.g. 8'h1F for 5-slot)
    input  wire [7:0] nogood_mask,       // 1 = 1-bit nogood shutter SLAMMED SHUT (OP_BOUNCE)
    output reg  [3:0] out_valid,         // 1 = static GPU prefill lane 0..3 filled with legal work
    output reg  [2:0] out_sel0,          // source chute index (0..7) for GPU lane 0
    output reg  [2:0] out_sel1,          // source chute index (0..7) for GPU lane 1
    output reg  [2:0] out_sel2,          // source chute index (0..7) for GPU lane 2
    output reg  [2:0] out_sel3,          // source chute index (0..7) for GPU lane 3
    output wire       standby_engaged,   // 1 = at least one normally-closed standby gate (>3) opened
    output wire       backpressure_alert // 1 = < 4 surviving legal lanes (honest congestion signal)
);
    wire [7:0] open_mask = enable ? (active_mouth_mask & (~nogood_mask)) : 8'h0F;

    integer i;
    reg [2:0] cnt;

    always @(*) begin
        out_valid = 4'b0000;
        out_sel0  = 3'd0;
        out_sel1  = 3'd1;
        out_sel2  = 3'd2;
        out_sel3  = 3'd3;
        cnt       = 3'd0;
        for (i = 0; i < 8; i = i + 1) begin
            if (open_mask[i] && (cnt < 3'd4)) begin
                case (cnt)
                    3'd0: begin out_valid[0] = 1'b1; out_sel0 = i[2:0]; end
                    3'd1: begin out_valid[1] = 1'b1; out_sel1 = i[2:0]; end
                    3'd2: begin out_valid[2] = 1'b1; out_sel2 = i[2:0]; end
                    3'd3: begin out_valid[3] = 1'b1; out_sel3 = i[2:0]; end
                    default: ;
                endcase
                cnt = cnt + 3'd1;
            end
        end
    end

    assign standby_engaged = enable & (
        (out_valid[0] & out_sel0[2]) |
        (out_valid[1] & out_sel1[2]) |
        (out_valid[2] & out_sel2[2]) |
        (out_valid[3] & out_sel3[2])
    );
    assign backpressure_alert = enable & (~(&out_valid));
endmodule
