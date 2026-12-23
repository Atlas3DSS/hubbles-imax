// =============================================================================
// flea_traffic_shock_cusum.v — Zero-Multiplier Page (1954) CUSUM &
// Two-Way LWR Traffic Shockwave Triage Unit (Verilog-2001)
//
// Wires directly to flea_cattle_chute_sieve's 1-bit backpressure_alert and
// standby_engaged signals. Separates:
//   2'b00 CALM_ROLL          : free flow, zero shock
//   2'b01 RAMP_METER_ABSORB  : standby valve absorbed normal nogood, zero shock
//   2'b10 FWD_NEW_CATEGORY   : sustained shock + structured pile -> fire
//                              forward early-warning prep (s > 0) AND backward
//                              brake throttle (s < 0)
//   2'b11 BWD_JUNK_STORM_DROP: sustained shock + unstructured noise -> anti-dust
//                              refuse category mint (fwd=0), brake upstream
//
// Zero multipliers, zero dividers, exact Toggle-OFF=0 bypass.
// License: Apache-2.0
// =============================================================================
`timescale 1ns/1ps

module flea_traffic_shock_cusum (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       toggle_enable,       // 0 -> exact Toggle-OFF bypass (all outputs 0)
    input  wire       backpressure_alert,  // 1-bit from flea_cattle_chute_sieve
    input  wire       standby_engaged,     // 1-bit from flea_cattle_chute_sieve
    input  wire       pile_structured,     // 1-bit MDL/entropy structure flag (1=category, 0=noise)
    input  wire [3:0] cusum_k_up,          // increment on backpressure_alert=1 (e.g. 3)
    input  wire [3:0] cusum_k_dn,          // decay on backpressure_alert=0 (e.g. 1)
    input  wire [5:0] cusum_thresh,        // Page CUSUM alarm threshold (e.g. 12)
    input  wire [3:0] struct_thresh,       // min structured evidence to mint category (e.g. 6)
    output reg  [5:0] cusum_acc,           // 6-bit saturating CUSUM accumulator [0..63]
    output reg  [3:0] struct_score,        // 4-bit saturating structure score [0..15]
    output wire       shock_alarm,         // 1 when cusum_acc >= cusum_thresh
    output wire       fwd_prep_new_category, // forward early-warning wave (s > 0)
    output wire       bwd_brake_throttle,    // backward jam brake-light wave (s < 0)
    output wire [1:0] triage_state           // 2-bit Belnap shock triage opcode
);
    // Combinational next-state logic (zero multipliers, pure add/sub/clamp)
    wire [6:0] acc_inc = {1'b0, cusum_acc} + {3'b000, cusum_k_up};
    wire [5:0] acc_up_sat = acc_inc[6] ? 6'd63 : acc_inc[5:0];
    wire [5:0] acc_dn_sat = (cusum_acc > {2'b00, cusum_k_dn}) ? (cusum_acc - {2'b00, cusum_k_dn}) : 6'd0;
    wire [5:0] acc_next   = backpressure_alert ? acc_up_sat : acc_dn_sat;

    // Structure score accumulates ONLY during backpressure_alert ticks,
    // and resets cleanly to neutral (4) whenever the CUSUM returns to 0.
    wire [3:0] sc_up = (struct_score >= 4'd13) ? 4'd15 : (struct_score + 4'd2);
    wire [3:0] sc_dn = (struct_score <= 4'd2)  ? 4'd0  : (struct_score - 4'd2);
    reg  [3:0] sc_next;
    always @(*) begin
        if (acc_next == 6'd0) begin
            sc_next = 4'd4;
        end else if (backpressure_alert) begin
            sc_next = pile_structured ? sc_up : sc_dn;
        end else begin
            sc_next = struct_score;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cusum_acc    <= 6'd0;
            struct_score <= 4'd4;
        end else if (!toggle_enable) begin
            cusum_acc    <= 6'd0;
            struct_score <= 4'd4;
        end else begin
            cusum_acc    <= acc_next;
            struct_score <= sc_next;
        end
    end

    wire raw_alarm  = (cusum_acc >= cusum_thresh);
    wire raw_struct = (struct_score >= struct_thresh);

    assign shock_alarm           = toggle_enable ? raw_alarm : 1'b0;
    assign bwd_brake_throttle    = toggle_enable ? raw_alarm : 1'b0;
    assign fwd_prep_new_category = toggle_enable ? (raw_alarm & raw_struct) : 1'b0;

    assign triage_state = (!toggle_enable) ? 2'b00 :
                          raw_alarm        ? (raw_struct ? 2'b10 : 2'b11) :
                          standby_engaged  ? 2'b01 :
                                             2'b00;
endmodule
