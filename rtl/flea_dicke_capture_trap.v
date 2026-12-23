// =============================================================================
// flea_dicke_capture_trap.v — Zero-Multiplier Leaky-RC Dicke-Switched [8,7,6,5]
// Differential Capture Trap & Inverted Triangular Funnel Controller (Verilog-2001)
//
// Implements R. H. Dicke (1946) synchronous chopping + zero-multiplier RC leak
// (unsigned-magnitude >> 3 decay, preventing 1D random-walk drift!) over inner
// opposite-polarity pair (slot7, slot6) bracketed by outer rails (chute_8_ok, chute_5_ok):
//   - Common-mode & DC/1/f offset drift cancels identically across chop phases
//     (+b on chop=0, -b on chop=1 -> net 0).
//   - Zero-multiplier RC leak clamps uncorrelated noise / spread-spectrum jammer
//     variance instead of allowing an undamped random walk to hit h_lock.
//   - Natural Schmitt (1938) hysteresis on dicke_acc:
//       * Crosses >= +h_lock while outer (8,5) intact -> SUCK CAPTURE (lock=1)
//         and invert 8->5->3->1 shutters into a convergent capture triangle.
//       * Transient glitches on (8,5) are absorbed inside the deadband (0 thrash).
//       * Sustained (8,5) break walks acc <= -h_break -> NATURAL DROP/EVICT
//         (lock=0), arming the empty vacuum gate for the next valid (7',6').
//
// State: 8 flip-flops (7-bit signed dicke_acc + 1-bit gate_locked), 0 multipliers.
// License: Apache-2.0
// =============================================================================
`timescale 1ns/1ps

module flea_dicke_capture_trap (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       toggle_enable,       // 0 -> exact Toggle-OFF=0 bypass
    input  wire       chute_8_ok,          // outer rail 8 intact (0 = break)
    input  wire       chute_5_ok,          // outer rail 5 intact (0 = break)
    input  wire [3:0] slot7_val,           // inner dipole slot 7 [0..15]
    input  wire [3:0] slot6_val,           // inner dipole slot 6 [0..15]
    input  wire       chop_phase,          // Dicke switch phase (0: +, 1: -)
    input  wire [5:0] h_lock,              // positive lock threshold (e.g. 24)
    input  wire [5:0] h_break,             // magnitude of negative break threshold (e.g. 8 -> -8)
    input  wire [3:0] break_kick,          // downward bias when outer (8,5) breaks (e.g. 6)
    output reg  [6:0] dicke_acc,           // 7-bit two's complement signed [-64..+63]
    output reg        gate_locked,         // 1 = holding (7,6) & funnel inverted; 0 = armed vacuum
    output wire       suck_capture,        // combinational next-cycle 0->1 capture trigger
    output wire       drop_evict,          // combinational next-cycle 1->0 evict trigger
    output wire       triangle_funnel_en,  // 1 -> invert 8->5->3->1 into capture triangle
    output wire [1:0] trap_state           // 00:OFF, 01:ARMED_VACUUM, 10:LOCKED_FUNNEL, 11:EVICT_PULSE
);
    // Exact signed 5-bit difference d = slot7 - slot6 in [-15..+15]
    wire signed [4:0] s7 = {1'b0, slot7_val};
    wire signed [4:0] s6 = {1'b0, slot6_val};
    wire signed [5:0] raw_diff = s7 - s6;

    // Dicke synchronous demodulation (zero multipliers: pure sign flip)
    wire signed [5:0] demod = chop_phase ? (-raw_diff) : raw_diff;

    // Zero-multiplier symmetric RC leak (unsigned-magnitude >> 3, min 1 when nonzero)
    wire signed [6:0] acc_s = dicke_acc;
    wire              acc_neg = acc_s[6];
    wire       [6:0]  acc_abs = acc_neg ? (~acc_s + 7'd1) : acc_s;
    wire       [6:0]  leak_mag = (acc_abs == 7'd0) ? 7'd0 :
                                 (acc_abs >= 7'd8) ? {3'b000, acc_abs[6:3]} :
                                                     7'd1;
    wire signed [7:0] acc_leaked = acc_neg ?
                                   ({acc_s[6], acc_s} + {1'b0, leak_mag}) :
                                   ({acc_s[6], acc_s} - {1'b0, leak_mag});

    // Outer (8,5) break rail force: both intact -> demod; broken -> -break_kick
    wire outer_ok = chute_8_ok & chute_5_ok;
    wire signed [5:0] kick_s = {2'b00, break_kick};
    wire signed [7:0] acc_step = outer_ok ?
                                 (acc_leaked + {{2{demod[5]}}, demod}) :
                                 (acc_leaked - {{2{kick_s[5]}}, kick_s});

    // Saturate to 7-bit signed [-64 .. +63]
    wire signed [6:0] acc_next = (acc_step > 8'sd63)  ? 7'sd63  :
                                 (acc_step < -8'sd64) ? -7'sd64 :
                                                        acc_step[6:0];

    // Natural Schmitt hysteresis thresholds on leaky Dicke integrator
    wire signed [6:0] th_lock  = {1'b0, h_lock};
    wire signed [6:0] th_break = -$signed({1'b0, h_break});

    wire want_lock  = (!gate_locked) & outer_ok & (acc_next >= th_lock);
    wire want_evict = gate_locked & (acc_next <= th_break);
    wire next_lock  = gate_locked ? (!want_evict) : want_lock;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dicke_acc   <= 7'sd0;
            gate_locked <= 1'b0;
        end else if (!toggle_enable) begin
            dicke_acc   <= 7'sd0;
            gate_locked <= 1'b0;
        end else begin
            dicke_acc   <= want_evict ? 7'sd0 : acc_next;
            gate_locked <= next_lock;
        end
    end

    assign suck_capture       = toggle_enable ? want_lock  : 1'b0;
    assign drop_evict         = toggle_enable ? want_evict : 1'b0;
    assign triangle_funnel_en = toggle_enable ? gate_locked : 1'b0;
    assign trap_state         = (!toggle_enable) ? 2'b00 :
                                want_evict       ? 2'b11 :
                                gate_locked      ? 2'b10 :
                                                   2'b01;
endmodule
