// =============================================================================
// flea_tlpq_belnap_unfolder.v — Zero-Multiplier Belnap (1977) Partial-Compound
// Truth Evaluator + Hysteresis-Damped TLPQ Visor Unfold Controller (Verilog-2001)
//
// Controls on-demand unfolding of a Molted-and-Bolted Collapsible Dense Cube
// into the active tangent flat map using the exact same orthogonal visor
// (visor_resid = ||P_perp x||) steered live by system TLPQ pressure:
//   - Belnap 2-bit encoding: 00=Neither(probe), 10=True(roll), 01=False(nogood),
//     11=Both(contradiction seam).
//   - HARD SAFETY INVARIANT: TLPQ stress NEVER relaxes (01) hard nogoods or
//     (11) contradiction seams; it ONLY dials unfolding resolution between
//     FLAT_TANGENT_ROLL (01) and UNFOLD_TANGENT_LEAF (10).
//   - Schmitt-hysteresis 4-bit TLPQ filter prevents fold/unfold cache thrashing
//     under jittery system load.
//
// State: 6 flip-flops (4-bit tlpq_filt + 2-bit tlpq_tier), 0 hardware multipliers.
// License: Apache-2.0
// =============================================================================
`timescale 1ns/1ps

module flea_tlpq_belnap_unfolder (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       toggle_enable,   // 0 -> exact Toggle-OFF=0 bypass
    input  wire [1:0] truth_face,      // Belnap (t,f): local cube face truth
    input  wire [1:0] truth_seam,      // Belnap (t,f): graph edge/seam truth
    input  wire [1:0] truth_guard,     // Belnap (t,f): hard constraint guard
    input  wire [2:0] tlpq_stress,     // live system TLPQ pressure [0=slack .. 7=tight]
    input  wire [3:0] visor_resid,     // quantized ||P_perp x|| [0..15]
    output reg  [3:0] tlpq_filt,       // 4-bit Schmitt-hysteresis TLPQ filter [0..15]
    output reg  [1:0] tlpq_tier,       // 00:HIGH_Q_DEEP, 01:BALANCED_MDL, 10:TIGHT_COLLAPSED
    output wire [1:0] compound_truth,  // Belnap AND_t partial compound truth
    output wire [1:0] unfold_cmd,      // 00:HALT_BOUNCE, 01:FLAT_ROLL, 10:UNFOLD_LEAF, 11:TEAR_SEAM
    output wire [1:0] unfold_depth     // 0:none, 1:flat_tangent, 2:mdl_leaf, 3:deep_fiber
);
    // 1. Exact Belnap (1977) partial-compound AND_t across (face, seam, guard)
    //    t_out = t1 & t2 & t3; f_out = f1 | f2 | f3
    wire comp_t = truth_face[1] & truth_seam[1] & truth_guard[1];
    wire comp_f = truth_face[0] | truth_seam[0] | truth_guard[0];
    assign compound_truth = toggle_enable ? {comp_t, comp_f} : 2'b00;

    // Explicit fail-closed detectors (contradiction seams never masked by TLPQ)
    wire any_contradiction = (truth_face == 2'b11) | (truth_seam == 2'b11) | (truth_guard == 2'b11);
    wire hard_nogood       = (!any_contradiction) & (comp_t == 1'b0) & (comp_f == 1'b1);
    wire partial_unknown   = (!any_contradiction) & (comp_t == 1'b0) & (comp_f == 1'b0);

    // 2. Zero-multiplier Schmitt-hysteresis filter on live TLPQ stress [0..7] -> [0..15]
    //    Target = {tlpq_stress, 1'b0} (2x scale in 0..14); step +/-1 per tick toward target
    wire [3:0] stress_target = {tlpq_stress, 1'b0};
    wire [3:0] filt_next = (tlpq_filt < stress_target) ? (tlpq_filt + 4'd1) :
                           (tlpq_filt > stress_target) ? (tlpq_filt - 4'd1) :
                                                         tlpq_filt;

    // Asymmetric Schmitt transition bands between tiers (deadband width = 3):
    //   HIGH_Q (0) -> BALANCED (1) at filt >= 6;  BALANCED (1) -> HIGH_Q (0) at filt <= 3
    //   BALANCED (1) -> TIGHT (2)  at filt >= 11; TIGHT (2) -> BALANCED (1)  at filt <= 8
    reg [1:0] tier_next;
    always @(*) begin
        case (tlpq_tier)
            2'b00:   tier_next = (filt_next >= 4'd6)  ? 2'b01 : 2'b00;
            2'b01:   tier_next = (filt_next >= 4'd11) ? 2'b10 :
                                 (filt_next <= 4'd3)  ? 2'b00 : 2'b01;
            default: tier_next = (filt_next <= 4'd8)  ? 2'b01 : 2'b10;
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tlpq_filt <= 4'd7;  // start centered in BALANCED_MDL
            tlpq_tier <= 2'b01;
        end else if (!toggle_enable) begin
            tlpq_filt <= 4'd7;
            tlpq_tier <= 2'b01;
        end else begin
            tlpq_filt <= filt_next;
            tlpq_tier <= tier_next;
        end
    end

    // 3. TLPQ-tuned orthogonal visor threshold tau(tier):
    //    HIGH_Q_DEEP (0): tau=2; BALANCED_MDL (1): tau=6; TIGHT_COLLAPSED (2): tau=11
    wire [3:0] visor_tau = (tlpq_tier == 2'b00) ? 4'd2  :
                           (tlpq_tier == 2'b01) ? 4'd6  :
                                                  4'd11;
    wire need_unfold = partial_unknown | (visor_resid >= visor_tau);

    // 4. Final fail-closed unfold command & active unfolding depth
    reg [1:0] cmd_r;
    reg [1:0] depth_r;
    always @(*) begin
        if (!toggle_enable) begin
            cmd_r   = 2'b00;
            depth_r = 2'b00;
        end else if (any_contradiction) begin
            // (1,1) OP_POP_NUL -> mandatory Sheaf-Fission seam tear (never relaxed by TLPQ!)
            cmd_r   = 2'b11;
            depth_r = 2'b10;
        end else if (hard_nogood) begin
            // (0,1) OP_BOUNCE -> mandatory fail-closed nogood halt (never relaxed by TLPQ!)
            cmd_r   = 2'b00;
            depth_r = 2'b00;
        end else if (!need_unfold) begin
            // (1,0) OP_ROLL inside TLPQ visor tolerance -> stay collapsed on flat tangent
            cmd_r   = 2'b01;
            depth_r = 2'b01;
        end else begin
            // Unfold tangent leaf bounded by current TLPQ tier budget
            cmd_r   = 2'b10;
            depth_r = (tlpq_tier == 2'b00) ? 2'b11 :
                      (tlpq_tier == 2'b01) ? 2'b10 :
                                             2'b01;
        end
    end

    assign unfold_cmd   = cmd_r;
    assign unfold_depth = depth_r;
endmodule
