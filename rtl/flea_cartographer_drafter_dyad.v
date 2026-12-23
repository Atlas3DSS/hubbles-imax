// =============================================================================
// flea_cartographer_drafter_dyad.v — Variant B: Asymmetric Coupled
// Cartographer <-> 1700s Monge Drafter Dyad with 1-Slot Local Monge Scratchpad
// + On-Chip 6-Bit Leaky-RC Dicke Differential Witness Integrator (0 Multipliers)
//
// Architectural delta vs Variant A (flea_pluto_charon_dyad.v):
//   - Variant A (Pluto-Charon): 8 FFs, stateless w.r.t. VL slots (all 4 slots
//     live externally in the SHA-256 VL barycenter); trusts external 1-bit
//     dicke_lock_ok wire; zero split-brain local cache risk, requires external
//     VL bus round-trip before a newly drafted rule becomes live.
//   - Variant B (Cartographer-Drafter): 32 FFs (8 control + 6 on-chip Leaky-RC
//     Dicke integrator + 18 local 1-slot Monge scratchpad: mask[7:0], val[7:0],
//     valid, sealed). Computes differential Dicke chopping on-chip (immune to
//     common-mode DC bias / stuck-high external lock wires) and hot-activates a
//     newly sealed local Monge rule in 1 cycle WITHOUT waiting for an external
//     VL bus round-trip — at the honest cost of 4x FFs, higher LUT/CMOS-2 area,
//     and explicit split-brain exposure whenever local_sealed=1 while external
//     VL has not acknowledged (split_brain_flag = local_sealed & ~ext_vl_ack).
//
// State: 32 flip-flops, 0 hardware multipliers, exact Toggle-OFF = 0 bypass.
// License: Apache-2.0
// =============================================================================
`timescale 1ns/1ps

module flea_cartographer_drafter_dyad (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       toggle_enable,     // 0 -> exact Toggle-OFF=0 bypass
    input  wire [7:0] ctx_sig,           // Cartographer 8-bit context signature
    input  wire [7:0] slot0_mask,
    input  wire [7:0] slot0_val,
    input  wire       slot0_conf,
    input  wire [7:0] slot1_mask,
    input  wire [7:0] slot1_val,
    input  wire       slot1_conf,
    input  wire [7:0] slot2_mask,
    input  wire [7:0] slot2_val,
    input  wire       slot2_conf,
    input  wire [7:0] slot3_ext_mask,    // Fallback external slot3 when local scratchpad invalid
    input  wire [7:0] slot3_ext_val,
    input  wire       slot3_ext_conf,
    input  wire       boundary_pause,    // OP_PAUSE_ASK natural safe-point
    input  wire       twin_a_bit,        // Raw Fleabitten MTD Twin-A 1-bit observation
    input  wire       twin_b_bit,        // Raw Fleabitten MTD Twin-B 1-bit mirror-null
    input  wire       chop_bit,          // LFSR spread-spectrum Dicke chop phase (0=-1, 1=+1)
    input  wire       shock_cusum,       // exp17 CUSUM regime shock alarm
    input  wire       draft_load_en,     // Drafter loads new local Monge candidate at pause
    input  wire [7:0] draft_in_mask,
    input  wire [7:0] draft_in_val,
    input  wire       draft_req_commit,  // Drafter requests hot-seal + VL mirror commit
    input  wire       ext_vl_ack,        // External VL barycenter acknowledge for local slot
    output wire [1:0] ctx_status,        // 00:NO_MATCH, 01:UNCONFIRMED, 10:VERIFIED_HIT, 11:AMBIGUOUS_TIE
    output wire [1:0] hit_slot,          // Winning slot [0..3] (slot 3 may be local hot-cache)
    output wire       drafter_wake,      // 1 -> wake Drafter strictly at natural pause
    output wire       dicke_lock_int,    // On-chip Leaky-RC Dicke lock (dicke_acc >= 20)
    output wire       vl_commit_pulse,   // 1 -> on-chip Dicke + pause commit pulse
    output wire       split_brain_flag,  // 1 -> local Monge slot hot-sealed without external VL ack
    output reg  [3:0] mastery_cnt,       // 4-bit mastery counter [0..15]
    output reg  [1:0] scaffold_lvl,      // 3:FULL_ICL -> 2:LIGHT -> 1:SHADOW -> 0:PEELED_LUT
    output reg  [1:0] vl_sealed_cnt,     // 2-bit saturating seal counter [0..3]
    output reg  [5:0] dicke_acc,         // 6-bit Leaky-RC Dicke accumulator [0..63]
    output reg  [7:0] local_mask,        // 8-bit local Monge scratchpad mask
    output reg  [7:0] local_val,         // 8-bit local Monge scratchpad value
    output reg        local_valid,       // 1 -> local Monge slot overrides external slot3
    output reg        local_sealed       // 1 -> hot-sealed locally in 1 cycle
);
    function [3:0] popcnt8;
        input [7:0] v;
        begin
            popcnt8 = {3'b0, v[0]} + {3'b0, v[1]} + {3'b0, v[2]} + {3'b0, v[3]}
                    + {3'b0, v[4]} + {3'b0, v[5]} + {3'b0, v[6]} + {3'b0, v[7]};
        end
    endfunction

    // Mux Slot 3 between Drafter's local hot scratchpad and external VL slot 3
    wire [7:0] s3_mask = local_valid ? local_mask   : slot3_ext_mask;
    wire [7:0] s3_val  = local_valid ? local_val    : slot3_ext_val;
    wire       s3_conf = local_valid ? local_sealed : slot3_ext_conf;

    // 1. OP_CTX_BIND: 4-slot TCAM unique-max specificity matcher (same safety core as Variant A)
    wire m0 = (slot0_mask != 8'd0) && ((ctx_sig & slot0_mask) == (slot0_val & slot0_mask));
    wire m1 = (slot1_mask != 8'd0) && ((ctx_sig & slot1_mask) == (slot1_val & slot1_mask));
    wire m2 = (slot2_mask != 8'd0) && ((ctx_sig & slot2_mask) == (slot2_val & slot2_mask));
    wire m3 = (s3_mask    != 8'd0) && ((ctx_sig & s3_mask)    == (s3_val    & s3_mask));

    wire [3:0] sp0 = m0 ? popcnt8(slot0_mask) : 4'd0;
    wire [3:0] sp1 = m1 ? popcnt8(slot1_mask) : 4'd0;
    wire [3:0] sp2 = m2 ? popcnt8(slot2_mask) : 4'd0;
    wire [3:0] sp3 = m3 ? popcnt8(s3_mask)    : 4'd0;

    wire [3:0] max01  = (sp0 >= sp1) ? sp0 : sp1;
    wire [3:0] max23  = (sp2 >= sp3) ? sp2 : sp3;
    wire [3:0] max_sp = (max01 >= max23) ? max01 : max23;

    wire eq0 = (max_sp != 4'd0) && (sp0 == max_sp);
    wire eq1 = (max_sp != 4'd0) && (sp1 == max_sp);
    wire eq2 = (max_sp != 4'd0) && (sp2 == max_sp);
    wire eq3 = (max_sp != 4'd0) && (sp3 == max_sp);

    wire [2:0] tie_cnt = {2'b0, eq0} + {2'b0, eq1} + {2'b0, eq2} + {2'b0, eq3};
    wire is_tie = (tie_cnt >= 3'd2);

    wire [1:0] win_idx  = eq0 ? 2'd0 : (eq1 ? 2'd1 : (eq2 ? 2'd2 : 2'd3));
    wire       win_conf = eq0 ? slot0_conf : (eq1 ? slot1_conf : (eq2 ? slot2_conf : s3_conf));

    reg [1:0] status_r;
    always @(*) begin
        if (!toggle_enable) begin
            status_r = 2'b00;
        end else if (max_sp == 4'd0) begin
            status_r = 2'b00;
        end else if (is_tie) begin
            status_r = 2'b11;
        end else if (!win_conf) begin
            status_r = 2'b01;
        end else begin
            status_r = 2'b10;
        end
    end

    assign ctx_status = status_r;
    assign hit_slot   = (status_r == 2'b10) ? win_idx : 2'd0;

    // 2. On-Chip Zero-Multiplier 6-Bit Leaky-RC Dicke Differential Witness (exp18)
    // diff_valid: Twin A != Twin B (strictly rejects common-mode DC bias 00 or 11!)
    // diff_aligned: (twin_a == chop_bit) && (twin_b != chop_bit) -> +4 step;
    //               opposite phase -> -4 step; common-mode (twin_a == twin_b) -> 0 step!
    wire diff_pos = (twin_a_bit ^ twin_b_bit) && (twin_a_bit == chop_bit);
    wire diff_neg = (twin_a_bit ^ twin_b_bit) && (twin_a_bit != chop_bit);
    wire [5:0] leak = {3'b000, dicke_acc[5:3]}; // exact >>3 RC leak (0 multipliers)
    wire [5:0] acc_leaked = dicke_acc - leak;
    wire [6:0] acc_plus   = {1'b0, acc_leaked} + 7'd4;
    wire [5:0] acc_step_p = (acc_plus > 7'd63) ? 6'd63 : acc_plus[5:0];
    wire [5:0] acc_step_n = (acc_leaked >= 6'd4) ? (acc_leaked - 6'd4) : 6'd0;
    wire [5:0] dicke_next = shock_cusum ? 6'd0 :
                            diff_pos    ? acc_step_p :
                            diff_neg    ? acc_step_n :
                                          acc_leaked;

    assign dicke_lock_int = toggle_enable & (dicke_acc >= 6'd20);

    // 3. OP_PAUSE_ASK + OP_REVIEW_SEAL (driven by ON-CHIP Dicke lock!)
    assign drafter_wake     = toggle_enable & boundary_pause & (status_r != 2'b10);
    assign vl_commit_pulse  = toggle_enable & draft_req_commit & dicke_lock_int & boundary_pause;
    assign split_brain_flag = toggle_enable & local_valid & local_sealed & (~ext_vl_ack);

    // 4. OP_FADE_SCAFFOLD mastery ratchet
    wire [3:0] mastery_inc = (mastery_cnt == 4'd15) ? 4'd15 : (mastery_cnt + 4'd1);
    wire [3:0] mastery_dec = (mastery_cnt == 4'd0)  ? 4'd0  : (mastery_cnt - 4'd1);
    wire [3:0] mastery_next = (shock_cusum || (status_r == 2'b11)) ? 4'd0 :
                              (status_r == 2'b10)                  ? mastery_inc :
                                                                     mastery_dec;
    wire [1:0] scaffold_next = (mastery_next >= 4'd12) ? 2'd0 :
                               (mastery_next >= 4'd8)  ? 2'd1 :
                               (mastery_next >= 4'd4)  ? 2'd2 :
                                                         2'd3;
    wire [1:0] sealed_next = (vl_commit_pulse && (vl_sealed_cnt != 2'd3)) ? (vl_sealed_cnt + 2'd1) : vl_sealed_cnt;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mastery_cnt   <= 4'd0;
            scaffold_lvl  <= 2'd3;
            vl_sealed_cnt <= 2'd0;
            dicke_acc     <= 6'd0;
            local_mask    <= 8'd0;
            local_val     <= 8'd0;
            local_valid   <= 1'b0;
            local_sealed  <= 1'b0;
        end else if (!toggle_enable) begin
            mastery_cnt   <= 4'd0;
            scaffold_lvl  <= 2'd3;
            vl_sealed_cnt <= 2'd0;
            dicke_acc     <= 6'd0;
            local_mask    <= 8'd0;
            local_val     <= 8'd0;
            local_valid   <= 1'b0;
            local_sealed  <= 1'b0;
        end else begin
            mastery_cnt   <= mastery_next;
            scaffold_lvl  <= scaffold_next;
            vl_sealed_cnt <= sealed_next;
            dicke_acc     <= dicke_next;

            if (shock_cusum) begin
                // On regime shock, unseal local scratchpad so Drafter must re-verify
                local_sealed <= 1'b0;
            end else if (draft_load_en && boundary_pause) begin
                local_mask   <= draft_in_mask;
                local_val    <= draft_in_val;
                local_valid  <= 1'b1;
                local_sealed <= 1'b0;
            end else if (vl_commit_pulse && local_valid) begin
                // 1-cycle local hot-seal without waiting for external VL round-trip
                local_sealed <= 1'b1;
            end
        end
    end
endmodule
