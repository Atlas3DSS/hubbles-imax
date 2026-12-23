// =============================================================================
// flea_pluto_charon_dyad.v — Zero-Multiplier Pluto-Charon Dyad Controller
// (Cartographer <-> 1700s Monge Architectural Drafter Around External VL Barycenter)
//
// Implements four hardware control gates in 1 clock cycle with 0 multipliers:
//   1. OP_CTX_BIND    : 4-way TCAM unique-max-specificity context matcher over
//                       Verified Ledger (VL) primitive signatures; emits HIT only
//                       on unique strict max with confirmed=1; fails closed on
//                       NO_MATCH (00), UNCONFIRMED_HIT (01), or AMBIGUOUS_TIE (11).
//   2. OP_REVIEW_SEAL : Two-key external VL barycenter commit gate; latches commit
//                       ONLY when Charon requests commit AND Fleabitten MTD +
//                       Dicke differential lock holds AND boundary_pause=1.
//   3. OP_PAUSE_ASK   : Natural-pause safe-point wake gate; Charon never interrupts
//                       active non-pause bursts (boundary_pause=0 => wake=0).
//   4. OP_FADE_SCAFFOLD: Mastery ratchet (scaffold_lvl 3->2->1->0) compiling
//                       repeated verified hits into frozen LUTs and peeling ICL
//                       to 0 overhead; instant re-expansion on CUSUM shock or tie.
//
// State: 8 flip-flops (mastery_cnt[3:0] + scaffold_lvl[1:0] + vl_sealed_cnt[1:0]),
//        0 hardware multipliers, exact Toggle-OFF = 0 bypass.
// License: Apache-2.0
// =============================================================================
`timescale 1ns/1ps

module flea_pluto_charon_dyad (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       toggle_enable,     // 0 -> exact Toggle-OFF=0 bypass
    input  wire [7:0] ctx_sig,           // Pluto (Cartographer) 8-bit context mask
    input  wire [7:0] slot0_mask,
    input  wire [7:0] slot0_val,
    input  wire       slot0_conf,        // VL confirmed seal bit
    input  wire [7:0] slot1_mask,
    input  wire [7:0] slot1_val,
    input  wire       slot1_conf,
    input  wire [7:0] slot2_mask,
    input  wire [7:0] slot2_val,
    input  wire       slot2_conf,
    input  wire [7:0] slot3_mask,
    input  wire [7:0] slot3_val,
    input  wire       slot3_conf,
    input  wire       boundary_pause,    // OP_PAUSE_ASK natural safe-point
    input  wire       dicke_lock_ok,     // Fleabitten MTD + Dicke witness lock
    input  wire       shock_cusum,       // exp17 CUSUM regime shock alarm
    input  wire       draft_req_commit,  // Charon (Drafter) VL commit request
    output wire [1:0] ctx_status,        // 00:NO_MATCH, 01:UNCONFIRMED, 10:VERIFIED_HIT, 11:AMBIGUOUS_TIE
    output wire [1:0] hit_slot,          // Winning slot index [0..3] (0 when no verified hit)
    output wire       drafter_wake,      // 1 -> wake Charon strictly at natural pause
    output wire       vl_commit_pulse,   // 1 -> two-key witness seal to VL barycenter
    output reg  [3:0] mastery_cnt,       // 4-bit consecutive verified-hit counter [0..15]
    output reg  [1:0] scaffold_lvl,      // 3:FULL_ICL -> 2:LIGHT -> 1:SHADOW -> 0:PEELED_LUT
    output reg  [1:0] vl_sealed_cnt      // 2-bit saturating VL seal witness counter [0..3]
);
    // Zero-multiplier 8-bit popcount helper
    function [3:0] popcnt8;
        input [7:0] v;
        begin
            popcnt8 = {3'b0, v[0]} + {3'b0, v[1]} + {3'b0, v[2]} + {3'b0, v[3]}
                    + {3'b0, v[4]} + {3'b0, v[5]} + {3'b0, v[6]} + {3'b0, v[7]};
        end
    endfunction

    // 1. OP_CTX_BIND: Parallel 4-slot TCAM match + exact popcount specificity
    wire m0 = (slot0_mask != 8'd0) && ((ctx_sig & slot0_mask) == (slot0_val & slot0_mask));
    wire m1 = (slot1_mask != 8'd0) && ((ctx_sig & slot1_mask) == (slot1_val & slot1_mask));
    wire m2 = (slot2_mask != 8'd0) && ((ctx_sig & slot2_mask) == (slot2_val & slot2_mask));
    wire m3 = (slot3_mask != 8'd0) && ((ctx_sig & slot3_mask) == (slot3_val & slot3_mask));

    wire [3:0] sp0 = m0 ? popcnt8(slot0_mask) : 4'd0;
    wire [3:0] sp1 = m1 ? popcnt8(slot1_mask) : 4'd0;
    wire [3:0] sp2 = m2 ? popcnt8(slot2_mask) : 4'd0;
    wire [3:0] sp3 = m3 ? popcnt8(slot3_mask) : 4'd0;

    wire [3:0] max01 = (sp0 >= sp1) ? sp0 : sp1;
    wire [3:0] max23 = (sp2 >= sp3) ? sp2 : sp3;
    wire [3:0] max_sp = (max01 >= max23) ? max01 : max23;

    wire eq0 = (max_sp != 4'd0) && (sp0 == max_sp);
    wire eq1 = (max_sp != 4'd0) && (sp1 == max_sp);
    wire eq2 = (max_sp != 4'd0) && (sp2 == max_sp);
    wire eq3 = (max_sp != 4'd0) && (sp3 == max_sp);

    wire [2:0] tie_cnt = {2'b0, eq0} + {2'b0, eq1} + {2'b0, eq2} + {2'b0, eq3};
    wire is_tie    = (tie_cnt >= 3'd2);
    wire is_unique = (tie_cnt == 3'd1);

    wire [1:0] win_idx  = eq0 ? 2'd0 : (eq1 ? 2'd1 : (eq2 ? 2'd2 : 2'd3));
    wire       win_conf = eq0 ? slot0_conf : (eq1 ? slot1_conf : (eq2 ? slot2_conf : slot3_conf));

    reg [1:0] status_r;
    always @(*) begin
        if (!toggle_enable) begin
            status_r = 2'b00;
        end else if (max_sp == 4'd0) begin
            status_r = 2'b00; // NO_MATCH (blind probe)
        end else if (is_tie) begin
            status_r = 2'b11; // AMBIGUOUS_TIE (fail-closed Belnap contradiction!)
        end else if (!win_conf) begin
            status_r = 2'b01; // UNCONFIRMED_HIT (OP_REVIEW_SEAL hard interlock!)
        end else begin
            status_r = 2'b10; // VERIFIED_HIT (safe confirmed VL dispatch)
        end
    end

    assign ctx_status = status_r;
    assign hit_slot   = (status_r == 2'b10) ? win_idx : 2'd0;

    // 2. OP_PAUSE_ASK: Wake Charon ONLY at natural pause when Pluto cannot dispatch cleanly
    assign drafter_wake = toggle_enable & boundary_pause & (status_r != 2'b10);

    // 3. OP_REVIEW_SEAL: External VL barycenter two-key commit interlock
    assign vl_commit_pulse = toggle_enable & draft_req_commit & dicke_lock_ok & boundary_pause;

    // 4. OP_FADE_SCAFFOLD: Mastery ratchet (3 -> 2 -> 1 -> 0) + instant shock/tie re-expand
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
        end else if (!toggle_enable) begin
            mastery_cnt   <= 4'd0;
            scaffold_lvl  <= 2'd3;
            vl_sealed_cnt <= 2'd0;
        end else begin
            mastery_cnt   <= mastery_next;
            scaffold_lvl  <= scaffold_next;
            vl_sealed_cnt <= sealed_next;
        end
    end
endmodule
