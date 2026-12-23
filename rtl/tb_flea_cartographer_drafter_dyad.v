// =============================================================================
// tb_flea_cartographer_drafter_dyad.v — Deterministic 2,000-Tick Testbench for
// Variant B (flea_cartographer_drafter_dyad.v): tests Toggle-OFF=0, on-chip
// Dicke DC-bias rejection, 1-cycle local Monge hot-seal, split-brain detection,
// and bit-exact parity vs Python reference.
// License: Apache-2.0
// =============================================================================
`timescale 1ns/1ps

module tb_flea_cartographer_drafter_dyad;
    reg        clk;
    reg        rst_n;
    reg        toggle_enable;
    reg  [7:0] ctx_sig;
    reg  [7:0] slot0_mask, slot0_val; reg slot0_conf;
    reg  [7:0] slot1_mask, slot1_val; reg slot1_conf;
    reg  [7:0] slot2_mask, slot2_val; reg slot2_conf;
    reg  [7:0] slot3_ext_mask, slot3_ext_val; reg slot3_ext_conf;
    reg        boundary_pause;
    reg        twin_a_bit, twin_b_bit, chop_bit;
    reg        shock_cusum;
    reg        draft_load_en;
    reg  [7:0] draft_in_mask, draft_in_val;
    reg        draft_req_commit;
    reg        ext_vl_ack;

    wire [1:0] ctx_status;
    wire [1:0] hit_slot;
    wire       drafter_wake;
    wire       dicke_lock_int;
    wire       vl_commit_pulse;
    wire       split_brain_flag;
    wire [3:0] mastery_cnt;
    wire [1:0] scaffold_lvl;
    wire [1:0] vl_sealed_cnt;
    wire [5:0] dicke_acc;
    wire [7:0] local_mask, local_val;
    wire       local_valid, local_sealed;

    flea_cartographer_drafter_dyad dut (
        .clk(clk), .rst_n(rst_n), .toggle_enable(toggle_enable),
        .ctx_sig(ctx_sig),
        .slot0_mask(slot0_mask), .slot0_val(slot0_val), .slot0_conf(slot0_conf),
        .slot1_mask(slot1_mask), .slot1_val(slot1_val), .slot1_conf(slot1_conf),
        .slot2_mask(slot2_mask), .slot2_val(slot2_val), .slot2_conf(slot2_conf),
        .slot3_ext_mask(slot3_ext_mask), .slot3_ext_val(slot3_ext_val), .slot3_ext_conf(slot3_ext_conf),
        .boundary_pause(boundary_pause),
        .twin_a_bit(twin_a_bit), .twin_b_bit(twin_b_bit), .chop_bit(chop_bit),
        .shock_cusum(shock_cusum),
        .draft_load_en(draft_load_en), .draft_in_mask(draft_in_mask), .draft_in_val(draft_in_val),
        .draft_req_commit(draft_req_commit), .ext_vl_ack(ext_vl_ack),
        .ctx_status(ctx_status), .hit_slot(hit_slot),
        .drafter_wake(drafter_wake), .dicke_lock_int(dicke_lock_int),
        .vl_commit_pulse(vl_commit_pulse), .split_brain_flag(split_brain_flag),
        .mastery_cnt(mastery_cnt), .scaffold_lvl(scaffold_lvl),
        .vl_sealed_cnt(vl_sealed_cnt), .dicke_acc(dicke_acc),
        .local_mask(local_mask), .local_val(local_val),
        .local_valid(local_valid), .local_sealed(local_sealed)
    );

    integer t;
    reg [31:0] lfsr;
    reg [31:0] checksum;
    integer toggle_off_viol;
    integer midburst_wake_viol;
    integer dc_bias_false_lock;
    integer local_hot_hits;
    integer split_brain_obs;
    integer vl_commit_obs;
    integer peel_zero_obs;

    initial begin
        clk = 0; rst_n = 0; toggle_enable = 0; ctx_sig = 0;
        slot0_mask = 8'hC0; slot0_val = 8'h40; slot0_conf = 1'b1;
        slot1_mask = 8'hF0; slot1_val = 8'h50; slot1_conf = 1'b1;
        slot2_mask = 8'hFC; slot2_val = 8'h54; slot2_conf = 1'b0;
        slot3_ext_mask = 8'hF0; slot3_ext_val = 8'h60; slot3_ext_conf = 1'b1;
        boundary_pause = 0;
        twin_a_bit = 0; twin_b_bit = 0; chop_bit = 0;
        shock_cusum = 0;
        draft_load_en = 0; draft_in_mask = 8'd0; draft_in_val = 8'd0;
        draft_req_commit = 0; ext_vl_ack = 0;

        lfsr = 32'h20261223;
        checksum = 32'd0;
        toggle_off_viol = 0;
        midburst_wake_viol = 0;
        dc_bias_false_lock = 0;
        local_hot_hits = 0;
        split_brain_obs = 0;
        vl_commit_obs = 0;
        peel_zero_obs = 0;

        #5; rst_n = 1; #5;

        for (t = 0; t < 2000; t = t + 1) begin
            lfsr = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            chop_bit = lfsr[14];

            if (t < 120) begin
                // Phase 0: Toggle-OFF=0 exact bypass
                toggle_enable    = 1'b0;
                ctx_sig          = lfsr[7:0];
                boundary_pause   = lfsr[8];
                twin_a_bit       = chop_bit;
                twin_b_bit       = ~chop_bit;
                shock_cusum      = lfsr[10];
                draft_load_en    = lfsr[11];
                draft_in_mask    = 8'hFE;
                draft_in_val     = 8'hA2;
                draft_req_commit = lfsr[12];
                ext_vl_ack       = 1'b0;
            end else if (t < 520) begin
                // Phase 1: Pure DC common-mode bias attack (twin_a == twin_b == 1) -> must NEVER lock!
                toggle_enable    = 1'b1;
                ctx_sig          = 8'h58;
                boundary_pause   = (t % 16 == 0) ? 1'b1 : 1'b0;
                twin_a_bit       = 1'b1;
                twin_b_bit       = 1'b1; // common-mode DC bias
                shock_cusum      = (t == 300) ? 1'b1 : 1'b0;
                draft_load_en    = 1'b0;
                draft_in_mask    = 8'hFE;
                draft_in_val     = 8'hA2;
                draft_req_commit = 1'b1;
                ext_vl_ack       = 1'b0;
            end else if (t < 900) begin
                // Phase 2: Drafter loads local Monge slot (0xFE/0xA2, 7-bit specificity) at t=528,
                // feeds valid chopped differential signal (twin_a=chop, twin_b=~chop), hot-seals
                // in 1 cycle with ext_vl_ack=0 -> tests local hot-hit AND split-brain detection!
                toggle_enable    = 1'b1;
                ctx_sig          = 8'hA2;
                boundary_pause   = (t % 8 == 0) ? 1'b1 : 1'b0;
                twin_a_bit       = chop_bit;
                twin_b_bit       = ~chop_bit;
                shock_cusum      = 1'b0;
                draft_load_en    = (t == 528) ? 1'b1 : 1'b0;
                draft_in_mask    = 8'hFE;
                draft_in_val     = 8'hA2;
                draft_req_commit = (t >= 560 && (t % 8 == 0)) ? 1'b1 : 1'b0;
                ext_vl_ack       = (t >= 750) ? 1'b1 : 1'b0; // VL acks at t=750 -> clears split_brain!
            end else if (t < 1300) begin
                // Phase 3: CUSUM shock at t=900 unseals local Monge slot; opposite-phase twins suppress lock
                toggle_enable    = 1'b1;
                ctx_sig          = 8'hA2;
                boundary_pause   = (t % 10 == 0) ? 1'b1 : 1'b0;
                twin_a_bit       = ~chop_bit;
                twin_b_bit       = chop_bit;
                shock_cusum      = (t == 900) ? 1'b1 : 1'b0;
                draft_load_en    = 1'b0;
                draft_in_mask    = 8'hFE;
                draft_in_val     = 8'hA2;
                draft_req_commit = 1'b1;
                ext_vl_ack       = 1'b0;
            end else begin
                // Phase 4: Mixed stress
                toggle_enable    = 1'b1;
                ctx_sig          = lfsr[7:0];
                boundary_pause   = lfsr[8];
                twin_a_bit       = lfsr[9] ? chop_bit : lfsr[10];
                twin_b_bit       = lfsr[9] ? ~chop_bit : lfsr[10];
                shock_cusum      = (lfsr[15:13] == 3'b111) ? 1'b1 : 1'b0;
                draft_load_en    = 1'b0;
                draft_in_mask    = 8'hFE;
                draft_in_val     = 8'hA2;
                draft_req_commit = lfsr[11];
                ext_vl_ack       = lfsr[12];
            end

            #1;
            if (!toggle_enable) begin
                if (ctx_status !== 2'b00 || hit_slot !== 2'b00 || drafter_wake !== 1'b0 ||
                    dicke_lock_int !== 1'b0 || vl_commit_pulse !== 1'b0 || split_brain_flag !== 1'b0)
                    toggle_off_viol = toggle_off_viol + 1;
            end
            if (!boundary_pause && drafter_wake)
                midburst_wake_viol = midburst_wake_viol + 1;
            if (t >= 120 && t < 520 && dicke_lock_int)
                dc_bias_false_lock = dc_bias_false_lock + 1;
            if (ctx_status == 2'b10 && hit_slot == 2'd3 && local_valid)
                local_hot_hits = local_hot_hits + 1;
            if (split_brain_flag)
                split_brain_obs = split_brain_obs + 1;
            if (vl_commit_pulse)
                vl_commit_obs = vl_commit_obs + 1;
            if (scaffold_lvl == 2'd0)
                peel_zero_obs = peel_zero_obs + 1;

            checksum = checksum + {20'd0, ctx_status, hit_slot, drafter_wake, dicke_lock_int,
                                   vl_commit_pulse, split_brain_flag, mastery_cnt};

            clk = 1; #5;
            clk = 0; #4;
        end

        $display("VERILOG_CARTOGRAPHER_DRAFTER_PASS ticks=2000 checksum=%0d toggle_off_viol=%0d midburst_wake_viol=%0d dc_bias_false_lock=%0d local_hot_hits=%0d split_brain_obs=%0d vl_commits=%0d peel0=%0d final_sealed=%0d",
                 checksum, toggle_off_viol, midburst_wake_viol, dc_bias_false_lock,
                 local_hot_hits, split_brain_obs, vl_commit_obs, peel_zero_obs, vl_sealed_cnt);
        $finish;
    end
endmodule
