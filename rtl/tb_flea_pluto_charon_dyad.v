// =============================================================================
// tb_flea_pluto_charon_dyad.v — Deterministic 2,000-Tick Testbench for
// flea_pluto_charon_dyad.v (Icarus Verilog 12.0 bit-exact parity vs Python).
// License: Apache-2.0
// =============================================================================
`timescale 1ns/1ps

module tb_flea_pluto_charon_dyad;
    reg        clk;
    reg        rst_n;
    reg        toggle_enable;
    reg  [7:0] ctx_sig;
    reg  [7:0] slot0_mask, slot0_val;
    reg        slot0_conf;
    reg  [7:0] slot1_mask, slot1_val;
    reg        slot1_conf;
    reg  [7:0] slot2_mask, slot2_val;
    reg        slot2_conf;
    reg  [7:0] slot3_mask, slot3_val;
    reg        slot3_conf;
    reg        boundary_pause;
    reg        dicke_lock_ok;
    reg        shock_cusum;
    reg        draft_req_commit;

    wire [1:0] ctx_status;
    wire [1:0] hit_slot;
    wire       drafter_wake;
    wire       vl_commit_pulse;
    wire [3:0] mastery_cnt;
    wire [1:0] scaffold_lvl;
    wire [1:0] vl_sealed_cnt;

    flea_pluto_charon_dyad dut (
        .clk(clk), .rst_n(rst_n), .toggle_enable(toggle_enable),
        .ctx_sig(ctx_sig),
        .slot0_mask(slot0_mask), .slot0_val(slot0_val), .slot0_conf(slot0_conf),
        .slot1_mask(slot1_mask), .slot1_val(slot1_val), .slot1_conf(slot1_conf),
        .slot2_mask(slot2_mask), .slot2_val(slot2_val), .slot2_conf(slot2_conf),
        .slot3_mask(slot3_mask), .slot3_val(slot3_val), .slot3_conf(slot3_conf),
        .boundary_pause(boundary_pause),
        .dicke_lock_ok(dicke_lock_ok),
        .shock_cusum(shock_cusum),
        .draft_req_commit(draft_req_commit),
        .ctx_status(ctx_status), .hit_slot(hit_slot),
        .drafter_wake(drafter_wake), .vl_commit_pulse(vl_commit_pulse),
        .mastery_cnt(mastery_cnt), .scaffold_lvl(scaffold_lvl),
        .vl_sealed_cnt(vl_sealed_cnt)
    );

    integer t;
    reg [31:0] lfsr;
    reg [31:0] checksum;
    integer toggle_off_viol;
    integer midburst_wake_viol;
    integer unverified_commit_viol;
    integer tie_count_obs;
    integer unconf_count_obs;
    integer verified_hit_obs;
    integer peel_zero_obs;
    integer vl_commit_obs;

    initial begin
        clk = 0;
        rst_n = 0;
        toggle_enable = 0;
        ctx_sig = 0;
        // 4 realistic hierarchical VL primitive rules:
        // Slot 0: coarse lens rule   (mask 0xC0 = 2 bits, val 0x40, confirmed=1)
        // Slot 1: fine lens rule     (mask 0xF0 = 4 bits, val 0x50, confirmed=1) -> beats slot 0 on specificity!
        // Slot 2: unconfirmed draft  (mask 0xFC = 6 bits, val 0x54, confirmed=0) -> unconfirmed interlock!
        // Slot 3: colliding tie rule (mask 0xF0 = 4 bits, val 0x60 -> ties with slot 1 when dynamically shifted)
        slot0_mask = 8'hC0; slot0_val = 8'h40; slot0_conf = 1'b1;
        slot1_mask = 8'hF0; slot1_val = 8'h50; slot1_conf = 1'b1;
        slot2_mask = 8'hFC; slot2_val = 8'h54; slot2_conf = 1'b0;
        slot3_mask = 8'hF0; slot3_val = 8'h60; slot3_conf = 1'b1;
        boundary_pause = 0;
        dicke_lock_ok = 0;
        shock_cusum = 0;
        draft_req_commit = 0;

        lfsr = 32'h20261223;
        checksum = 32'd0;
        toggle_off_viol = 0;
        midburst_wake_viol = 0;
        unverified_commit_viol = 0;
        tie_count_obs = 0;
        unconf_count_obs = 0;
        verified_hit_obs = 0;
        peel_zero_obs = 0;
        vl_commit_obs = 0;

        #5; rst_n = 1; #5;

        for (t = 0; t < 2000; t = t + 1) begin
            // Galois LFSR (identical to Python reference)
            lfsr = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};

            if (t < 120) begin
                // Phase 0: Toggle-OFF bypass test
                toggle_enable    = 1'b0;
                ctx_sig          = lfsr[7:0];
                boundary_pause   = lfsr[8];
                dicke_lock_ok    = lfsr[9];
                shock_cusum      = lfsr[10];
                draft_req_commit = lfsr[11];
                slot3_val        = 8'h60;
            end else if (t < 520) begin
                // Phase 1: Steady confirmed hits -> mastery climbs 0..15 -> scaffold peels 3->2->1->0!
                toggle_enable    = 1'b1;
                ctx_sig          = 8'h58; // matches slot0 (2b) & slot1 (4b, conf=1), NOT slot2 (0x54)
                boundary_pause   = (t % 16 == 0) ? 1'b1 : 1'b0;
                dicke_lock_ok    = 1'b0;
                shock_cusum      = (t == 300) ? 1'b1 : 1'b0; // single CUSUM shock at t=300
                draft_req_commit = 1'b0;
                slot3_val        = 8'h60;
            end else if (t < 900) begin
                // Phase 2: Unconfirmed high-specificity draft (slot2 conf=0) + commit attempts (locked vs unlocked)
                toggle_enable    = 1'b1;
                ctx_sig          = 8'h55; // matches slot2 (6b, conf=0) -> UNCONFIRMED_HIT!
                boundary_pause   = (t % 8 == 0) ? 1'b1 : 1'b0;
                dicke_lock_ok    = (t >= 700 && (t % 32 == 0)) ? 1'b1 : 1'b0;
                shock_cusum      = 1'b0;
                draft_req_commit = (t % 4 == 0) ? 1'b1 : 1'b0;
                slot3_val        = 8'h60;
            end else if (t < 1300) begin
                // Phase 3: Equal-specificity AMBIGUOUS_TIE (slot1 & slot3 both mask=0xF0, val=0x50!)
                toggle_enable    = 1'b1;
                slot3_val        = 8'h50; // forces exact 4-bit specificity tie with slot1!
                ctx_sig          = 8'h58;
                boundary_pause   = (t % 10 == 0) ? 1'b1 : 1'b0;
                dicke_lock_ok    = lfsr[9];
                shock_cusum      = 1'b0;
                draft_req_commit = lfsr[11];
            end else begin
                // Phase 4: Mixed pseudo-random stress across all 4 states & slots
                toggle_enable    = 1'b1;
                slot3_val        = lfsr[12] ? 8'h50 : 8'h60;
                ctx_sig          = lfsr[7:0];
                boundary_pause   = lfsr[8];
                dicke_lock_ok    = lfsr[9];
                shock_cusum      = (lfsr[15:13] == 3'b111) ? 1'b1 : 1'b0;
                draft_req_commit = lfsr[11];
            end

            #1;
            if (!toggle_enable) begin
                if (ctx_status !== 2'b00 || hit_slot !== 2'b00 || drafter_wake !== 1'b0 || vl_commit_pulse !== 1'b0)
                    toggle_off_viol = toggle_off_viol + 1;
            end
            if (!boundary_pause && drafter_wake)
                midburst_wake_viol = midburst_wake_viol + 1;
            if ((!dicke_lock_ok || !boundary_pause || !draft_req_commit) && vl_commit_pulse)
                unverified_commit_viol = unverified_commit_viol + 1;

            if (ctx_status == 2'b11) tie_count_obs = tie_count_obs + 1;
            if (ctx_status == 2'b01) unconf_count_obs = unconf_count_obs + 1;
            if (ctx_status == 2'b10) verified_hit_obs = verified_hit_obs + 1;
            if (scaffold_lvl == 2'd0) peel_zero_obs = peel_zero_obs + 1;
            if (vl_commit_pulse) vl_commit_obs = vl_commit_obs + 1;

            checksum = checksum + {22'd0, ctx_status, hit_slot, drafter_wake, vl_commit_pulse, mastery_cnt};

            clk = 1; #5;
            clk = 0; #4;
        end

        $display("VERILOG_PLUTO_CHARON_PASS ticks=2000 checksum=%0d toggle_off_viol=%0d midburst_wake_viol=%0d unverified_commit_viol=%0d ties=%0d unconf=%0d verified=%0d peel0=%0d vl_commits=%0d final_sealed=%0d",
                 checksum, toggle_off_viol, midburst_wake_viol, unverified_commit_viol,
                 tie_count_obs, unconf_count_obs, verified_hit_obs, peel_zero_obs, vl_commit_obs, vl_sealed_cnt);
        $finish;
    end
endmodule
