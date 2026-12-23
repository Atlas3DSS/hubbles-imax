// tb_flea_imax_core.v — Strict Verilog-2001 Testbench for Miniature Flea IMAX
// Mirrors rtl/test_flea_imax_c99.c bit-for-bit across G0..G4 + Toggle-OFF=0,
// outputting machine-readable JSON for 3-way (C99 == NumPy == Verilog RTL) parity check.
// Licensed under Apache-2.0. certifies_zero_unknowns = false.

`timescale 1ns/1ps

module tb_flea_imax_core;
    // DUT 1: Hadamard-16 zero-multiplier downcast
    reg  [127:0] s_jungle_flat;
    reg  [3:0]   slot_sel;
    wire signed [11:0] dot_out;
    wire         is_flagged;

    flea_hadamard16_downcast dut_h16 (
        .s_jungle_flat(s_jungle_flat),
        .slot_sel(slot_sel),
        .dot_out(dot_out),
        .is_flagged(is_flagged)
    );

    // DUT 2: 2-bit Belnap visor + 1-bit polarity + Toggle-OFF=0
    reg        v_enable;
    reg        v_in_known;
    reg        v_l1;
    reg        v_l2;
    reg        v_pol;
    wire [1:0] v_opcode;
    wire       v_skip;
    wire       v_seek;

    flea_belnap_visor dut_visor (
        .enable(v_enable),
        .in_known(v_in_known),
        .hits_nogood_l1(v_l1),
        .hits_nogood_l2(v_l2),
        .polarity_inv(v_pol),
        .opcode(v_opcode),
        .skip_forward_pass(v_skip),
        .seek_frontier(v_seek)
    );

    // DUT 3: Core sequential tile
    reg        clk;
    reg        rst_n;
    reg        c_enable;
    reg        write_l1_en;
    reg [15:0] write_l1_tag;
    reg        plank_in_valid;
    reg [15:0] plank_in_tag;
    reg        adj_nogood_hit;
    reg        lead_dead_pop;
    reg [15:0] lead_dead_tag;

    wire       tap1_valid, tap3_valid, tap5_valid, tap12_valid;
    wire [15:0] tap1_tag, tap3_tag, tap5_tag, tap12_tag;
    wire       seam_plank_cast;
    wire       cf_deliver_valid;
    wire [15:0] cf_deliver_tag;
    wire       evict_valid;
    wire [15:0] evict_tag;

    flea_imax_core dut_core (
        .clk(clk),
        .rst_n(rst_n),
        .enable(c_enable),
        .write_l1_en(write_l1_en),
        .write_l1_tag(write_l1_tag),
        .plank_in_valid(plank_in_valid),
        .plank_in_tag(plank_in_tag),
        .adj_nogood_hit(adj_nogood_hit),
        .lead_dead_pop(lead_dead_pop),
        .lead_dead_tag(lead_dead_tag),
        .tap1_valid(tap1_valid),
        .tap3_valid(tap3_valid),
        .tap5_valid(tap5_valid),
        .tap12_valid(tap12_valid),
        .tap1_tag(tap1_tag),
        .tap3_tag(tap3_tag),
        .tap5_tag(tap5_tag),
        .tap12_tag(tap12_tag),
        .seam_plank_cast(seam_plank_cast),
        .cf_deliver_valid(cf_deliver_valid),
        .cf_deliver_tag(cf_deliver_tag),
        .evict_valid(evict_valid),
        .evict_tag(evict_tag)
    );

    task tick_core;
        begin
            #1 clk = 1'b1;
            #1 clk = 1'b0;
            #1;
        end
    endtask

    task reset_core;
        begin
            clk = 1'b0;
            rst_n = 1'b0;
            c_enable = 1'b0;
            write_l1_en = 1'b0;
            write_l1_tag = 16'd0;
            plank_in_valid = 1'b0;
            plank_in_tag = 16'd0;
            adj_nogood_hit = 1'b0;
            lead_dead_pop = 1'b0;
            lead_dead_tag = 16'd0;
            #2 rst_n = 1'b1;
            #1;
        end
    endtask

    integer i, j, s, cyc, h;
    integer en_i, k_i, l1_i, l2_i, pol_i;
    reg [31:0] rng;
    reg [15:0] mask;
    reg signed [11:0] sum_j;
    reg signed [7:0]  val_j;
    reg [3:0]         m_sj;
    reg               h_neg, b_neg, p_neg;
    reg signed [11:0] exp_dot;
    reg [63:0]        dot_checksum;

    integer g0_ok, g1_ok, g2_ok, g3_ok, g4_ok, g5_toggle_ok;
    integer evict_cnt;
    integer tap_hit0, tap_hit1, tap_hit2, tap_hit3, seam_cyc;
    integer deliver_cyc;
    integer ov0, ov1, ov2, ov_tmp;
    reg [1:0] exp_op;
    reg       exp_skip, exp_seek, n_any;

    initial begin
        g0_ok = 1;
        g1_ok = 1;
        g2_ok = 1;
        g3_ok = 1;
        g4_ok = 1;
        g5_toggle_ok = 1;

        // G0: 10,000 random 16-bit xorshift32 Hadamard-16 vectors (160,000 dot products)
        rng = 32'd20261222;
        dot_checksum = 64'd0;
        for (i = 0; i < 10000; i = i + 1) begin
            rng = rng ^ (rng << 13);
            rng = rng ^ (rng >> 17);
            rng = rng ^ (rng << 5);
            mask = rng[15:0];

            // Build 128-bit packed int8 S_jungle vector matching C99 flea_hadamard16_encode
            for (j = 0; j < 16; j = j + 1) begin
                sum_j = 12'sd0;
                for (s = 0; s < 16; s = s + 1) begin
                    b_neg = ~mask[s];
                    m_sj  = s[3:0] & j[3:0];
                    h_neg = ^m_sj;
                    p_neg = b_neg ^ h_neg;
                    if (p_neg)
                        sum_j = sum_j - 12'sd4;
                    else
                        sum_j = sum_j + 12'sd4;
                end
                val_j = sum_j[7:0];
                s_jungle_flat[j*8 +: 8] = val_j;
            end

            for (s = 0; s < 16; s = s + 1) begin
                slot_sel = s[3:0];
                #1;
                exp_dot = mask[s] ? 12'sd64 : -12'sd64;
                if (dot_out !== exp_dot) g0_ok = 0;
                if (is_flagged !== mask[s]) g0_ok = 0;
                dot_checksum = dot_checksum + {{52{dot_out[11]}}, dot_out} + 64'd2048;
            end
        end

        // G1: Exhaustive 32-case Belnap visor truth table
        for (en_i = 0; en_i <= 1; en_i = en_i + 1) begin
            for (k_i = 0; k_i <= 1; k_i = k_i + 1) begin
                for (l1_i = 0; l1_i <= 1; l1_i = l1_i + 1) begin
                    for (l2_i = 0; l2_i <= 1; l2_i = l2_i + 1) begin
                        for (pol_i = 0; pol_i <= 1; pol_i = pol_i + 1) begin
                            v_enable   = en_i[0];
                            v_in_known = k_i[0];
                            v_l1       = l1_i[0];
                            v_l2       = l2_i[0];
                            v_pol      = pol_i[0];
                            #1;
                            if (!v_enable) begin
                                if (v_opcode !== 2'b01 || v_skip !== 1'b0 || v_seek !== 1'b0)
                                    g1_ok = 0;
                            end else begin
                                n_any = v_l1 | v_l2;
                                case ({v_in_known, n_any})
                                    2'b10: exp_op = 2'b01;
                                    2'b01: exp_op = 2'b10;
                                    2'b11: exp_op = 2'b00;
                                    2'b00: exp_op = 2'b11;
                                endcase
                                if (!v_pol) begin
                                    exp_skip = (exp_op == 2'b10) || (exp_op == 2'b00);
                                    exp_seek = 1'b0;
                                end else begin
                                    exp_skip = (exp_op == 2'b01) || (exp_op == 2'b10);
                                    exp_seek = (exp_op == 2'b11) || (exp_op == 2'b00);
                                end
                                if (v_opcode !== exp_op || v_skip !== exp_skip || v_seek !== exp_seek)
                                    g1_ok = 0;
                            end
                        end
                    end
                end
            end
        end

        // G2: L1 16-slot ring buffer + deterministic 16 L2 evictions
        reset_core();
        evict_cnt = 0;
        for (i = 0; i < 32; i = i + 1) begin
            c_enable = 1'b1;
            write_l1_en = 1'b1;
            write_l1_tag = 16'd100 + i[15:0];
            tick_core();
            if (i < 16) begin
                if (evict_valid !== 1'b0) g2_ok = 0;
            end else begin
                if (evict_valid !== 1'b1 || evict_tag !== (16'd100 + i[15:0] - 16'd16)) g2_ok = 0;
                evict_cnt = evict_cnt + 1;
            end
        end
        if (evict_cnt != 16) g2_ok = 0;

        // G5 (Toggle-OFF = 0 check on core outputs right after active eviction)
        c_enable = 1'b0;
        #1;
        if (evict_valid !== 1'b0 || evict_tag !== 16'd0 || tap1_valid !== 1'b0 ||
            seam_plank_cast !== 1'b0 || cf_deliver_valid !== 1'b0)
            g5_toggle_ok = 0;

        // G3: {1, 3, 5, 12} Golomb Plank Shift Register + Step+1 SeamPlank cast
        reset_core();
        tap_hit0 = 0; tap_hit1 = 0; tap_hit2 = 0; tap_hit3 = 0; seam_cyc = -1;
        for (cyc = 1; cyc <= 14; cyc = cyc + 1) begin
            c_enable       = 1'b1;
            plank_in_valid = (cyc == 1);
            plank_in_tag   = (cyc == 1) ? 16'hBEEF : 16'd0;
            adj_nogood_hit = (cyc == 2);
            tick_core();
            if (cyc == 1  && tap1_valid  && tap1_tag  == 16'hBEEF) tap_hit0 = 1;
            if (cyc == 3  && tap3_valid  && tap3_tag  == 16'hBEEF) tap_hit1 = 1;
            if (cyc == 5  && tap5_valid  && tap5_tag  == 16'hBEEF) tap_hit2 = 1;
            if (cyc == 12 && tap12_valid && tap12_tag == 16'hBEEF) tap_hit3 = 1;
            if (seam_plank_cast) seam_cyc = cyc;
        end
        if (!(tap_hit0 && tap_hit1 && tap_hit2 && tap_hit3 && seam_cyc == 2))
            g3_ok = 0;

        // G4: Delta=2 Counter-Flow Backward Bypass Timing across h_detect in {1, 2, 3}
        ov0 = -1; ov1 = -1; ov2 = -1;
        for (h = 1; h <= 3; h = h + 1) begin
            reset_core();
            deliver_cyc = -1;
            for (cyc = 1; cyc <= 8; cyc = cyc + 1) begin
                c_enable      = 1'b1;
                lead_dead_pop = (cyc == h);
                lead_dead_tag = (cyc == h) ? (16'hA000 + h[15:0]) : 16'd0;
                tick_core();
                if (cf_deliver_valid && cf_deliver_tag == (16'hA000 + h[15:0]))
                    deliver_cyc = cyc + 1;
            end
            ov_tmp = deliver_cyc - 3;
            if (ov_tmp < 0) ov_tmp = 0;
            if (h == 1) ov0 = ov_tmp;
            if (h == 2) ov1 = ov_tmp;
            if (h == 3) ov2 = ov_tmp;
        end
        if (!(ov0 == 0 && ov1 == 1 && ov2 == 2))
            g4_ok = 0;

        $display("{");
        $display("  \"verilog_simulator\": \"iverilog-12.0\",");
        $display("  \"dot_checksum_160k\": %0d,", dot_checksum);
        $display("  \"G0_hadamard16_160k_exact\": %s,", g0_ok ? "true" : "false");
        $display("  \"G1_belnap_32case_truth_table_exact\": %s,", g1_ok ? "true" : "false");
        $display("  \"G2_l1_ring16_and_16_l2_evictions_exact\": %s,", g2_ok ? "true" : "false");
        $display("  \"G3_golomb_1_3_5_12_taps_and_seamplank_exact\": %s,", g3_ok ? "true" : "false");
        $display("  \"G4_counterflow_d2_overshoot_h1_h2_h3\": [%0d, %0d, %0d],", ov0, ov1, ov2);
        $display("  \"G4_counterflow_kinematic_exact\": %s,", g4_ok ? "true" : "false");
        $display("  \"G5_toggle_off_zero_exact\": %s,", g5_toggle_ok ? "true" : "false");
        $display("  \"all_verilog_gates_pass\": %s", (g0_ok && g1_ok && g2_ok && g3_ok && g4_ok && g5_toggle_ok) ? "true" : "false");
        $display("}");
        $finish;
    end
endmodule
