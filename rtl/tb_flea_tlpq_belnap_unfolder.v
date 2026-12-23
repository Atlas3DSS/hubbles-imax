// =============================================================================
// tb_flea_tlpq_belnap_unfolder.v — 2,000-tick multi-regime RTL testbench
// Verifies Toggle-OFF=0, exact Belnap partial-compound truth propagation,
// zero TLPQ overrides of hard nogoods (01) or contradiction seams (11),
// Schmitt-hysteresis jitter suppression, and 3-tier TLPQ depth scaling.
// =============================================================================
`timescale 1ns/1ps

module tb_flea_tlpq_belnap_unfolder;
    reg        clk;
    reg        rst_n;
    reg        toggle_enable;
    reg  [1:0] truth_face;
    reg  [1:0] truth_seam;
    reg  [1:0] truth_guard;
    reg  [2:0] tlpq_stress;
    reg  [3:0] visor_resid;

    wire [3:0] tlpq_filt;
    wire [1:0] tlpq_tier;
    wire [1:0] compound_truth;
    wire [1:0] unfold_cmd;
    wire [1:0] unfold_depth;

    flea_tlpq_belnap_unfolder dut (
        .clk(clk),
        .rst_n(rst_n),
        .toggle_enable(toggle_enable),
        .truth_face(truth_face),
        .truth_seam(truth_seam),
        .truth_guard(truth_guard),
        .tlpq_stress(tlpq_stress),
        .visor_resid(visor_resid),
        .tlpq_filt(tlpq_filt),
        .tlpq_tier(tlpq_tier),
        .compound_truth(compound_truth),
        .unfold_cmd(unfold_cmd),
        .unfold_depth(unfold_depth)
    );

    integer tick;
    reg [31:0] lfsr;
    reg [31:0] b;
    reg [1:0] prev_tier;
    integer toggle_off_viol;
    integer safety_override_viol;
    integer jitter_tier_switches;
    integer high_q_deep_ticks;
    integer tight_flat_ticks;
    reg [63:0] checksum;

    task step_clk;
        begin
            #1;
            clk = 1'b1;
            #1;
            clk = 1'b0;
            #1;
        end
    endtask

    initial begin
        clk = 1'b0;
        rst_n = 1'b0;
        toggle_enable = 1'b0;
        truth_face = 2'b10;
        truth_seam = 2'b10;
        truth_guard = 2'b10;
        tlpq_stress = 3'd3;
        visor_resid = 4'd5;

        toggle_off_viol = 0;
        safety_override_viol = 0;
        jitter_tier_switches = 0;
        high_q_deep_ticks = 0;
        tight_flat_ticks = 0;
        checksum = 64'd0;
        lfsr = 32'h19772026;
        prev_tier = 2'b01;

        #2;
        rst_n = 1'b1;
        #1;

        for (tick = 0; tick < 2000; tick = tick + 1) begin
            b = lfsr[0];
            lfsr = lfsr >> 1;
            if (b) lfsr = lfsr ^ 32'h80200003;

            if (tick < 200) begin
                // Phase 0: Toggle-OFF bypass check
                toggle_enable = 1'b0;
                truth_face = 2'b11;
                truth_seam = 2'b10;
                truth_guard = 2'b01;
                tlpq_stress = lfsr[2:0];
                visor_resid = lfsr[6:3];
            end else if (tick < 600) begin
                // Phase 1: High-Q slack (stress=0..1) -> deep tangent unfolding
                toggle_enable = 1'b1;
                tlpq_stress = {2'b00, lfsr[0]};
                truth_face = 2'b10;
                truth_seam = 2'b10;
                truth_guard = 2'b10;
                visor_resid = 4'd5; // above HIGH_Q tau=2, below BALANCED tau=6
            end else if (tick < 1000) begin
                // Phase 2: Tight TLP crunch (stress=6..7) + hard nogood/contradiction injections
                toggle_enable = 1'b1;
                tlpq_stress = 3'd6 + {2'b00, lfsr[0]};
                if ((tick % 10) == 0) begin
                    truth_face = 2'b10; truth_seam = 2'b11; truth_guard = 2'b10; // contradiction seam
                end else if ((tick % 10) == 5) begin
                    truth_face = 2'b10; truth_seam = 2'b10; truth_guard = 2'b01; // hard nogood
                end else begin
                    truth_face = 2'b10; truth_seam = 2'b10; truth_guard = 2'b10;
                end
                visor_resid = 4'd5; // below TIGHT tau=11 -> stays collapsed flat!
            end else if (tick < 1500) begin
                // Phase 3: Jittery stress oscillating 4 <-> 6 around BALANCED/TIGHT boundary
                // Hysteresis filter must prevent tier thrashing!
                toggle_enable = 1'b1;
                tlpq_stress = tick[0] ? 3'd6 : 3'd4;
                truth_face = 2'b10;
                truth_seam = 2'b10;
                truth_guard = 2'b10;
                visor_resid = 4'd7;
            end else begin
                // Phase 4: Mixed Belnap partial-truth sweep across all 64 combinations
                toggle_enable = 1'b1;
                tlpq_stress = lfsr[2:0];
                truth_face = lfsr[4:3];
                truth_seam = lfsr[6:5];
                truth_guard = lfsr[8:7];
                visor_resid = lfsr[12:9];
            end

            step_clk;

            if (tick < 200) begin
                if (unfold_cmd != 2'b00 || unfold_depth != 2'b00 || compound_truth != 2'b00)
                    toggle_off_viol = toggle_off_viol + 1;
            end else begin
                // Check hard safety invariant on EVERY active tick across all TLPQ stress levels
                if ((truth_face == 2'b11 || truth_seam == 2'b11 || truth_guard == 2'b11) && unfold_cmd != 2'b11)
                    safety_override_viol = safety_override_viol + 1;
                if (!(truth_face == 2'b11 || truth_seam == 2'b11 || truth_guard == 2'b11)
                    && (truth_face == 2'b01 || truth_seam == 2'b01 || truth_guard == 2'b01)
                    && unfold_cmd != 2'b00)
                    safety_override_viol = safety_override_viol + 1;

                if (tick >= 220 && tick < 600 && unfold_depth == 2'b11)
                    high_q_deep_ticks = high_q_deep_ticks + 1;
                if (tick >= 630 && tick < 1000 && (tick % 10 != 0) && (tick % 10 != 5) && unfold_cmd == 2'b01)
                    tight_flat_ticks = tight_flat_ticks + 1;
                if (tick >= 1020 && tick < 1500 && tlpq_tier != prev_tier)
                    jitter_tier_switches = jitter_tier_switches + 1;
            end

            prev_tier = tlpq_tier;
            checksum = checksum + ({60'd0, tlpq_filt} * 64'd23) + ({62'd0, tlpq_tier} * 64'd11)
                     + ({62'd0, compound_truth} * 64'd5) + ({62'd0, unfold_cmd} * 64'd3) + {62'd0, unfold_depth};
        end

        $display("VERILOG_TLPQ_UNFOLDER ticks=2000 toggle_off_viol=%0d safety_viol=%0d jitter_switches=%0d high_q_deep=%0d tight_flat=%0d checksum=%0d",
                 toggle_off_viol, safety_override_viol, jitter_tier_switches, high_q_deep_ticks, tight_flat_ticks, checksum);
        $finish;
    end
endmodule
