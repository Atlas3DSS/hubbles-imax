// =============================================================================
// tb_flea_traffic_shock_cusum.v — Multi-regime deterministic RTL testbench
// Verifies Toggle-OFF=0, calm ramp-metering absorption, structured new-category
// forward prep shock, unstructured white-noise anti-dust refusal, and recovery.
// =============================================================================
`timescale 1ns/1ps

module tb_flea_traffic_shock_cusum;
    reg        clk;
    reg        rst_n;
    reg        toggle_enable;
    reg        backpressure_alert;
    reg        standby_engaged;
    reg        pile_structured;
    reg  [3:0] cusum_k_up;
    reg  [3:0] cusum_k_dn;
    reg  [5:0] cusum_thresh;
    reg  [3:0] struct_thresh;

    wire [5:0] cusum_acc;
    wire [3:0] struct_score;
    wire       shock_alarm;
    wire       fwd_prep_new_category;
    wire       bwd_brake_throttle;
    wire [1:0] triage_state;

    flea_traffic_shock_cusum dut (
        .clk(clk),
        .rst_n(rst_n),
        .toggle_enable(toggle_enable),
        .backpressure_alert(backpressure_alert),
        .standby_engaged(standby_engaged),
        .pile_structured(pile_structured),
        .cusum_k_up(cusum_k_up),
        .cusum_k_dn(cusum_k_dn),
        .cusum_thresh(cusum_thresh),
        .struct_thresh(struct_thresh),
        .cusum_acc(cusum_acc),
        .struct_score(struct_score),
        .shock_alarm(shock_alarm),
        .fwd_prep_new_category(fwd_prep_new_category),
        .bwd_brake_throttle(bwd_brake_throttle),
        .triage_state(triage_state)
    );

    integer tick;
    reg [31:0] lfsr;
    reg [31:0] bit_val;
    integer toggle_off_violations;
    integer calm_false_alarms;
    integer newcat_fwd_fires;
    integer storm_false_mints;
    integer storm_bwd_fires;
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
        backpressure_alert = 1'b0;
        standby_engaged = 1'b0;
        pile_structured = 1'b0;
        cusum_k_up = 4'd3;
        cusum_k_dn = 4'd1;
        cusum_thresh = 6'd15;
        struct_thresh = 4'd6;

        toggle_off_violations = 0;
        calm_false_alarms = 0;
        newcat_fwd_fires = 0;
        storm_false_mints = 0;
        storm_bwd_fires = 0;
        checksum = 64'd0;
        lfsr = 32'h20261222;

        #2;
        rst_n = 1'b1;
        #1;

        for (tick = 0; tick < 2000; tick = tick + 1) begin
            // Galois LFSR (x^32 + x^22 + x^2 + x + 1) — identical to Python ref
            bit_val = lfsr[0];
            lfsr = lfsr >> 1;
            if (bit_val) lfsr = lfsr ^ 32'h80200003;

            if (tick < 200) begin
                // Phase 0: Toggle-OFF under extreme alerts
                toggle_enable = 1'b0;
                backpressure_alert = 1'b1;
                standby_engaged = 1'b1;
                pile_structured = 1'b1;
            end else if (tick < 600) begin
                // Phase 1: Calm regime (standby absorbs, rare isolated 1-tick bp ~3%)
                toggle_enable = 1'b1;
                backpressure_alert = ((lfsr[7:0]) < 8'd8) ? 1'b1 : 1'b0;
                standby_engaged = ((lfsr[15:8]) < 8'd90) ? 1'b1 : 1'b0;
                pile_structured = 1'b0;
            end else if (tick < 1000) begin
                // Phase 2: Sudden New-Category arrival (~75% backpressure, structured=1)
                toggle_enable = 1'b1;
                backpressure_alert = ((lfsr[7:0]) < 8'd192) ? 1'b1 : 1'b0;
                standby_engaged = 1'b1;
                pile_structured = 1'b1;
            end else if (tick < 1300) begin
                // Phase 3: Recovery / new pen open (0% backpressure)
                toggle_enable = 1'b1;
                backpressure_alert = 1'b0;
                standby_engaged = ((lfsr[15:8]) < 8'd50) ? 1'b1 : 1'b0;
                pile_structured = 1'b0;
            end else if (tick < 1700) begin
                // Phase 4: Adversarial white-noise storm (~75% bp, structured=0)
                toggle_enable = 1'b1;
                backpressure_alert = ((lfsr[7:0]) < 8'd192) ? 1'b1 : 1'b0;
                standby_engaged = 1'b1;
                pile_structured = 1'b0;
            end else begin
                // Phase 5: Recovery to calm
                toggle_enable = 1'b1;
                backpressure_alert = 1'b0;
                standby_engaged = 1'b0;
                pile_structured = 1'b0;
            end

            step_clk;

            if (tick < 200) begin
                if (shock_alarm || fwd_prep_new_category || bwd_brake_throttle || triage_state != 2'b00 || cusum_acc != 6'd0)
                    toggle_off_violations = toggle_off_violations + 1;
            end else if (tick < 600) begin
                if (shock_alarm) calm_false_alarms = calm_false_alarms + 1;
            end else if (tick < 1000) begin
                if (fwd_prep_new_category) newcat_fwd_fires = newcat_fwd_fires + 1;
            end else if (tick >= 1300 && tick < 1700) begin
                if (fwd_prep_new_category) storm_false_mints = storm_false_mints + 1;
                if (bwd_brake_throttle) storm_bwd_fires = storm_bwd_fires + 1;
            end

            checksum = checksum + ({58'd0, cusum_acc} * 64'd31) + ({60'd0, struct_score} * 64'd7)
                     + ({62'd0, triage_state} * 64'd3) + {63'd0, fwd_prep_new_category} + ({63'd0, bwd_brake_throttle} << 1);
        end

        $display("VERILOG_CUSUM_SUMMARY ticks=2000 toggle_off_viol=%0d calm_fa=%0d newcat_fwd=%0d storm_false_mints=%0d storm_bwd=%0d checksum=%0d",
                 toggle_off_violations, calm_false_alarms, newcat_fwd_fires, storm_false_mints, storm_bwd_fires, checksum);
        $finish;
    end
endmodule
