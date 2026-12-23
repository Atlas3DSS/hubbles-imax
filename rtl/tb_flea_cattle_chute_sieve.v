// tb_flea_cattle_chute_sieve.v — Exhaustive 512-Case Verilog-2001 Testbench for Cattle-Chute Sieve
// Tests all 256 8-bit nogood_mask states x (enable=0 Toggle-OFF + enable=1 active) across S=0,1,2,4.
// Licensed under Apache-2.0. certifies_zero_unknowns = false.

`timescale 1ns/1ps

module tb_flea_cattle_chute_sieve;
    reg        enable;
    reg  [7:0] active_mouth_mask;
    reg  [7:0] nogood_mask;
    wire [3:0] out_valid;
    wire [2:0] out_sel0, out_sel1, out_sel2, out_sel3;
    wire       standby_engaged;
    wire       backpressure_alert;

    flea_cattle_chute_sieve dut (
        .enable(enable),
        .active_mouth_mask(active_mouth_mask),
        .nogood_mask(nogood_mask),
        .out_valid(out_valid),
        .out_sel0(out_sel0),
        .out_sel1(out_sel1),
        .out_sel2(out_sel2),
        .out_sel3(out_sel3),
        .standby_engaged(standby_engaged),
        .backpressure_alert(backpressure_alert)
    );

    integer m, ng, k, exp_cnt;
    reg [7:0] mouth;
    reg [7:0] open_m;
    reg [2:0] exp_sel [0:3];
    reg [3:0] exp_val;
    reg       exp_stby, exp_bp;
    integer   all_ok, nogood_escapes, cases_checked;
    reg [63:0] checksum;

    initial begin
        all_ok = 1;
        nogood_escapes = 0;
        cases_checked = 0;
        checksum = 64'd0;

        // 1) Toggle-OFF = 0 exact check across all 256 nogood masks
        enable = 1'b0;
        active_mouth_mask = 8'hFF;
        for (ng = 0; ng < 256; ng = ng + 1) begin
            nogood_mask = ng[7:0];
            #1;
            if (out_valid !== 4'b1111 || out_sel0 !== 3'd0 || out_sel1 !== 3'd1 ||
                out_sel2 !== 3'd2 || out_sel3 !== 3'd3 || standby_engaged !== 1'b0 ||
                backpressure_alert !== 1'b0)
                all_ok = 0;
            cases_checked = cases_checked + 1;
        end

        // 2) Exhaustive 4 mouth sizes (4, 5, 6, 8 slots -> S=0,1,2,4 standby valves) x 256 nogood masks = 1,024 cases!
        enable = 1'b1;
        for (m = 0; m < 4; m = m + 1) begin
            case (m)
                0: mouth = 8'h0F; // 4 slots (S=0)
                1: mouth = 8'h1F; // 5 slots (S=1 normally-closed standby!)
                2: mouth = 8'h3F; // 6 slots (S=2 standby)
                3: mouth = 8'hFF; // 8 slots (S=4 wide mouth)
            endcase
            active_mouth_mask = mouth;
            for (ng = 0; ng < 256; ng = ng + 1) begin
                nogood_mask = ng[7:0];
                #1;
                open_m = mouth & (~nogood_mask);
                exp_cnt = 0;
                exp_val = 4'b0000;
                exp_sel[0] = 3'd0; exp_sel[1] = 3'd1; exp_sel[2] = 3'd2; exp_sel[3] = 3'd3;
                for (k = 0; k < 8; k = k + 1) begin
                    if (open_m[k] && exp_cnt < 4) begin
                        exp_val[exp_cnt] = 1'b1;
                        exp_sel[exp_cnt] = k[2:0];
                        exp_cnt = exp_cnt + 1;
                    end
                end
                exp_stby = (exp_val[0] & exp_sel[0][2]) | (exp_val[1] & exp_sel[1][2]) |
                           (exp_val[2] & exp_sel[2][2]) | (exp_val[3] & exp_sel[3][2]);
                exp_bp   = (exp_cnt < 4);

                if (out_valid !== exp_val || out_sel0 !== exp_sel[0] || out_sel1 !== exp_sel[1] ||
                    out_sel2 !== exp_sel[2] || out_sel3 !== exp_sel[3] ||
                    standby_engaged !== exp_stby || backpressure_alert !== exp_bp)
                    all_ok = 0;

                // Hard invariant: ZERO nogood lane may EVER escape onto an active GPU prefill output!
                if ((out_valid[0] && nogood_mask[out_sel0]) ||
                    (out_valid[1] && nogood_mask[out_sel1]) ||
                    (out_valid[2] && nogood_mask[out_sel2]) ||
                    (out_valid[3] && nogood_mask[out_sel3]))
                    nogood_escapes = nogood_escapes + 1;

                checksum = checksum + {48'd0, out_valid, out_sel3, out_sel2, out_sel1, out_sel0};
                cases_checked = cases_checked + 1;
            end
        end

        $display("{");
        $display("  \"verilog_cases_checked\": %0d,", cases_checked);
        $display("  \"nogood_escapes\": %0d,", nogood_escapes);
        $display("  \"checksum_1024_active_cases\": %0d,", checksum);
        $display("  \"all_verilog_cases_exact\": %s", (all_ok && nogood_escapes == 0) ? "true" : "false");
        $display("}");
        $finish;
    end
endmodule
