// =============================================================================
// tb_flea_dicke_capture_trap.v — 2,400-tick multi-regime RTL testbench
// Verifies Toggle-OFF=0, DC offset cancellation, opposite-polarity (7,6) lock,
// transient (8,5) chatter immunity (0 drops), sustained (8,5) natural hysteresis
// drop/evict -> armed vacuum, and re-capture of the next (7',6') token.
// =============================================================================
`timescale 1ns/1ps

module tb_flea_dicke_capture_trap;
    reg        clk;
    reg        rst_n;
    reg        toggle_enable;
    reg        chute_8_ok;
    reg        chute_5_ok;
    reg  [3:0] slot7_val;
    reg  [3:0] slot6_val;
    reg        chop_phase;
    reg  [5:0] h_lock;
    reg  [5:0] h_break;
    reg  [3:0] break_kick;

    wire [6:0] dicke_acc;
    wire       gate_locked;
    wire       suck_capture;
    wire       drop_evict;
    wire       triangle_funnel_en;
    wire [1:0] trap_state;

    flea_dicke_capture_trap dut (
        .clk(clk),
        .rst_n(rst_n),
        .toggle_enable(toggle_enable),
        .chute_8_ok(chute_8_ok),
        .chute_5_ok(chute_5_ok),
        .slot7_val(slot7_val),
        .slot6_val(slot6_val),
        .chop_phase(chop_phase),
        .h_lock(h_lock),
        .h_break(h_break),
        .break_kick(break_kick),
        .dicke_acc(dicke_acc),
        .gate_locked(gate_locked),
        .suck_capture(suck_capture),
        .drop_evict(drop_evict),
        .triangle_funnel_en(triangle_funnel_en),
        .trap_state(trap_state)
    );

    integer tick;
    reg [31:0] lfsr;
    reg [31:0] lfsr_bit;
    integer toggle_off_viol;
    integer dc_false_locks;
    integer chatter_drops;
    integer total_captures;
    integer total_evicts;
    integer re_capture_locked_ticks;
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
        chute_8_ok = 1'b1;
        chute_5_ok = 1'b1;
        slot7_val = 4'd8;
        slot6_val = 4'd8;
        chop_phase = 1'b0;
        h_lock = 6'd24;
        h_break = 6'd8;
        break_kick = 4'd6;

        toggle_off_viol = 0;
        dc_false_locks = 0;
        chatter_drops = 0;
        total_captures = 0;
        total_evicts = 0;
        re_capture_locked_ticks = 0;
        checksum = 64'd0;
        lfsr = 32'h19461222;

        #2;
        rst_n = 1'b1;
        #1;

        for (tick = 0; tick < 2400; tick = tick + 1) begin
            lfsr_bit = lfsr[0];
            lfsr = lfsr >> 1;
            if (lfsr_bit) lfsr = lfsr ^ 32'h80200003;

            // Balanced alternating Dicke chop phase in RTL vector
            chop_phase = tick[0];

            if (tick < 200) begin
                // Phase 0: Toggle-OFF under strong target dipole
                toggle_enable = 1'b0;
                chute_8_ok = 1'b1;
                chute_5_ok = 1'b1;
                slot7_val = chop_phase ? 4'd3 : 4'd13;
                slot6_val = chop_phase ? 4'd13 : 4'd3;
            end else if (tick < 700) begin
                // Phase 1: Heavy static DC offset (+4) + common-mode drift, ZERO target signal
                toggle_enable = 1'b1;
                chute_8_ok = 1'b1;
                chute_5_ok = 1'b1;
                // Both move with common-mode lfsr[1:0], plus static +4 offset on slot7
                slot7_val = 4'd9 + {2'b00, lfsr[1:0]};
                slot6_val = 4'd5 + {2'b00, lfsr[1:0]};
            end else if (tick < 1200) begin
                // Phase 2: Real opposite-polarity (7,6) dipole w.r.t. target T (with +2 DC bias!)
                toggle_enable = 1'b1;
                chute_8_ok = 1'b1;
                chute_5_ok = 1'b1;
                slot7_val = chop_phase ? 4'd6 : 4'd12;
                slot6_val = chop_phase ? 4'd10 : 4'd4;
            end else if (tick < 1600) begin
                // Phase 3: Transient noisy chatter on outer rails (8,5) while target holds
                // Isolated 1-tick glitches every ~8 ticks must NOT drop the Dicke latch!
                toggle_enable = 1'b1;
                chute_8_ok = ((tick % 9) == 0) ? 1'b0 : 1'b1;
                chute_5_ok = ((tick % 13) == 0) ? 1'b0 : 1'b1;
                slot7_val = chop_phase ? 4'd6 : 4'd12;
                slot6_val = chop_phase ? 4'd10 : 4'd4;
            end else if (tick < 2000) begin
                // Phase 4: Sustained outer (8,5) break (16 ticks) -> natural hysteresis evict,
                // then calm empty armed-vacuum pocket (zero signal) waiting for next (7',6')
                toggle_enable = 1'b1;
                if (tick < 1630) begin
                    chute_8_ok = 1'b0;
                    chute_5_ok = 1'b0;
                    slot7_val = 4'd8;
                    slot6_val = 4'd8;
                end else begin
                    chute_8_ok = 1'b1;
                    chute_5_ok = 1'b1;
                    slot7_val = 4'd10; // static +4 DC bias in empty vacuum must not false-lock
                    slot6_val = 4'd6;
                end
            end else begin
                // Phase 5: New (7',6') opposite-polarity token rolls by -> SUCKED straight into gate!
                toggle_enable = 1'b1;
                chute_8_ok = 1'b1;
                chute_5_ok = 1'b1;
                slot7_val = chop_phase ? 4'd5 : 4'd13;
                slot6_val = chop_phase ? 4'd11 : 4'd3;
            end

            #1; // settle combinational pre-edge signals (suck_capture / drop_evict)
            if (tick >= 200) begin
                if (suck_capture) total_captures = total_captures + 1;
                if (drop_evict) begin
                    total_evicts = total_evicts + 1;
                    if (tick >= 1200 && tick < 1600) chatter_drops = chatter_drops + 1;
                end
            end

            step_clk;

            if (tick < 200) begin
                if (gate_locked || triangle_funnel_en || trap_state != 2'b00 || dicke_acc != 7'd0)
                    toggle_off_viol = toggle_off_viol + 1;
            end else if (tick < 700) begin
                if (gate_locked) dc_false_locks = dc_false_locks + 1;
            end else if (tick >= 2000) begin
                if (gate_locked) re_capture_locked_ticks = re_capture_locked_ticks + 1;
            end

            checksum = checksum + ({57'd0, dicke_acc} * 64'd29) + ({62'd0, trap_state} * 64'd5)
                     + {63'd0, gate_locked} + ({63'd0, triangle_funnel_en} << 1);
        end

        $display("VERILOG_DICKE_SUMMARY ticks=2400 toggle_off_viol=%0d dc_false_locks=%0d chatter_drops=%0d captures=%0d evicts=%0d recapture_locked=%0d checksum=%0d",
                 toggle_off_viol, dc_false_locks, chatter_drops, total_captures, total_evicts, re_capture_locked_ticks, checksum);
        $finish;
    end
endmodule
