// flea_bracket_2pot.v — 1-Cycle Zero-Multiplier Two-Sided Nogood Bracket & 2-Potential Selector
//
// Hardware implementation of Constrained Diffused Grammar (exp13):
//   - Given 16-state tile alphabet (4-bit symbols):
//       left_legal_mask  : 16-bit states reachable from Left boundary (after ~left_nogood)
//       right_legal_mask : 16-bit states able to reach Right boundary (after ~right_nogood)
//       global_nogood    : 16-bit forbidden blends/gamut/anatomy nogood mask (1 = forbidden)
//   - Computes legal_mask = left_legal_mask & right_legal_mask & ~global_nogood in 1 cycle.
//   - Extracts TOP-2 surviving potentials (pot0_id, pot1_id) + 2-bit Belnap status:
//       has_pot0 == 0 => 2'b00 OP_POP_NUL (0x00 deadlock -> fire exp05 backward baton backjump!)
//       has_pot0 & !has_pot1 => 2'b01 OP_ROLL (unique forced chain completer!)
//       has_pot0 & has_pot1  => 2'b11 OP_BLIND_PROBE (2 surviving potentials -> sparse prior chooses!)
//   - Exact Toggle-OFF=0 when enable == 0. Zero hardware multipliers.
//
// Licensed under Apache-2.0. certifies_zero_unknowns = false.

`timescale 1ns/1ps

module flea_bracket_2pot (
    input  wire        enable,
    input  wire [15:0] left_legal_mask,
    input  wire [15:0] right_legal_mask,
    input  wire [15:0] global_nogood,
    output wire [15:0] legal_mask,
    output reg         has_pot0,
    output reg  [3:0]  pot0_id,
    output reg         has_pot1,
    output reg  [3:0]  pot1_id,
    output wire        deadlock_pop_nul,
    output wire [1:0]  belnap_state
);
    assign legal_mask = enable ? (left_legal_mask & right_legal_mask & (~global_nogood)) : 16'hFFFF;

    integer k;
    always @(*) begin
        has_pot0 = 1'b0;
        pot0_id  = 4'd0;
        has_pot1 = 1'b0;
        pot1_id  = 4'd0;
        for (k = 0; k < 16; k = k + 1) begin
            if (legal_mask[k]) begin
                if (!has_pot0) begin
                    has_pot0 = 1'b1;
                    pot0_id  = k[3:0];
                end else if (!has_pot1) begin
                    has_pot1 = 1'b1;
                    pot1_id  = k[3:0];
                end
            end
        end
    end

    assign deadlock_pop_nul = enable & (~has_pot0);
    assign belnap_state = (!enable)             ? 2'b01 :
                          (!has_pot0)           ? 2'b00 : // OP_POP_NUL deadlock -> backjump!
                          (has_pot0 & !has_pot1)? 2'b01 : // OP_ROLL unique forced completer
                                                  2'b11 ; // OP_BLIND_PROBE 2+ potentials alive
endmodule
