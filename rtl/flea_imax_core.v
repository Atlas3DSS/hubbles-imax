// flea_imax_core.v — Miniature Flea IMAX Synthesizable Verilog-2001 RTL
//
// Bit-exact Verilog-2001 counterpart of rtl/flea_imax_core.h:
//   - flea_hadamard16_downcast : 1-cycle zero-multiplier 16-ch Hadamard matched filter (XOR + add/sub)
//   - flea_belnap_visor        : 2-bit Belnap opcode + 1-bit Yamauchi polarity + Toggle-OFF=0 bypass
//   - flea_imax_core           : 16-slot L1 ring + L2 eviction + {1,3,5,12} Golomb planks + Delta=2 bypass
//   - flea_imax_top            : complete single-tile wrapper for simulation & Yosys synthesis
//
// Licensed under Apache-2.0. certifies_zero_unknowns = false.

`timescale 1ns/1ps

module flea_hadamard16_downcast (
    input  wire [127:0] s_jungle_flat, // 16 x signed 8-bit S_jungle coordinates
    input  wire [3:0]   slot_sel,      // 0..15 Hadamard row index
    output reg  signed [11:0] dot_out, // exact range [-2048, +2032], zero multipliers
    output wire         is_flagged     // 1-bit sign threshold (> 0)
);
    integer j;
    reg [3:0] masked;
    reg       neg_sign;
    reg signed [7:0] val;

    always @(*) begin
        dot_out = 12'sd0;
        for (j = 0; j < 16; j = j + 1) begin
            val      = $signed(s_jungle_flat[j*8 +: 8]);
            masked   = slot_sel & j[3:0];
            neg_sign = ^masked; // XOR parity == popcount(slot & j) mod 2
            if (neg_sign)
                dot_out = dot_out - $signed({{4{val[7]}}, val});
            else
                dot_out = dot_out + $signed({{4{val[7]}}, val});
        end
    end

    assign is_flagged = (dot_out > 12'sd0);
endmodule

module flea_belnap_visor (
    input  wire       enable,          // 0 => exact Toggle-OFF=0 bypass
    input  wire       in_known,
    input  wire       hits_nogood_l1,
    input  wire       hits_nogood_l2,
    input  wire       polarity_inv,    // 0: Target Sprinter, 1: Inverted Frontier Hunter
    output reg  [1:0] opcode,          // 00=POP_NUL, 01=ROLL, 10=BOUNCE, 11=BLIND_PROBE
    output reg        skip_forward_pass,
    output reg        seek_frontier
);
    wire hits_ng = hits_nogood_l1 | hits_nogood_l2;

    always @(*) begin
        if (!enable) begin
            opcode            = 2'b01; // OP_ROLL
            skip_forward_pass = 1'b0;
            seek_frontier     = 1'b0;
        end else begin
            case ({in_known, hits_ng})
                2'b10: opcode = 2'b01; // OP_ROLL
                2'b01: opcode = 2'b10; // OP_BOUNCE
                2'b11: opcode = 2'b00; // OP_POP_NUL
                2'b00: opcode = 2'b11; // OP_BLIND_PROBE
            endcase
            if (!polarity_inv) begin
                skip_forward_pass = (opcode == 2'b10) || (opcode == 2'b00);
                seek_frontier     = 1'b0;
            end else begin
                skip_forward_pass = (opcode == 2'b01) || (opcode == 2'b10);
                seek_frontier     = (opcode == 2'b11) || (opcode == 2'b00);
            end
        end
    end
endmodule

module flea_imax_core (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        enable,
    input  wire        write_l1_en,
    input  wire [15:0] write_l1_tag,
    input  wire        plank_in_valid,
    input  wire [15:0] plank_in_tag,
    input  wire        adj_nogood_hit,
    input  wire        lead_dead_pop,
    input  wire [15:0] lead_dead_tag,
    output wire        tap1_valid,
    output wire        tap3_valid,
    output wire        tap5_valid,
    output wire        tap12_valid,
    output wire [15:0] tap1_tag,
    output wire [15:0] tap3_tag,
    output wire [15:0] tap5_tag,
    output wire [15:0] tap12_tag,
    output wire        seam_plank_cast,
    output wire        cf_deliver_valid,
    output wire [15:0] cf_deliver_tag,
    output wire        evict_valid,
    output wire [15:0] evict_tag
);
    reg [15:0] l1_tag [0:15];
    reg [15:0] l1_valid_mask;
    reg [3:0]  ring_ptr;

    reg [15:0] plank_sr_tag [0:11];
    reg [11:0] plank_sr_valid;
    reg        seam_plank_cast_r;

    reg        cf_sync_valid;
    reg [15:0] cf_sync_tag;
    reg        cf_deliver_valid_r;
    reg [15:0] cf_deliver_tag_r;

    reg        evict_valid_r;
    reg [15:0] evict_tag_r;

    integer i;
    reg dup_hit;

    always @(*) begin
        dup_hit = 1'b0;
        for (i = 0; i < 16; i = i + 1) begin
            if (l1_valid_mask[i] && (l1_tag[i] == write_l1_tag))
                dup_hit = 1'b1;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            l1_valid_mask      <= 16'd0;
            ring_ptr           <= 4'd0;
            evict_valid_r      <= 1'b0;
            evict_tag_r        <= 16'd0;
            plank_sr_valid     <= 12'd0;
            seam_plank_cast_r  <= 1'b0;
            cf_sync_valid      <= 1'b0;
            cf_sync_tag        <= 16'd0;
            cf_deliver_valid_r <= 1'b0;
            cf_deliver_tag_r   <= 16'd0;
            for (i = 0; i < 16; i = i + 1) l1_tag[i] <= 16'd0;
            for (i = 0; i < 12; i = i + 1) plank_sr_tag[i] <= 16'd0;
        end else if (enable) begin
            // 1) L1 16-slot ring write + L2 eviction
            evict_valid_r <= 1'b0;
            evict_tag_r   <= 16'd0;
            if (write_l1_en && !dup_hit) begin
                if (l1_valid_mask[ring_ptr]) begin
                    evict_valid_r <= 1'b1;
                    evict_tag_r   <= l1_tag[ring_ptr];
                end
                l1_tag[ring_ptr]        <= write_l1_tag;
                l1_valid_mask[ring_ptr] <= 1'b1;
                ring_ptr                <= ring_ptr + 4'd1;
            end

            // 2) {1, 3, 5, 12} Golomb shift register + Step+1 SeamPlank cast
            for (i = 11; i > 0; i = i - 1)
                plank_sr_tag[i] <= plank_sr_tag[i - 1];
            plank_sr_tag[0]    <= plank_in_valid ? plank_in_tag : 16'd0;
            plank_sr_valid     <= {plank_sr_valid[10:0], plank_in_valid};
            seam_plank_cast_r  <= plank_sr_valid[0] & adj_nogood_hit;

            // 3) Delta=2 Counter-flow backward baton (1-cycle sync latch)
            cf_deliver_valid_r <= cf_sync_valid;
            cf_deliver_tag_r   <= cf_sync_tag;
            cf_sync_valid      <= lead_dead_pop;
            cf_sync_tag        <= lead_dead_pop ? lead_dead_tag : 16'd0;
        end
    end

    assign tap1_valid       = enable & plank_sr_valid[0];
    assign tap3_valid       = enable & plank_sr_valid[2];
    assign tap5_valid       = enable & plank_sr_valid[4];
    assign tap12_valid      = enable & plank_sr_valid[11];
    assign tap1_tag         = enable ? plank_sr_tag[0]  : 16'd0;
    assign tap3_tag         = enable ? plank_sr_tag[2]  : 16'd0;
    assign tap5_tag         = enable ? plank_sr_tag[4]  : 16'd0;
    assign tap12_tag        = enable ? plank_sr_tag[11] : 16'd0;
    assign seam_plank_cast  = enable & seam_plank_cast_r;
    assign cf_deliver_valid = enable & cf_deliver_valid_r;
    assign cf_deliver_tag   = enable ? cf_deliver_tag_r : 16'd0;
    assign evict_valid      = enable & evict_valid_r;
    assign evict_tag        = enable ? evict_tag_r      : 16'd0;
endmodule

module flea_imax_top (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         enable,
    input  wire [127:0] s_jungle_flat,
    input  wire [3:0]   slot_sel,
    input  wire         in_known,
    input  wire         hits_nogood_l2,
    input  wire         polarity_inv,
    input  wire         write_l1_en,
    input  wire [15:0]  write_l1_tag,
    input  wire         plank_in_valid,
    input  wire [15:0]  plank_in_tag,
    input  wire         adj_nogood_hit,
    input  wire         lead_dead_pop,
    input  wire [15:0]  lead_dead_tag,
    output wire signed [11:0] dot_out,
    output wire         l1_hit_flagged,
    output wire [1:0]   visor_opcode,
    output wire         skip_forward_pass,
    output wire         seek_frontier,
    output wire         tap1_valid,
    output wire         tap3_valid,
    output wire         tap5_valid,
    output wire         tap12_valid,
    output wire [15:0]  tap1_tag,
    output wire [15:0]  tap3_tag,
    output wire [15:0]  tap5_tag,
    output wire [15:0]  tap12_tag,
    output wire         seam_plank_cast,
    output wire         cf_deliver_valid,
    output wire [15:0]  cf_deliver_tag,
    output wire         evict_valid,
    output wire [15:0]  evict_tag
);
    flea_hadamard16_downcast u_h16 (
        .s_jungle_flat(s_jungle_flat),
        .slot_sel(slot_sel),
        .dot_out(dot_out),
        .is_flagged(l1_hit_flagged)
    );

    flea_belnap_visor u_visor (
        .enable(enable),
        .in_known(in_known),
        .hits_nogood_l1(l1_hit_flagged),
        .hits_nogood_l2(hits_nogood_l2),
        .polarity_inv(polarity_inv),
        .opcode(visor_opcode),
        .skip_forward_pass(skip_forward_pass),
        .seek_frontier(seek_frontier)
    );

    flea_imax_core u_core (
        .clk(clk),
        .rst_n(rst_n),
        .enable(enable),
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
endmodule
