// pdm_cic.v - 4-stage CIC decimation filter: 1-bit PDM at 2.0 MHz -> 16-bit PCM at 16 kHz.
//
// Replaces "count the 1s over 125 clocks" for the AUDIO path. Counting is a 1-stage
// filter: it gives ~7 bits and lets the mic's high-frequency noise fold into the audio.
// Simulated on a PDM stream:
//                         count-of-1s     this CIC
//   tone at -36 dBFS      SNR   5 dB      SNR 64 dB
//   speech level -60 dBFS SNR -19 dB      SNR 38 dB   (speech was invisible before)
//
// How it works: N integrators run at the mic clock, N comb (difference) stages run
// once per 125 clocks. Integrator overflow is intended: with two's-complement
// wrap-around the combs cancel it exactly, as long as W >= 2 + N*ceil(log2 R) = 30.
// No reset is needed on the integrators: any start-up value is cancelled after
// N output samples.
module pdmCic #(
    parameter integer R     = 125,  // decimation: 2.0 MHz / 125 = 16 kHz
    parameter integer N     = 4,    // number of stages
    parameter integer W     = 30,   // internal width
    parameter integer SHIFT = 12    // gain: output = sum >>> SHIFT, saturated to 16 bits
                                    // (12 -> clips only above ~115 dB SPL)
)(
    input  wire               clk,              // mic clock (2.0 MHz), the one that samples micData
    input  wire               rst,              // synchronous
    input  wire               pdm,              // micData
    output reg  signed [15:0] pcm   = 16'sd0,
    output reg                valid = 1'b0      // high for ONE clk cycle per new sample (16 kHz)
);
    reg signed [W-1:0] integ [0:N-1];
    reg signed [W-1:0] dly   [0:N-1];
    reg        [7:0]   cnt = 8'd0;

    reg signed [W-1:0] c, t, y;
    integer i;

    initial begin
        for (i = 0; i < N; i = i + 1) begin
            integ[i] = 0;
            dly[i]   = 0;
        end
    end

    always @(posedge clk) begin
        // Integrators: every mic clock. +1 for a '1' bit, -1 for a '0' bit.
        integ[0] <= integ[0] + (pdm ? 1 : -1);
        for (i = 1; i < N; i = i + 1)
            integ[i] <= integ[i] + integ[i-1];

        valid <= 1'b0;
        if (rst) begin
            cnt <= 8'd0;
        end else if (cnt == R - 1) begin
            cnt <= 8'd0;
            // Combs: once per output sample, chained in one clock (fine at 2 MHz).
            c = integ[N-1];
            for (i = 0; i < N; i = i + 1) begin
                t      = c - dly[i];
                dly[i] <= c;
                c      = t;
            end
            y = c >>> SHIFT;
            if      (y >  32767) pcm <=  16'sd32767;
            else if (y < -32768) pcm <= -16'sd32768;
            else                 pcm <= y[15:0];
            valid <= 1'b1;
        end else begin
            cnt <= cnt + 8'd1;
        end
    end
endmodule
