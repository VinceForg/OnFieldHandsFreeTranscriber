// Self-checking testbench: fake 16 kHz ramp -> packetizer -> your transmitter ->
// UART decoder in the testbench -> checks sync bytes, counter and every sample
// of the first 3 packets. Prints PASS or FAIL.
// Vivado: add baudrate.v, audio_packetizer.v, your transmitter, this file;
// set tb_audio_uart as simulation top; Run All (~10 ms simulated).
`timescale 1ns/1ps
module tb_audio_uart;
    // 2.0 MHz clock
    reg clk = 1'b0;
    always #250 clk = ~clk;                 // 2.0 MHz

    // Fake decimator: one sample every 150 clocks (2.0 MHz / 125 = 16 kHz), ramp values
    reg [15:0] sample       = 16'd0;
    reg        sample_valid = 1'b0;
    integer    div          = 0;
    always @(posedge clk) begin
        sample_valid <= 1'b0;
        if (div == 124) begin                   // 2.0 MHz / 125 = 16 kHz
            div          <= 0;
            sample       <= sample + 16'd1234;   // k-th sample (from 0) = (k+1)*1234 mod 65536
            sample_valid <= 1'b1;
        end else
            div <= div + 1;
    end

    // DUT: same wiring as top_audio_uart
    wire       txclk_en, tx_busy, tx_start_n, tx;
    wire [7:0] tx_data;
    baudrate #(.CLK_HZ(2_000_000), .BAUD(500_000)) u_baud (.clk(clk), .Txclk_en(txclk_en));
    audioPacketizer u_pkt (.clk(clk), .sample(sample), .sample_valid(sample_valid),
                            .tx_busy(tx_busy), .tx_data(tx_data), .tx_start_n(tx_start_n));
    transmitter u_tx (.data_in(tx_data), .Tx_en(tx_start_n), .clk_2_4m(clk), .clken(txclk_en),
                      .Tx(tx), .Tx_busy(tx_busy));

    // UART decoder (what the PC's FTDI chip does)
    parameter real BIT_NS = 2000.0;        // 1 / 500 000 baud
    reg [7:0] rx_bytes [0:299];
    integer   n_rx = 0;
    integer   framing_errors = 0;
    reg [7:0] b;
    integer   i;
    initial begin
        forever begin
            @(negedge tx);                // start bit
            #(BIT_NS * 1.5);              // middle of data bit 0
            for (i = 0; i < 8; i = i + 1) begin
                b[i] = tx;
                #(BIT_NS);
            end
            if (tx !== 1'b1) framing_errors = framing_errors + 1;   // middle of stop bit
            rx_bytes[n_rx] = b;
            n_rx = n_rx + 1;
        end
    end

    // Checker
    integer    p, k, errors;
    reg [15:0] exp_s, got_s;
    initial begin
        errors = 0;
        wait (n_rx >= 3 * 67);
        for (p = 0; p < 3; p = p + 1) begin
            if (rx_bytes[p*67] !== 8'hA5 || rx_bytes[p*67+1] !== 8'h5A) begin
                errors = errors + 1;
                $display("packet %0d: bad sync %h %h", p, rx_bytes[p*67], rx_bytes[p*67+1]);
            end
            if (rx_bytes[p*67+2] !== (p & 255)) begin
                errors = errors + 1;
                $display("packet %0d: counter %0d, expected %0d", p, rx_bytes[p*67+2], p);
            end
            for (k = 0; k < 32; k = k + 1) begin
                exp_s = (p*32 + k + 1) * 1234;
                got_s = {rx_bytes[p*67+4+2*k], rx_bytes[p*67+3+2*k]};
                if (got_s !== exp_s) begin
                    errors = errors + 1;
                    $display("packet %0d sample %0d: got %h expected %h", p, k, got_s, exp_s);
                end
            end
        end
        if (errors == 0 && framing_errors == 0)
            $display("PASS: 3 packets (201 bytes) decoded correctly");
        else
            $display("FAIL: %0d data errors, %0d framing errors", errors, framing_errors);
        $finish;
    end

    initial begin
        #20_000_000;
        $display("FAIL: timeout, only %0d bytes received", n_rx);
        $finish;
    end
endmodule
