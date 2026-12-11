// Module: audio_packetizer
// Collects 16 kHz samples into packets and feeds them to the UART transmitter
// one byte at a time, in the format computer/tools/fpga_uart_capture.py expects:
//
//     0xA5 0x5A <counter> <32 samples, int16, low byte first>   = 67 bytes
//
// Ping-pong buffer: while bank A (32 samples) is being sent, bank B fills.
// Filling one bank takes 2 ms; sending a packet takes ~1.1-1.3 ms at
// 600 kbaud, so the sender always finishes before the next bank is full.
//
// Handshake with the transmitter module:
//   tx_start_n -> Tx_en   (ACTIVE LOW: held high, pulsed low for 1 clock per byte)
//   tx_data    -> data_in (valid in the same clock as the low pulse)
//   Tx_busy    -> tx_busy
module audioPacketizer (
    input  wire        clk,            // same clock as baudrate + transmitter (clk_2_4m)
    input  wire [15:0] sample,         // signed 16-bit PCM from your decimator
    input  wire        sample_valid,   // 1-clock strobe per sample (16 kHz), same clock domain
    input  wire        tx_busy,
    output reg  [7:0]  tx_data    = 8'h00,
    output reg         tx_start_n = 1'b1
);
    localparam integer N         = 32;                // samples per packet
    localparam integer LAST_BYTE = 3 + 2 * N - 1;     // 66

    // ---------------- write side: two banks of 32 samples ----------------
    reg [15:0] buffer [0:2*N-1];
    reg        wr_bank  = 1'b0;
    reg [4:0]  wr_idx   = 5'd0;
    reg        filled_t = 1'b0;    // toggles each time a bank becomes full

    always @(posedge clk) begin
        if (sample_valid) begin
            buffer[{wr_bank, wr_idx}] <= sample;
            wr_idx <= wr_idx + 5'd1;
            if (wr_idx == N - 1) begin
                wr_bank  <= ~wr_bank;
                filled_t <= ~filled_t;
            end
        end
    end

    // ---------------- read side: send header + 64 payload bytes ----------
    localparam [1:0] S_IDLE      = 2'd0,
                     S_LOAD      = 2'd1,
                     S_WAIT_BUSY = 2'd2,
                     S_WAIT_DONE = 2'd3;

    reg [1:0] state    = S_IDLE;
    reg       sent_t   = 1'b0;     // toggles each time a packet is sent; also = bank to send
    reg [6:0] byte_idx = 7'd0;     // 0..66
    reg [7:0] counter  = 8'd0;

    wire [6:0]  payload_idx = byte_idx - 7'd3;                    // 0..63 during payload
    wire [15:0] cur_sample  = buffer[{sent_t, payload_idx[5:1]}];
    reg  [7:0]  next_byte;

    always @(*) begin
        case (byte_idx)
            7'd0:    next_byte = 8'hA5;
            7'd1:    next_byte = 8'h5A;
            7'd2:    next_byte = counter;
            default: next_byte = payload_idx[0] ? cur_sample[15:8] : cur_sample[7:0];
        endcase
    end

    always @(posedge clk) begin
        tx_start_n <= 1'b1;                       // default: no start pulse
        case (state)
            S_IDLE:
                if (filled_t != sent_t) begin     // a full bank is waiting
                    byte_idx <= 7'd0;
                    state    <= S_LOAD;
                end
            S_LOAD:
                if (!tx_busy) begin
                    tx_data    <= next_byte;
                    tx_start_n <= 1'b0;           // 1-clock start pulse
                    state      <= S_WAIT_BUSY;
                end
            S_WAIT_BUSY:                          // transmitter accepts the byte
                if (tx_busy) state <= S_WAIT_DONE;
            S_WAIT_DONE:                          // transmitter finished the byte
                if (!tx_busy) begin
                    if (byte_idx == LAST_BYTE) begin
                        sent_t  <= ~sent_t;
                        counter <= counter + 8'd1;
                        state   <= S_IDLE;
                    end else begin
                        byte_idx <= byte_idx + 7'd1;
                        state    <= S_LOAD;
                    end
                end
        endcase
    end
endmodule
