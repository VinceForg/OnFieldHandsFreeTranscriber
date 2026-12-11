// Module: baudrate (fixed version)
// Generates a 1-cycle Tx enable pulse once per UART bit.
//
// Changes from the original:
//  - 600 000 baud instead of 115 200. 16 kHz x 16-bit audio needs ~33.5 kB/s
//    with packet headers; 115 200 baud only carries ~11.5 kB/s.
//  - 2.4 MHz / 600 000 = exactly 4 clocks per bit (0 % error). The Nexys 4's
//    FTDI chip makes 600 000 exactly too (3 MHz / 5). The original 115 200
//    gave 2.4 MHz / 115 200 = 20.83 -> truncated to 20 -> 120 000 baud,
//    4.2 % fast, which is enough to corrupt bytes.
//  - Rx part removed: 16x oversampling at 600 kbaud would need 9.6 MHz, faster
//    than this clock, and nothing receives yet.
module baudrate #(
    parameter integer CLK_HZ = 2_400_000,
    parameter integer BAUD   = 600_000
)(
    input  wire clk,
    output wire Txclk_en
);
    localparam integer TX_ACC_MAX   = CLK_HZ / BAUD;                       // = 4
    localparam integer TX_ACC_WIDTH = (TX_ACC_MAX > 1) ? $clog2(TX_ACC_MAX) : 1;

    reg [TX_ACC_WIDTH-1:0] tx_acc = 0;
    assign Txclk_en = (tx_acc == 0);

    always @(posedge clk)
        if (tx_acc == TX_ACC_MAX - 1) tx_acc <= 0;
        else                          tx_acc <= tx_acc + 1'b1;
endmodule
