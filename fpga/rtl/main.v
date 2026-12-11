module top(
    
    input              clk,
    input             btnC,
    input          micData,
    output        micLRSel,
    output          micClk,
    output [15:0]      led,
    output            RsTx
    
    );
    
    wire        MHz2_4;
    
    wire [7:0] dataMic;
    wire [7:0] dataSto;
    
    wire        sample;
    
    wire        txClk;
    wire        txBusy;
    wire        txStart;
    wire [7:0]  txData;
    
    
    wire signed [15:0] pcm;
    wire               pcmValid;
    
    
    clk2_4MHz u1 (
    
        .clk(clk),
        .rst(btnC),
        .clk2_4MHz(MHz2_4)
    
    );
    
    mic u2 (
    
        .clk(MHz2_4),
        .micData(micData),
        .micLRSel(micLRSel),
        .rst(btnC),
        .micClk(micClk),
        .total(dataMic),
        .sample(sample)
    
    );
    
    storage u5 (
    
        .dataIn(dataMic),
        .dataOut(dataSto),
        .rst(btnC),
        .sample(sample),
        .clk(MHz2_4)
        
        );
    
    led u3 (
    
        .clk(MHz2_4),
        .led(led),
        .total(dataSto),
        .rst(btnC)
    
    );
    
    transmitter u6 (
        .data_in  (txData),
        .Tx_en    (txStart),        // active low
        .clk_2_4m (MHz2_4),
        .clken    (txClk),
        .Tx       (RsTx),
        .Tx_busy  (txBusy)
    );
    
    baudrate u7 (
        .clk(MHz2_4),
        .Txclk_en(txClk)
    );
    
    audioPacketizer u8 (
        .clk          (MHz2_4),
        .sample       (pcm),
        .sample_valid (pcmValid),
        .tx_busy      (txBusy),
        .tx_data      (txData),
        .tx_start_n   (txStart)
    );
    
    pdmCic u9 (
    
        .clk(MHz2_4),
        .rst(btnC),
        .pdm(micData),
        .pcm(pcm),
        .valid(pcmValid)    
    
    );
    
endmodule