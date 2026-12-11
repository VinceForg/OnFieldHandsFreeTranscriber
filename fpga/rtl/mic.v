module mic(
    
    input         micData,
    input             clk,       //2.4MHz 
    input             rst,
    output [7:0]    total,
    output         micClk,
    output         sample,
    output       micLRSel
    
    );
    
    reg [7:0] countReg  = 8'b00000000;  //Keep track of 128 cycles
    reg [7:0] countNext = 8'b00000000;
    reg [7:0] totalReg  = 8'b00000000; //Keeps running total to know noise level
    reg [7:0] totalNext = 8'b00000000;
    
    assign micClk   =      clk;
    assign micLRSel =        0;
    assign total    = totalReg;
    assign countOut = countReg;
    
    assign sample = (countReg == 124) ? 1 : 0;
    
    always @(posedge clk or posedge rst) begin
    
        if(rst == 1) begin
        
            totalReg <= 0;
            countReg <= 0;
        
        end
        
        else begin
        
            totalReg <= totalNext;
            countReg <= countNext;
        
        end
        
    end
    
    always @* begin
    
        if(countReg == 124) begin
            
            countNext <= 8'b000000000;
            totalNext <=      micData;
            
        end
        
        else begin
        
            countNext <=       countReg + 1;
            totalNext <= totalReg + micData;
                         
        end
    
    end
    
endmodule