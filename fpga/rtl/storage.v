module storage(

    input            rst,
    input  [7:0]  dataIn,
    input         sample,
    input            clk,
    output [7:0] dataOut
    
    );
    
    reg [7:0]  dataReg  = 8'b00000000;
    reg [7:0] dataNext  = 8'b00000000;
    
    assign dataOut = dataReg;
    
    always @(posedge clk or posedge rst) begin
    
        if(rst == 1) begin
        
            dataReg  <= 0;
        
        end
        
        else begin
        
            dataReg  <=  dataNext;
            
        end
    
    end
    
    always @* begin
    
        if (sample == 1) begin
        
            dataNext <= dataIn;
        
        end
        
        else begin
        
            dataNext <= dataReg;
            
        end
    
    end
    
endmodule