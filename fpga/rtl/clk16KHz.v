module clk16KHz(

    input       clk,
    input       rst,
    output clk16KHz

    );

    reg [11:0]  countReg;
    reg [11:0] countNext;
    
    reg           clkOut;
    reg          clkNext;
    
    assign clk16KHz = clkOut;

    always @(posedge clk or posedge rst) begin
    
        if(rst == 1) begin
        
            countReg <= 0;
            clkOut   <= 0;
            
        end
        
        else begin
        
            countReg <= countNext;
            clkOut   <=   clkNext;
        
        end
        
    end
    
    always @* begin
    
        if(countReg >= 12'b110000110101) begin
        
            countNext <=       0;
            clkNext   <= ~clkOut; 
        
        end
        
        else begin
        
            countNext <= countReg + 1;
            clkNext   <=       clkOut;
            
        end
    
    end

endmodule