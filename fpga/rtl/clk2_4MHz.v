module clk2_4MHz(
    
    input        clk,           //100MHZ 
    input        rst,
    output clk2_4MHz //Regulated Clk
    
    );
    
    reg [4:0] cntReg    = 5'b00000;
    reg [4:0] cntNext   = 5'b00000;
    reg       pulseNext =     1'b0;
    reg       pulseReg  =     1'b0;
    
    assign clk2_4MHz    = pulseReg;
    
    always @(posedge clk or posedge rst) begin
        
        if(rst == 1) begin
           
            cntReg   <= 0;
            pulseReg <= 0;
        
        end
        
        else begin
           
            cntReg   <=   cntNext;
            pulseReg <= pulseNext;
            
        end
            
    end
    
    always @* begin
    
        if(cntReg == 5'b11000) begin //Divide by 25
            
            cntNext   <=  5'b00000;
            pulseNext <= ~pulseReg;
            
        end
        
        else begin
        
            cntNext   <= cntReg + 1;
            pulseNext <=   pulseReg;
            
        end
            
    end
    
endmodule