`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 12/02/2026 01:46:20 PM
// Design Name: 
// Module Name: led
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module led(
    input  [7:0]  total,
    input           clk,
    input           rst,
    output [15:0]   led
    );
    
    reg [7:0]    peakReg =           8'b00000000;
    reg [7:0]   peakNext =           8'b00000000;
    reg [16:0]  countReg = 17'b00000000000000000;
    reg [16:0] countNext = 17'b00000000000000000;
    
    assign led[0]  = peakReg >= 64  ? 1 : 0;
    assign led[1]  = peakReg >= 68  ? 1 : 0;
    assign led[2]  = peakReg >= 72  ? 1 : 0;
    assign led[3]  = peakReg >= 76  ? 1 : 0;
    assign led[4]  = peakReg >= 80  ? 1 : 0;
    assign led[5]  = peakReg >= 84  ? 1 : 0;
    assign led[6]  = peakReg >= 88  ? 1 : 0;
    assign led[7]  = peakReg >= 92  ? 1 : 0;
    assign led[8]  = peakReg >= 96  ? 1 : 0;
    assign led[9]  = peakReg >= 100 ? 1 : 0;
    assign led[10] = peakReg >= 104 ? 1 : 0;
    assign led[11] = peakReg >= 108 ? 1 : 0;
    assign led[12] = peakReg >= 112 ? 1 : 0;
    assign led[13] = peakReg >= 116 ? 1 : 0;
    assign led[14] = peakReg >= 120 ? 1 : 0;
    assign led[15] = peakReg >= 124 ? 1 : 0;
    
    always @(posedge clk or posedge rst) begin
    
        if(rst == 1) begin
        
            peakReg  <= 0;
            countReg <= 0;
        
        end  
        
        else begin
        
            peakReg  <=  peakNext;
            countReg <= countNext;
            
        end  
    
    end
    
    always @* begin
    
        if((total > peakReg) || (countReg == 0)) begin
        
            peakNext  <=                  total;
            countNext <=  17'b11101010011000000;
            
        end
        
        else begin
        
           peakNext  <=      peakReg;
           countNext <= countReg - 1; 
            
        end
    
    end

endmodule