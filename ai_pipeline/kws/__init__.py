"""Keyword-spotting neural-net pipeline targeting an FPGA (Nexys 4, Artix-7 100T).

Data -> features (hardware-defined) -> float training -> BN folding -> QAT int8
-> integer export (.mem/.coe/.vh) -> bit-exact golden model -> RTL test vectors.
"""
