import numpy as np

Q_E = 1.602176634e-19       
EPS_0 = 8.8541878128e-12    
C0 = 299792458.0            


WAVELENGTH = 1550e-9      
OMEGA = 2 * np.pi * C0 / WAVELENGTH
N_SI = 3.48              
N_CLAD = 1.444            
DN_DT_SI = 1.86e-4           
DN_DT_CLAD = 0.95e-5         


DL = 20e-9             
T_SI = 220e-9              
T_BOX = 2.0e-6               
MIN_FEATURE = 100e-9        


T_AMB = 293.15              
K_SI = 148.0                
K_CLAD = 1.38              
K_BOX = 1.38                
H_TOP = 1.0e3                


MU_E = 0.14             
V_SAT = 1.0e5              
K_B = 1.380649e-23        
M_E = 9.1093837e-31         
M_EFF_SI = 0.26 * M_E        
