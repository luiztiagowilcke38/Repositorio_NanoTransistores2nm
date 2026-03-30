import numpy as np
import matplotlib.pyplot as plt

class Variabilidade_MonteCarlo:
    def __init__(self, num_amostras=1000):
        self.num_amostras = num_amostras
        
        # Parâmetros Nominais
        self.diam_nominal = 2.0 # nm
        self.vth_nominal = 0.35 # V
        
        # Variabilidade (Sigma)
        self.sigma_diam = 0.1 # Flutuação no diâmetro (nm)
        self.sigma_vth_dop = 0.02 # Flutuação por dopantes (V)

    def simular_dist_vth(self):
        print(f"Simulando variabilidade para {self.num_amostras} transistores...")
        
        # Flutuações de fabricação
        variacoes_diam = np.random.normal(self.diam_nominal, self.sigma_diam, self.num_amostras)
        
        # Sensibilidade
        sensibilidade_vth = -0.05 # V/nm
        variacao_vth_diam = (variacoes_diam - self.diam_nominal) * sensibilidade_vth
        
        # RDF
        vth_rdf = np.random.normal(0, self.sigma_vth_dop, self.num_amostras)
        
        # Vth Final
        vth_total = self.vth_nominal + variacao_vth_diam + vth_rdf
        return vth_total

    def calc_metricas_potencia(self, vdd=0.7, freq=2.0e9):
        ss_sublimiar = 0.068 # 68 mV/dec
        i0_corrente = 1e-7 # A
        
        vth_dist = self.simular_dist_vth()
        i_off_dist = i0_corrente * 10**(-vth_dist / ss_sublimiar)
        
        pot_estatica_media = np.mean(i_off_dist) * vdd
        
        # Potência Dinâmica
        cap_gate = 1.2e-15 # Farads
        alfa_ativ = 0.1 # Duty cycle
        pot_dinamica = alfa_ativ * cap_gate * (vdd**2) * freq
        
        return {
            "vth_medio": np.mean(vth_dist),
            "vth_sigma": np.std(vth_dist),
            "pot_estatica_uW": pot_estatica_media * 1e6,
            "pot_dinamica_uW": pot_dinamica * 1e6,
            "pot_total_uW": (pot_estatica_media + pot_dinamica) * 1e6
        }

if __name__ == "__main__":
    mc = Variabilidade_MonteCarlo(num_amostras=100000)
    metricas = mc.calc_metricas_potencia()
    
    print("\n--- Relatório NanoFET 2nm (PT) ---")
    print(f"Vth Médio: {metricas['vth_medio']:.3f} V")
    print(f"Potência Total: {metricas['pot_total_uW']:.4f} uW")
