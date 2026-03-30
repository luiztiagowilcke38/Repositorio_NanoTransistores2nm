import numpy as np
from numba import njit
import matplotlib.pyplot as plt

class WilckeBCIEngine:
    """
    Wilcke-BCI v1.0: Motor de Simulação de Interface Bio-Quântica.
    Author: 
    """
    def __init__(self, dt=0.01, duration=100.0):
        self.dt = dt
        self.time = np.arange(0, duration, dt)
        
        # --- Parâmetros Hodgkin-Huxley (Bio) ---
        self.Cm = 1.0  # uF/cm^2
        self.gNa, self.gK, self.gL = 120.0, 36.0, 0.3
        self.VNa, self.VK, self.VL = 50.0, -77.0, -54.387
        
        # --- Parâmetros GAAFET 2nm (Eletrônico) ---
        self.gm = 1.5e-3      # Transcondutância (S)
        self.alpha_bio = 0.85 # Acoplamento capacitivo Wilcke
        self.Vth = 0.1        # Voltagem de limiar (V)
        
        # --- Estado Inicial ---
        self.V = -65.0
        self.m = 0.05
        self.h = 0.6
        self.n = 0.32
        
        # --- Histórico ---
        self.V_history = []
        self.Ids_history = []
        self.temp_history = []
        self.TargetTemp = 37.0 # Celsius (Peltier Bio-safety)

    @staticmethod
    @njit
    def _alpha_m(V): return 0.1 * (V + 40.0) / (1.0 - np.exp(-(V + 40.0) / 10.0))
    @staticmethod
    @njit
    def _beta_m(V): return 4.0 * np.exp(-(V + 65.0) / 18.0)
    @staticmethod
    @njit
    def _alpha_h(V): return 0.07 * np.exp(-(V + 65.0) / 20.0)
    @staticmethod
    @njit
    def _beta_h(V): return 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))
    @staticmethod
    @njit
    def _alpha_n(V): return 0.01 * (V + 55.0) / (1.0 - np.exp(-(V + 55.0) / 10.0))
    @staticmethod
    @njit
    def _beta_n(V): return 0.125 * np.exp(-(V + 65.0) / 80.0)

    def run_simulation(self, I_ext_func):
        """Executa a simbiose bio-eletrônica"""
        print("[Wilcke-BCI] Iniciando motor de transdução...")
        
        for t in self.time:
            I_inj = I_ext_func(t)
            
            # --- Passo 1: Dinâmica Iônica (HH) ---
            am, bm = self._alpha_m(self.V), self._beta_m(self.V)
            ah, bh = self._alpha_h(self.V), self._beta_h(self.V)
            an, bn = self._alpha_n(self.V), self._beta_n(self.V)
            
            self.m += (am * (1 - self.m) - bm * self.m) * self.dt
            self.h += (ah * (1 - self.h) - bh * self.h) * self.dt
            self.n += (an * (1 - self.n) - bn * self.n) * self.dt
            
            INa = self.gNa * (self.m**3) * self.h * (self.V - self.VNa)
            IK = self.gK * (self.n**4) * (self.V - self.VK)
            IL = self.gL * (self.V - self.VL)
            
            dV = (I_inj - (INa + IK + IL)) / self.Cm * self.dt
            self.V += dV
            
            # --- Passo 2: Acoplamento ao GAAFET de 2nm ---
            # O sinal de membrana (-70 a +40 mV) é mapeado para o Gate
            V_gate = self.alpha_bio * (self.V / 1000.0 + 0.07) # Offset para bias
            
            # Corrente Dreno-Fonte (Regime Linear/Saturação Simplificado)
            Ids = self.gm * (V_gate - self.Vth) if V_gate > self.Vth else 1e-12 
            
            # --- Passo 3: Controle Térmico Peltier ---
            current_temp = self.TargetTemp + (Ids * 0.1) # Simulação de aquecimento
            
            # Histórico
            self.V_history.append(self.V)
            self.Ids_history.append(Ids)
            self.temp_history.append(current_temp)

        print("[Wilcke-BCI] Simulação concluída.")

    def plot_results(self):
        fig, ax = plt.subplots(3, 1, figsize=(10, 10))
        
        ax[0].plot(self.time, self.V_history, color='green')
        ax[0].set_title("Potencial de Membrana Neuronal (HH Model)")
        ax[0].set_ylabel("Vm (mV)")
        
        ax[1].plot(self.time, np.array(self.Ids_history) * 1e6, color='blue')
        ax[1].set_title("Corrente no Nanotransistor GAAFET de 2nm")
        ax[1].set_ylabel("Ids (uA)")
        
        ax[2].plot(self.time, self.temp_history, color='red')
        ax[2].axhline(y=37.1, color='black', linestyle='--')
        ax[2].set_title("Monitoramento Térmico (Peltier Stability)")
        ax[2].set_ylabel("Temp (C)")
        ax[2].set_xlabel("Tempo (ms)")
        
        plt.tight_layout()
        plt.savefig("BCI_Wilcke_Results.png")
        print("[Wilcke-BCI] Gráficos salvos em BCI_Wilcke_Results.png")

if __name__ == "__main__":
    # Função de injeção de corrente para gerar disparos
    def stimulus(t):
        if 10 < t < 20 or 40 < t < 60:
            return 15.0
        return 0.0

    engine = WilckeBCIEngine(duration=100.0)
    engine.run_simulation(stimulus)
    engine.plot_results()
