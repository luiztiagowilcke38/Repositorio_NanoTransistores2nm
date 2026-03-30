r"""
--------------------------------------------------------------------------------
SIMULADOR NANOCHIP 2NM - INTEGRAÇÃO VLSI DE 10 TRANSISTORES
Autor: Luiz Tiago Wilcke
Versão: 1.0 (Chip-Scale Level)
Foco: Avaliação de Atraso (Delay), Jitter e Consumo Dinâmico em Redes GAAFET 2nm
--------------------------------------------------------------------------------
Enquanto o Hyper-Engine V5 foca no transporte intrínseco de um único
dispositivo, este simulador abstrai a física quântica em um Modelo Compacto
(Compact Model) calibrado analiticamente para redes. 

Topologia simulada: Oscilador em Anel (Ring Oscillator) de 5 estágios.
(5 Inversores = 5 pull-up PMOS + 5 pull-down NMOS = 10 Nanotransistores ligados).
--------------------------------------------------------------------------------
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import time

# Constantes Físicas
Q_E = 1.602e-19
KB = 1.38e-23
T = 300.0
VT = KB * T / Q_E

class NanoFETCompactModel2nm:
    """
    Modelo compacto avançado para um GAAFET de 2nm, baseado nos resultados 
    NEGF-Poisson do Hyper-Engine V5.
    Inclui Degradação de Mobilidade, Saturação de Velocidade e DIBL.
    """
    def __init__(self, is_pmos=False):
        self.is_pmos = is_pmos
        # Parâmetros Eletrostáticos Calibrados (2nm GAA)
        self.Vth0 = 0.25 if not is_pmos else -0.25  # Tensão de Limiar (V)
        self.n_ss = 1.05                            # Fator de Subida (Subthreshold Swing factor)
        self.mu_0 = 400.0 if not is_pmos else 150.0 # Mobilidade de canal zero (cm^2/Vs)
        self.v_sat = 1.1e7 if not is_pmos else 7e6  # Velocidade de saturação (cm/s)
        self.L_g = 12e-7                            # Comprimento físico do Gate (cm)
        self.C_ox = 3.5e-6                          # Capacitância do Óxido por área (F/cm^2)
        self.W_eff = 4 * np.pi * 2.2e-7             # Largura Efetiva do Fio (cm) (Raio 2.2nm)
        self.lambda_dibl = 0.04                     # DIBL (V/V)
        self.theta = 0.5                            # Fator de degradação da mobilidade (1/V)
        self.I_off = 1e-10 * self.W_eff             # Corrente de Fuga (A)
        
    def get_current(self, Vgs, Vds):
        """
        Retorna a corrente de dreno Ids baseada no regime de operação.
        Todas as voltagens são tratadas de forma absoluta para simetria NMOS/PMOS.
        """
        Vgs_eff = abs(Vgs)
        Vds_eff = abs(Vds)
        
        # Correção DIBL
        Vth = abs(self.Vth0) - self.lambda_dibl * Vds_eff
        
        # Degradação de Mobilidade
        mu_eff = self.mu_0 / (1.0 + self.theta * max(0.0, Vgs_eff - Vth))
        
        # Tensão de saturação
        E_sat = self.v_sat / mu_eff
        V_dsat = E_sat * self.L_g * (Vgs_eff - Vth) / (E_sat * self.L_g + (Vgs_eff - Vth))
        V_dsat = max(1e-4, V_dsat)
        
        if Vgs_eff < Vth:
            # Regime Sublimiar
            Id = self.I_off * np.exp((Vgs_eff - Vth) / (self.n_ss * VT)) * (1.0 - np.exp(-Vds_eff / VT))
        else:
            # Regime Linear e Saturação (Modelo unificado)
            Vds_x = min(Vds_eff, V_dsat)
            Id = self.W_eff * self.C_ox * mu_eff / self.L_g * (
                (Vgs_eff - Vth) * Vds_x - 0.5 * Vds_x**2
            )
            # Fator de modulação de comprimento de canal em saturação profunda
            if Vds_eff > V_dsat:
                Id *= (1.0 + 0.05 * (Vds_eff - V_dsat))
                
        return Id if not self.is_pmos else Id

class NanoChipSystem:
    """
    Simula uma topologia VLSI de chips 2nm conectando 10 transistores.
    Topologia: Ring Oscillator de 5 estágios.
    """
    def __init__(self):
        self.Vdd = 0.7  # Tensão nominal para 2nm
        # Instanciação dos 10 dispositivos
        self.nmos = [NanoFETCompactModel2nm(is_pmos=False) for _ in range(5)]
        self.pmos = [NanoFETCompactModel2nm(is_pmos=True) for _ in range(5)]
        
        # Capacitância de nó de interconexão (Parasitas extremo de 2nm: BEOL + Front-End)
        self.C_load = 0.8e-15  # 0.8 fF por nó (Alta densidade)

    def circuit_derivatives(self, t, V_nodes):
        """
        Calcula dV/dt para cada nó do oscilador.
        Equação Nodal: dV_out / dt = (I_pmos - I_nmos) / C_load
        """
        dVdt = np.zeros_like(V_nodes)
        
        for i in range(5):
            # O inverter i é dirigido pelo nó i-1 (ou nó 4 se i=0, pois é um anel)
            V_in = V_nodes[i-1] if i > 0 else V_nodes[4]
            V_out = V_nodes[i]
            
            # Tensões de controle para o nmos i e pmos i
            # NMOS: Vgs = V_in, Vds = V_out
            I_n = self.nmos[i].get_current(V_in, V_out)
            
            # PMOS: Vgs = V_in - Vdd, Vds = V_out - Vdd
            I_p = self.pmos[i].get_current(V_in - self.Vdd, V_out - self.Vdd)
            
            # Dinâmica do nó i
            dVdt[i] = (I_p - I_n) / self.C_load
            
        return dVdt

    def simulate_ring_oscillator(self):
        print("="*80)
        print("INICIANDO SIMULAÇÃO NANOCHIP 2NM - VLSI (10 TRANSISTORES)")
        print("Topologia: Oscilador de Anel de 5 Estágios (5 PMOS, 5 NMOS)")
        print("="*80)
        
        # Condições iniciais (Nós em estados ligeiramente assimétricos para iniciar oscilação)
        V0 = np.array([0.0, 0.7, 0.0, 0.7, 0.35])
        
        t_span = (0, 150e-12) # 150 picosegundos
        t_eval = np.linspace(0, 150e-12, 1000)
        
        t_start = time.time()
        print("  [Solver] Resolvendo equações diferenciais dos 10 transistores acoplados...")
        solution = solve_ivp(
            self.circuit_derivatives, 
            t_span, 
            V0, 
            method='BDF', 
            t_eval=t_eval,
            rtol=1e-3, atol=1e-6
        )
        t_end = time.time()
        
        print(f"  [Solver] Simulação VLSI concluída em {t_end - t_start:.2f}s.")
        return solution.t, solution.y

    def plot_results(self, t, V_nodes):
        print("  [Viz] Gerando plot do cluster de NanoFETs...")
        plt.figure(figsize=(12, 6))
        
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i in range(5):
            plt.plot(t * 1e12, V_nodes[i, :], label=f'Nó {i} (Inv {i})', color=colors[i], linewidth=2)
            
        plt.title('Dinâmica de Tempo do NanoChip 2nm (Ring Oscillator 10-FETs)', fontsize=14, fontweight='bold')
        plt.xlabel('Tempo (ps)', fontsize=12)
        plt.ylabel('Tensão no Nó (V)', fontsize=12)
        plt.axhline(self.Vdd, color='black', linestyle='--', alpha=0.5, label='Vdd (0.7V)')
        plt.axhline(0.0, color='black', linestyle='--', alpha=0.5, label='GND')
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('wilcke_nanochip_10fet_simulation.png', dpi=300)
        print("  [Viz] Gráfico salvo como 'wilcke_nanochip_10fet_simulation.png'.")

if __name__ == "__main__":
    chip = NanoChipSystem()
    t_sim, V_sim = chip.simulate_ring_oscillator()
    chip.plot_results(t_sim, V_sim)
