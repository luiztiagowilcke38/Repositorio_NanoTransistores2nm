import numpy as np
from scipy.linalg import inv, solve
import os

class Motor_NanoFET_Avancado:
    def __init__(self, comp_canal=20.0, diam_nanofio=2.0, passo_x=0.5):
        self.L = comp_canal
        self.d = diam_nanofio
        self.dx = passo_x
        self.num_pontos_x = int(self.L / self.dx) + 1
        self.pos_x = np.linspace(0, self.L, self.num_pontos_x)
        
        # Constantes Físicas Rigorosas
        self.carga_e = 1.60218e-19
        self.perm_vacuo = 8.85418e-12
        self.perm_si = 11.7 * self.perm_vacuo
        self.perm_ox = 25 * self.perm_vacuo # High-k HfO2
        self.massa_efet = 0.19 * 9.10938e-31
        self.hbarra = 1.05457e-34
        self.const_boltz = 1.38064e-23
        self.temp_k = 300.0
        self.tensao_termica = self.const_boltz * self.temp_k / self.carga_e # 25.9mV
        
        # Parâmetro de Hopping (Tight-Binding)
        self.param_hopping = (self.hbarra**2) / (2 * self.massa_efet * (self.dx * 1e-9)**2) / self.carga_e
        self.grade_energia = np.linspace(-0.5, 1.5, 300)
        self.passo_e = self.grade_energia[1] - self.grade_energia[0]
        
        self.pot_banda = np.zeros(self.num_pontos_x)
        self.dens_quantica = np.zeros(self.num_pontos_x)
        self.mapa_corr_espectral = None

    def calc_auto_energia(self, E, pot_ext):
        arg = 1 - (E - pot_ext) / (2 * self.param_hopping)
        if abs(arg) <= 1:
            k_a = np.arccos(arg)
            sigma = -self.param_hopping * np.exp(1j * k_a)
        else:
            sigma = -self.param_hopping * (arg - np.sign(arg) * np.sqrt(arg**2 - 1))
        return sigma

    def exec_simulacao(self, v_gs=0.7, v_ds=0.5):
        print(f"Executando Simulação (Português): Vgs={v_gs}V, Vds={v_ds}V")
        mu_fonte = 0.0
        mu_dreno = mu_fonte - v_ds
        N_x = self.num_pontos_x
        
        self.mapa_corr_espectral = np.zeros((len(self.grade_energia), N_x))
        n_densidade = np.zeros(N_x)
        
        for i, E in enumerate(self.grade_energia):
            H = np.zeros((N_x, N_x), dtype=complex)
            for j in range(N_x):
                H[j, j] = 2 * self.param_hopping + self.pot_banda[j]
                if j > 0: H[j, j-1] = -self.param_hopping
                if j < N_x - 1: H[j, j+1] = -self.param_hopping
            
            auto_e_fonte = self.calc_auto_energia(E, self.pot_banda[0])
            auto_e_dreno = self.calc_auto_energia(E, self.pot_banda[-1])
            H[0, 0] += auto_e_fonte
            H[-1, -1] += auto_e_dreno
            
            G = inv(E * np.eye(N_x) - H)
            
            gamma_fonte = -2 * np.imag(auto_e_fonte)
            gamma_dreno = -2 * np.imag(auto_e_dreno)
            
            A_fonte_diag = np.real(G[:, 0] * gamma_fonte * np.conj(G[:, 0]))
            A_dreno_diag = np.real(G[:, -1] * gamma_dreno * np.conj(G[:, -1]))
            
            f_fonte = 1 / (1 + np.exp((E - mu_fonte) / self.tensao_termica))
            f_dreno = 1 / (1 + np.exp((E - mu_dreno) / self.tensao_termica))
            
            n_espectral = (f_fonte * A_fonte_diag + f_dreno * A_dreno_diag) / (2 * np.pi)
            n_densidade += n_espectral * self.passo_e
            
            transmissao = gamma_fonte * gamma_dreno * np.abs(G[0, -1])**2
            self.mapa_corr_espectral[i, :] = transmissao * (f_fonte - f_dreno)

        self.dens_quantica = n_densidade
        self.gerar_relatorio(v_gs, v_ds)
        return n_densidade

    def gerar_relatorio(self, v_gs, v_ds):
        caminho_relatorio = "/home/luiztiagow1987/Área de trabalho/NanoFisicaTransistor2NM/propriedades_fisicas.txt"
        with open(caminho_relatorio, "w") as f:
            f.write("--- RELATÓRIO DE PROPRIEDADES FÍSICAS (PT) ---\n")
            f.write(f"Autor: \n")
            f.write(f"Vgs = {v_gs} V, Vds = {v_ds} V\n")
            f.write(f"Densidade Média: {np.mean(self.dens_quantica):.4e} m^-1\n")
            f.write(f"Parâmetro de Hopping: {self.param_hopping:.4f} eV\n")
        print(f"Relatório gerado: {caminho_relatorio}")

if __name__ == "__main__":
    motor = Motor_NanoFET_Avancado()
    motor.exec_simulacao()
