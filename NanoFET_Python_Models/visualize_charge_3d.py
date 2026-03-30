import numpy as np
import matplotlib.pyplot as plt

def visualize_charge_density_3d(L, R, Nx, Nr, n_density):
    """
    Gera uma visualização 3D da densidade de carga no Nanotransistor 2nm.
    Autor: 
    """
    x = np.linspace(0, L, Nx)
    r = np.linspace(0, R, Nr)
    phi = np.linspace(0, 2 * np.pi, 20)
    
    X, R_grid, PHI = np.meshgrid(x, r, phi, indexing='ij')
    
    # Conversão para coordenadas cartesianas
    Y = R_grid * np.cos(PHI)
    Z = R_grid * np.sin(PHI)
    
    # Mapear n_density (1D longitudinal) para a malha 3D
    # (Simplificação: assume-se n_density uniforme radialmente para o plot base)
    N_3D = np.zeros_like(X)
    for i in range(Nx):
        N_3D[i, :, :] = n_density[i]
        
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot por dispersão de pontos ou isosuperfície
    # (Usar scatter para mostrar densidade probabilística)
    skip = 2
    img = ax.scatter(X[::skip,:,:], Y[::skip,:,:], Z[::skip,:,:], 
                     c=N_3D[::skip,:,:].flatten(), cmap='jet', alpha=0.3, s=1)
    
    ax.set_xlabel('Comprimento do Canal (x) [nm]')
    ax.set_ylabel('Y [nm]')
    ax.set_zlabel('Z [nm]')
    ax.set_title("Densidade de Elétrons em 2nm GAAFET - Wilcke V3")
    fig.colorbar(img, label='Densidade n(r,z) [m^-3]')
    
    plt.savefig("wilcke_charge_density_3d.png")
    print("Visualização 3D salva em wilcke_charge_density_3d.png")

if __name__ == "__main__":
    # Dados de teste para demonstração
    Nx, Nr = 100, 20
    n_test = np.sin(np.linspace(0, np.pi, Nx))**2 * 1e25
    visualize_charge_density_3d(12e-9, 2.5e-9, Nx, Nr, n_test)
