# NanoFET Python Models - 2nm GAAFET Framework
**Autor:** Luiz Tiago Wilcke   
**Versão:** 5.0 (Hyper-Engine Extreme & NanoChip VLSI)

## Descrição do Projeto
Este diretório agrupa os modelos físicos e algoritmos computacionais escritos em **Python**, desenvolvidos por , para simular o comportamento de transistores "Gate-All-Around" (GAAFET) em limites atômicos (nó de 2nm). A coleção abrange desde a física intra-dispositivo até a análise de integração VLSI com redes de múltiplos transistores.

### Arquivos Principais

- `model_v5_hyper.py`: **O Pináculo da Modelagem de 2nm**. Trata-se de um motor avançado de 1500 linhas de física computacional pura. Ele compõe o solver **3D Poisson-Newton-Raphson**, conjugado com a formulação **NEGF (Recursive Green's Function)**. Incorpora hamiltonianos de 6x6 k.p, deformações termomecânicas (Bir-Pikus), espalhamento fonônico iterativo **SCBA** e formalismo de Kadanoff-Baym para instantes ultra-rápidos de attossegundos. Apresenta o mais alto grau computacional para cálculos de densidade de carga e espectro de energia.

- `chip_simulator_v2nm.py`: **NanoChip VLSI Simulator**. Enquanto o Hyper-Engine valida a essência física, esta ferramenta abstrai parâmetros críticos (via modelos compactos NEGF) para a simulação simultânea de múltiplos transistores GAA de 2nm. Implementa um Oscilador em Anel (Ring Oscillator) dinâmico de 10 transistores acoplados por equações diferenciais rígidas, projetado para analisar *delay*, *crosstalk* de BEOL e *jitter*.

### Outros Módulos Herdados
Os arquivos de simulações adicionais incluem:
- `model_v5.py`
- `model_v4_ultra.py`
- `model_v3.py`
- `rgf_solver.py`
- `monte_carlo.py`
- `scba_optimizer.py`
- `visualize_charge_3d.py`

*(Verifique a integridade desses arquivos individualmente; a evolução até a V5 garante os resultados mais físicos e academicamente rigorosos).*

## Requisitos de Software
- Python 3.10+
- `numpy`, `scipy` (álgebra linear esparsa, ODE solvers)
- `matplotlib` (geração iterativa de resultados *Hyper-Viz*)

## Uso da Plataforma Hyper-V5
Execute os arquivos independentes em linha de comando para gerar as análises integradas:
```bash
python3 model_v5_hyper.py
python3 chip_simulator_v2nm.py
```
Isso produzirá dashboards visuais completos (com aproximações 3D de poços de potencial) e métricas transientes VLSI altamente detalhadas.
