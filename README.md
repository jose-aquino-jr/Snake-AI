```markdown
# 🐍 Snake AI - Deep Q-Learning

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1-red.svg)](https://pytorch.org/)
[![Pygame](https://img.shields.io/badge/Pygame-2.5.2-green.svg)](https://www.pygame.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<div align="center">
  <img src="assets/demo.gif" alt="Snake AI Demo" width="400"/>
  <p><em>IA jogando Snake após treinamento</em></p>
</div>

## 📋 Sobre o Projeto

Este projeto implementa uma inteligência artificial que aprende a jogar o clássico jogo da cobrinha (Snake) usando **Deep Q-Learning**. A IA é treinada do zero, começando completamente aleatória e evoluindo até conseguir jogar de forma competitiva.

### ✨ Características

- 🎮 Jogo Snake implementado em Pygame com grid 20x20
- 🧠 Agente com Deep Q-Learning usando PyTorch
- 📊 Sistema de memória de replay para aprendizado eficiente
- 🎯 Estado do jogo com 10 features normalizadas
- 📈 Visualização do treinamento em tempo real
- 💾 Salvamento automático de modelos
- 🎛️ Menu interativo para treinar, testar e jogar

## 🏗️ Arquitetura

### Rede Neural
```

Entrada (10 neurônios)
↓
Camada Oculta 1 (128 neurônios) + ReLU
↓
Camada Oculta 2 (128 neurônios) + ReLU
↓
Saída (3 neurônios - Q-values)

```

### Features do Estado
| Feature | Descrição |
|---------|-----------|
| food_dx | Distância X da comida (normalizada) |
| food_dy | Distância Y da comida (normalizada) |
| dir_up | Direção atual (one-hot) |
| dir_right | Direção atual (one-hot) |
| dir_down | Direção atual (one-hot) |
| dir_left | Direção atual (one-hot) |
| danger_up | Perigo acima (0/1) |
| danger_right | Perigo à direita (0/1) |
| danger_down | Perigo abaixo (0/1) |
| danger_left | Perigo à esquerda (0/1) |

## 📦 Estrutura do Projeto

```

Snake-AI/
├── 🐍 snake_game.py          # Implementação do jogo
├── 🧠 dqn_agent.py           # Agente DQN e rede neural
├── 🏋️  train.py               # Script de treinamento
├── 🎮 main.py                 # Menu interativo
├── 📦 requirements.txt        # Dependências
├── 📊 training_history.png    # Gráficos do treinamento
├── 📁 models/                 # Modelos treinados
│   ├── snake_dqn_ep100.pth
│   ├── snake_dqn_ep200.pth
│   └── snake_dqn_final.pth
└── 📁 assets/                 # Imagens e GIFs
└── demo.gif

```

## 🚀 Como Usar

### Pré-requisitos
- Python 3.11 ou superior
- pip (gerenciador de pacotes)

### Instalação

1. **Clone o repositório**
```bash
git clone https://github.com/seu-usuario/snake-ai.git
cd snake-ai
```

1. Crie um ambiente virtual

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

1. Instale as dependências

```bash
pip install -r requirements.txt
```

Executando

Menu interativo

```bash
python main.py
```

Treinamento direto

```bash
python train.py
```

🎯 Menu Interativo

```
==================================================
                  MENU PRINCIPAL
==================================================
  1. Treinar nova IA
  2. Assistir IA jogando
  3. Ver estatisticas
  4. Jogar manualmente
  5. Sair
==================================================
```

Opções:

· 1 - Treinar: Configure episódios e frequência de renderização
· 2 - Assistir: Escolha um modelo salvo e veja a IA jogar
· 3 - Estatísticas: Visualize gráficos de desempenho
· 4 - Jogar: Controle a cobra com as setas do teclado
· 5 - Sair: Encerra o programa

📊 Resultados

<div align="center">
  <img src="training_history.png" alt="Training History" width="800"/>
  <p><em>Evolução da pontuação durante o treinamento</em></p>
</div>

Hiperparâmetros

Parâmetro Valor Descrição
Learning Rate 0.001 Taxa de aprendizado
Gamma (γ) 0.95 Fator de desconto
Epsilon inicial 1.0 Exploração inicial
Epsilon mínimo 0.01 Exploração final
Batch Size 64 Tamanho do lote
Memory Size 10000 Tamanho da memória
Target Update 100 Passos para atualizar target

🎮 Como Jogar Manualmente

```
Controles:
  ↑ - Cima
  ↓ - Baixo
  ← - Esquerda
  → - Direita
  ESC - Sair
```

🤔 Como Funciona

1. Estado

O jogo fornece 10 informações sobre o ambiente:

· Posição relativa da comida
· Direção atual da cobra
· Perigo em cada direção

2. Ação

A IA escolhe entre 3 ações:

· 0: Seguir em frente
· 1: Virar à esquerda
· 2: Virar à direita

3. Recompensa

· +10: Comeu a comida
· -10: Morreu (colisão)
· -0.1: Cada passo (incentiva eficiência)

4. Aprendizado

O agente usa Deep Q-Learning:

1. Guarda experiências na memória
2. Amostra batches aleatórios
3. Atualiza a rede neural
4. Diminui exploração gradualmente

📈 Próximos Passos

· Implementar Double DQN
· Adicionar Dueling DQN
· Suporte a GPU CUDA
· Web interface com Streamlit
· Comparação entre algoritmos
· Modelos pré-treinados

🤝 Contribuindo

Contribuições são bem-vindas! Siga estes passos:

1. Fork o projeto
2. Crie uma branch (git checkout -b feature/AmazingFeature)
3. Commit suas mudanças (git commit -m 'Add: nova feature')
4. Push para a branch (git push origin feature/AmazingFeature)
5. Abra um Pull Request

📝 Licença

Distribuído sob a licença MIT. Veja LICENSE para mais informações.

📧 Contato

Seu Nome - @seu_twitter - email@exemplo.com

Link do Projeto: https://github.com/seu-usuario/snake-ai

🙏 Agradecimentos

· PyTorch pela excelente biblioteca de deep learning
· Pygame pela biblioteca de jogos
· Comunidade open source pelos recursos e tutoriais

---

<div align="center">
  <p>Feito com 🧠 e ☕ por Seu Nome</p>
  <p>
    <a href="#-sobre-o-projeto">Sobre</a> •
    <a href="#-como-usar">Como Usar</a> •
    <a href="#-menu-interativo">Menu</a> •
    <a href="#-resultados">Resultados</a> •
    <a href="#-contribuindo">Contribuir</a>
  </p>
</div>
```

Arquivo requirements.txt atualizado:

```txt
pygame==2.5.2
numpy==1.24.3
torch==2.0.1
matplotlib==3.7.1
```