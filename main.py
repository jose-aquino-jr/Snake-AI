"""
SNAKE AI - CENTRO DE COMANDO

1. Treinar nova IA
2. Assistir IA jogando
3. Ver estatisticas
4. Jogar manualmente
5. Sair
"""

import os
import time
import pygame
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Nossos modulos
from snake_game import SnakeGame
from dqn_agent import DQNAgent
import train

def limpar_tela():
    """Limpa o terminal (funciona no Windows e Linux/Mac)"""
    os.system('cls' if os.name == 'nt' else 'clear')

def mostrar_logo():
    """Mostra o logo do programa"""
    print("""
    +---------------------------------------------------+
    |                 SNAKE AI                          |
    |                                                   |
    |          Deep Q-Learning - A Cobra que Aprende   |
    +---------------------------------------------------+
    """)

def mostrar_menu():
    """Mostra o menu principal"""
    print("\n" + "="*50)
    print("             MENU PRINCIPAL")
    print("="*50)
    print("  1. Treinar nova IA")
    print("  2. Continuar treinamento existente")  # NOVA OPCAO
    print("  3. Assistir IA jogando")
    print("  4. Ver estatisticas")
    print("  5. Jogar manualmente")
    print("  6. Comparar modelos")  # NOVA OPCAO
    print("  7. Sair")
    print("="*50)

def listar_modelos():
    """Lista todos os modelos salvos na pasta models/"""
    if not os.path.exists("models"):
        os.makedirs("models")
        return []
    
    modelos = [f for f in os.listdir("models") if f.endswith(".pth")]
    return sorted(modelos)

def opcao_treinar():
    """Opcao 1: Treinar nova IA"""
    limpar_tela()
    print("\n" + "="*50)
    print("             TREINAMENTO DA IA")
    print("="*50)
    
    print("\nConfiguracoes do treinamento:")
    print("-" * 30)
    
    # Pergunta configuracoes
    episodios = input("Numero de episodios (padrao: 1000): ").strip()
    episodios = int(episodios) if episodios else 1000
    
    render_freq = input("Renderizar a cada N episodios (0 = nunca, padrao: 50): ").strip()
    render_freq = int(render_freq) if render_freq else 50
    
    print("\n" + "="*50)
    print("INICIANDO TREINAMENTO...")
    
    print(f"Episodios: {episodios}")
    print(f"Render: a cada {render_freq} episodios")
    print("="*50 + "\n")
    
    # Chama o treinamento
    try:
        agent, scores, avg_scores = train.train(
            episodes=episodios,
            render_every=render_freq
        )
        
        print("\nTreinamento concluido com sucesso!")
       
        print(f"Melhor pontuacao: {max(scores)}")
        print(f"Media final: {np.mean(scores[-10:]):.2f}")
        
    except Exception as e:
       
        print(f"\nErro durante treinamento: {e}")
    
    input("\nPressione ENTER para voltar ao menu...")

def opcao_assistir():
    """Opcao 2: Assistir IA jogando"""
    limpar_tela()
    print("\n" + "="*50)
    print("             IA JOGANDO")
    print("="*50)
    
    # Lista modelos disponiveis
    modelos = listar_modelos()
    
    if not modelos:
        print("\nNenhum modelo encontrado na pasta 'models/'!")
        print("Primeiro treine uma IA na opcao 1.")
        input("\nPressione ENTER para voltar...")
        return
    
    print("\nModelos disponiveis:")
    for i, modelo in enumerate(modelos):
        print(f"  {i+1}. {modelo}")
    
    print("\n  0. Voltar")
    
    try:
        escolha = int(input("\nEscolha um modelo: ")) - 1
        if escolha == -1:
            return
        
        modelo_escolhido = modelos[escolha]
        
        # Pergunta quantos jogos assistir
        jogos = input("Quantos jogos assistir? (padrao: 5): ").strip()
        jogos = int(jogos) if jogos else 5
        
        print(f"\nCarregando modelo {modelo_escolhido}...")
        
        # Carrega o agente
        agent = DQNAgent(state_size=10, action_size=3)
        agent.load(f"models/{modelo_escolhido}")
        
        print(f"Assistindo {jogos} jogos...")
        print("(Feche a janela do jogo para voltar)\n")
        
        # Testa o agente
        train.test_agent(agent, episodes=jogos)
        
    except ValueError:
        print("Opcao invalida!")
    except Exception as e:
        print(f"Erro: {e}")
    
    input("\nPressione ENTER para voltar ao menu...")

def opcao_estatisticas():
    """Opcao 3: Ver estatisticas"""
    limpar_tela()
    print("\n" + "="*50)
    print("             ESTATISTICAS")
    print("="*50)
    
    # Verifica se existem logs
    if os.path.exists("training_history.png"):
        print("\nGrafico de treinamento encontrado!")
        print("Abrindo imagem...")
        
        # Abre a imagem
        import subprocess
        subprocess.Popen(["start", "training_history.png"], shell=True)
    else:
        print("\nNenhum grafico encontrado!")
        print("Treine uma IA primeiro para gerar estatisticas.")
    
    # Mostra modelos salvos
    modelos = listar_modelos()
    if modelos:
        
        print(f"\nModelos salvos: {len(modelos)}")
        for modelo in modelos[-5:]:  # Mostra ultimos 5
            print(f"   - {modelo}")
    
    input("\nPressione ENTER para voltar ao menu...")



def opcao_continuar_treino():
    """Opcao para continuar treinamento de um modelo existente"""
    limpar_tela()
    print("\n" + "="*50)
    print("             CONTINUAR TREINAMENTO")
    print("="*50)
    
    from model_manager import ModelManager
    manager = ModelManager()
    
    modelos = manager.list_models(detailed=True)
    
    if not modelos:
        print("\nNenhum modelo encontrado para continuar!")
        input("\nPressione ENTER para voltar...")
        return
    
    print("\nModelos disponiveis para continuar:")
    for i, modelo in enumerate(modelos[:10]):  # Mostra últimos 10
        ep = modelo.get('episode', '?')
        score = modelo.get('avg_score', 0)
        data = modelo.get('timestamp', '')[:10]
        print(f"  {i+1}. Ep {ep} | Score: {score:.1f} | {data} | {modelo['filename'][:30]}")
    
    print("\n  0. Voltar")
    
    try:
        escolha = int(input("\nEscolha um modelo para continuar: ")) - 1
        if escolha == -1:
            return
        
        modelo_escolhido = modelos[escolha]['filename']
        
        # Pergunta quantos episodios adicionais
        extra = input("Quantos episodios adicionais? (padrao: 500): ").strip()
        extra = int(extra) if extra else 500
        
        render_freq = input("Renderizar a cada N episodios (padrao: 50): ").strip()
        render_freq = int(render_freq) if render_freq else 50
        
        print(f"\n Continuando treinamento de {modelo_escolhido}")
        print(f"   +{extra} episodios")
        
        # Chama treinamento continuado
        agent, scores, avg_scores = train.train(
            episodes=extra,
            render_every=render_freq,
            continue_from=modelo_escolhido,
            model_name=f"Continuacao de {modelo_escolhido[:20]}"
        )
        
    except ValueError:
        print("Opcao invalida!")
    except Exception as e:
        print(f"Erro: {e}")
    
    input("\nPressione ENTER para voltar ao menu...")


def opcao_comparar_modelos():
    """Opcao 6: Comparar modelos"""
    limpar_tela()
    print("\n" + "="*50)
    print("             COMPARAR MODELOS")
    print("="*50)
    
    from model_manager import ModelManager
    manager = ModelManager()
    
    modelos = manager.list_models(detailed=True)
    
    if not modelos:
        print("\nNenhum modelo encontrado para comparar!")
        input("\nPressione ENTER para voltar...")
        return
    
    print("\nModelos disponiveis (selecione até 3 para comparar):")
    for i, modelo in enumerate(modelos[:10]):
        ep = modelo.get('episode', '?')
        score = modelo.get('avg_score', 0)
        data = modelo.get('timestamp', '')[:10]
        print(f"  {i+1}. Ep {ep} | Score: {score:.1f} | {data}")
    
    print("\n  0. Voltar")
    
    try:
        escolhas = input("\nEscolha os modelos (ex: 1,3,5 ou 1-3): ").strip()
        if not escolhas or escolhas == "0":
            return
        
        # Processa a seleção
        indices = []
        if '-' in escolhas:
            # Formato: 1-3
            inicio, fim = map(int, escolhas.split('-'))
            indices = list(range(inicio-1, min(fim, len(modelos))))
        else:
            # Formato: 1,3,5
            for parte in escolhas.split(','):
                if parte.strip():
                    idx = int(parte.strip()) - 1
                    if 0 <= idx < len(modelos):
                        indices.append(idx)
        
        if not indices:
            print("Nenhum modelo valido selecionado!")
            input("\nPressione ENTER para voltar...")
            return
        
        # Pega os modelos selecionados
        selecionados = [modelos[i] for i in indices[:3]]  # Max 3 modelos
        
        print(f"\nComparando {len(selecionados)} modelos...")
        
        # Plota comparação
        manager.plot_comparison([m['filename'] for m in selecionados])
        
    except Exception as e:
        print(f"Erro: {e}")
    
    input("\nPressione ENTER para voltar ao menu...")


def opcao_jogar_manual():
    """Opcao 4: Jogar manualmente"""
    limpar_tela()
    print("\n" + "="*50)
    print("             MODO MANUAL")
    print("="*50)
    print("\nControles:")
    print("  ↑ - Cima")
    print("  ↓ - Baixo")
    print("  ← - Esquerda")
    print("  → - Direita")
    print("  ESC - Sair")
    print("\nObjetivo: Coma a comida vermelha sem bater nas paredes ou em si mesmo!")
    
    input("\nPressione ENTER para comecar...")
    
    # Inicia o jogo manual
    game = SnakeGame(render_mode=True)
    state = game.reset()
    
    running = True
    clock = pygame.time.Clock()
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
        
        # Pega teclas pressionadas
        keys = pygame.key.get_pressed()
        
        # Decide acao baseada nas teclas
        action = 0  # Padrao: frente
        if keys[pygame.K_LEFT]:
            action = 1  # Esquerda
        elif keys[pygame.K_RIGHT]:
            action = 2  # Direita
        elif keys[pygame.K_UP]:
            action = 0  # Frente
        elif keys[pygame.K_DOWN]:
            action = 2  # Direita
        
        # Executa acao
        state, reward, done, score = game.step(action)
        
        if done:
           
            print(f"Game Over! Pontuacao: {score}")
            pygame.time.wait(1000)
            game.reset()
        
        clock.tick(10)  # 10 FPS
    
    game.close()

def main():
    """Funcao principal"""
    while True:
        limpar_tela()
        mostrar_logo()
        mostrar_menu()
        
        # Cria pastas necessarias
        os.makedirs("models", exist_ok=True)
        os.makedirs("logs", exist_ok=True)
        os.makedirs("history", exist_ok=True)
        
        opcao = input("\nEscolha uma opcao (1-7): ").strip()
        
        if opcao == "1":
            opcao_treinar()
        elif opcao == "2":
            opcao_continuar_treino()  # NOVA OPCAO
        elif opcao == "3":
            opcao_assistir()
        elif opcao == "4":
            opcao_estatisticas()
        elif opcao == "5":
            opcao_jogar_manual()
        elif opcao == "6":
            opcao_comparar_modelos()  # NOVA OPCAO
        elif opcao == "7":
            print("\nAte mais! A cobrinha agradece!\n")
            break
        else:
            print("\nOpcao invalida! Tente novamente.")
            time.sleep(1)

if __name__ == "__main__":
    main()