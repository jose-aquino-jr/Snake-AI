from snake_game import SnakeGame
from dqn_agent import DQNAgent
from model_manager import ModelManager
import numpy as np
import matplotlib.pyplot as plt
import time
import os
import pygame

def train(episodes=1000, render_every=50, continue_from=None, model_name=""):
    """
    Treina o agente
    
    Args:
        episodes: numero de episodios para treinar
        render_every: a cada quantos episodios renderizar
        continue_from: arquivo de modelo para continuar treinamento
        model_name: nome descritivo do modelo
    
    Returns:
        tuple: (agente treinado, lista de scores, lista de medias)
    """
    # Inicializa gerenciador de modelos
    manager = ModelManager()
    
    # Configuracoes do treinamento
    EPISODES = episodes
    SAVE_INTERVAL = 100
    RENDER_EVERY = render_every
    
    # Inicializa jogo
    game = SnakeGame(render_mode=False)
    state = game.reset()
    state_size = len(state)
    action_size = 3
    
    # Inicializa ou carrega agente
    agent = DQNAgent(state_size, action_size)
    start_episode = 0
    scores = []
    losses = []
    
    if continue_from:
        print(f"\n🔄 Continuando treinamento do modelo: {continue_from}")
        agent, history = manager.load_model(agent, continue_from)
        if history and 'scores' in history:
            scores = history['scores']
            losses = history.get('losses', [])
            start_episode = history.get('episode', 0)
            print(f"   Retomando do episódio {start_episode}")
    
    # Listas para acompanhar progresso
    scores = list(scores)  # Garantir que é lista
    avg_scores = []
    losses = list(losses)
    
    print("\n" + "="*50)
    print("INICIANDO TREINAMENTO...")
    print(f"Episodios: {EPISODES}")
    print(f"Estado: {state_size} dimensoes")
    print(f"Acoes: {action_size}")
    print(f"Renderizando a cada {RENDER_EVERY} episodios")
    print("="*50)
    
    try:
        for episode in range(start_episode, start_episode + EPISODES):
            state = game.reset()
            total_reward = 0
            episode_losses = []
            
            # Decide se renderiza este episodio
            render_this = (episode % RENDER_EVERY == 0) and RENDER_EVERY > 0
            if render_this:
                game.set_render_mode(True)
                print(f"\n--- Episodio {episode} (RENDERIZANDO) ---")
            else:
                if game.render_mode:
                    game.set_render_mode(False)
            
            done = False
            while not done:
                action = agent.act(state)
                next_state, reward, done, score = game.step(action)
                agent.remember(state, action, reward, next_state, done)
                loss = agent.replay()
                if loss:
                    episode_losses.append(loss)
                total_reward += reward
                state = next_state
            
            # Fim do episodio
            scores.append(score)
            avg_score = np.mean(scores[-10:])
            avg_scores.append(avg_score)
            
            if episode_losses:
                losses.append(np.mean(episode_losses))
            
            # Mostra progresso
            if episode % 10 == 0:
                memoria = len(agent.memory)
                print(f"Episodio {episode:4d} | Score: {score:3d} | Media(10): {avg_score:.2f} | Epsilon: {agent.epsilon:.3f} | Memoria: {memoria}")
            
            # Salva modelo periodicamente
            if episode % SAVE_INTERVAL == 0 and episode > 0:
                desc = f"{model_name} - Ep{episode}"
                manager.save_model(agent, episode, scores, losses, desc)
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Treinamento interrompido pelo usuário!")
    
    finally:
        # Salva modelo final
        if len(scores) > 0:
            desc = f"{model_name} - Final"
            manager.save_model(agent, episode, scores, losses, desc)
        
        # Desativa renderizacao
        if game.render_mode:
            game.set_render_mode(False)
        
        # Plota resultados
        plot_training_history(scores, losses)
    
    return agent, scores, avg_scores

def plot_training_history(scores, losses):
    """Plota histórico de treinamento"""
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(scores, alpha=0.3, label='Score')
    plt.plot(np.convolve(scores, np.ones(10)/10, mode='valid'), label='Media Movel (10)')
    plt.xlabel('Episodio')
    plt.ylabel('Pontuacao')
    plt.legend()
    plt.title('Evolucao da Pontuacao')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    if losses:
        plt.plot(losses)
        plt.xlabel('Episodio')
        plt.ylabel('Loss')
        plt.title('Perda do Treinamento')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('history/latest_training.png')
    plt.show()

def test_agent(agent, episodes=5):
    """Testa o agente treinado sem exploracao"""
    game = SnakeGame(render_mode=True)
    
    for episode in range(episodes):
        state = game.reset()
        total_reward = 0
        done = False
        
        print(f"\nTeste Episodio {episode + 1}")
        
        while not done:
            action = agent.act(state, eval_mode=True)
            state, reward, done, score = game.step(action)
            total_reward += reward
            pygame.time.wait(50)
        
        print(f"Score final: {score}")
        pygame.time.wait(1000)
    
    game.close()

if __name__ == "__main__":
    # Treinar novo modelo
    agent, scores, avg_scores = train(
        episodes=1000, 
        render_every=50,
        model_name="Primeiro Teste"
    )
    
    # Testar agente treinado
    test_agent(agent, episodes=5)