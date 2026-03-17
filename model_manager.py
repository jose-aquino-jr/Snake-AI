import os
import json
import torch
import numpy as np
from datetime import datetime
import pickle

class ModelManager:
    """Gerenciador de modelos para salvar e carregar com histórico"""
    
    def __init__(self, models_dir="models", history_dir="history"):
        self.models_dir = models_dir
        self.history_dir = history_dir
        
        # Criar pastas se não existirem
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(history_dir, exist_ok=True)
    
    def save_model(self, agent, episode, scores, losses, description=""):
        """
        Salva modelo com metadados e histórico
        
        Args:
            agent: agente DQN
            episode: episódio atual
            scores: lista de pontuações
            losses: lista de losses
            description: descrição do modelo
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        avg_score = np.mean(scores[-10:]) if scores else 0
        
        # Nome do arquivo com informações relevantes
        filename = f"snake_ep{episode}_score{avg_score:.1f}_{timestamp}.pth"
        filepath = os.path.join(self.models_dir, filename)
        
        # Salvar modelo
        torch.save(agent.get_state_dict(), filepath)
        
        # Salvar histórico em JSON
        history = {
            'filename': filename,
            'timestamp': timestamp,
            'episode': episode,
            'avg_score': float(avg_score),
            'best_score': float(max(scores)) if scores else 0,
            'description': description,
            'scores': scores[-1000:],  # Últimos 1000 scores
            'losses': losses[-1000:],   # Últimos 1000 losses
            'epsilon': agent.epsilon
        }
        
        # Salvar histórico separado para fácil acesso
        history_file = os.path.join(self.history_dir, f"history_{timestamp}.json")
        with open(history_file, 'w') as f:
            json.dump(history, f, indent=2)
        
        # Atualizar índice de modelos
        self._update_model_index(history)
        
        print(f"\n💾 Modelo salvo: {filename}")
        print(f"   Episódio: {episode}, Média: {avg_score:.2f}")
        
        return filename
    
    def load_model(self, agent, model_file):
        """
        Carrega modelo e retorna histórico se disponível
        
        Args:
            agent: agente DQN (vazio)
            model_file: nome do arquivo do modelo
        
        Returns:
            agent: agente carregado
            history: histórico do modelo
        """
        filepath = os.path.join(self.models_dir, model_file)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Modelo não encontrado: {model_file}")
        
        # Carregar modelo
        checkpoint = torch.load(filepath)
        agent.load_state_dict(checkpoint)
        
        # Tentar carregar histórico correspondente
        history = self._find_history(model_file)
        
        return agent, history
    
    def _update_model_index(self, history):
        """Mantém um índice de todos os modelos"""
        index_file = os.path.join(self.history_dir, "model_index.json")
        
        if os.path.exists(index_file):
            with open(index_file, 'r') as f:
                index = json.load(f)
        else:
            index = []
        
        index.append(history)
        
        # Manter apenas os últimos 100 registros
        index = sorted(index, key=lambda x: x['timestamp'], reverse=True)[:100]
        
        with open(index_file, 'w') as f:
            json.dump(index, f, indent=2)
    
    def _find_history(self, model_file):
        """Encontra o histórico correspondente a um modelo"""
        # Primeiro tenta pelo nome exato
        history_file = model_file.replace('.pth', '.json')
        history_path = os.path.join(self.history_dir, history_file)
        
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                return json.load(f)
        
        # Se não achar, procura no índice
        index_file = os.path.join(self.history_dir, "model_index.json")
        if os.path.exists(index_file):
            with open(index_file, 'r') as f:
                index = json.load(f)
                for h in index:
                    if h['filename'] == model_file:
                        return h
        
        return None
    
    def list_models(self, detailed=False):
        """
        Lista todos os modelos disponíveis com informações
        
        Args:
            detailed: se True, mostra detalhes completos
        
        Returns:
            list: lista de modelos com metadados
        """
        models = []
        
        # Tenta carregar do índice primeiro
        index_file = os.path.join(self.history_dir, "model_index.json")
        if os.path.exists(index_file):
            with open(index_file, 'r') as f:
                models = json.load(f)
        
        # Se não tiver índice, lista arquivos
        if not models:
            for f in os.listdir(self.models_dir):
                if f.endswith('.pth'):
                    models.append({'filename': f})
        
        return sorted(models, key=lambda x: x.get('timestamp', ''), reverse=True)
    
    def plot_comparison(self, models):
        """
        Compara múltiplos modelos em um gráfico
        """
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(15, 5))
        
        for model_info in models:
            history = model_info if isinstance(model_info, dict) else None
            if not history and isinstance(model_info, str):
                history = self._find_history(model_info)
            
            if history and 'scores' in history:
                scores = history['scores']
                label = f"{history['filename'][:20]}... (média: {history['avg_score']:.1f})"
                plt.plot(scores, alpha=0.7, label=label)
        
        plt.xlabel('Episódio')
        plt.ylabel('Pontuação')
        plt.title('Comparação de Modelos')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()