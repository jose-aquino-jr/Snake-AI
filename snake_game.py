"""Implementacao do jogo da cobrinha (Snake) usando Pygame"""

import pygame
import numpy as np
import random
from enum import Enum
from collections import deque

# Configuracoes do jogo
GRID_SIZE = 20
CELL_SIZE = 30
WINDOW_SIZE = GRID_SIZE * CELL_SIZE
FPS = 10

# Cores
BLACK = (0, 0, 0)
WHITE = (200, 200, 200)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
DARK_GREEN = (0, 155, 0)

class Direction(Enum):
    """Enum para representar as direcoes possiveis da cobra"""
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

class SnakeGame:
    def __init__(self, render_mode=True):
        """
        Inicializa o jogo da cobra
        
        Args:
            render_mode (bool): Se True, mostra a janela grafica
        """
        self.render_mode = render_mode
        self.grid_size = GRID_SIZE
        self.screen = None
        self.clock = None
        self.font = None

        if render_mode:
            pygame.init()
            self.screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
            pygame.display.set_caption("Snake RL")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 36)
        
        self.reset()
    
    def set_render_mode(self, render_mode):
        """
        Ativa ou desativa o modo de renderizacao dinamicamente
        
        Args:
            render_mode (bool): Novo modo de renderizacao
        """
        if render_mode and not self.render_mode:
            # Ativando renderizacao
            if not pygame.get_init():
                pygame.init()
            self.screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
            pygame.display.set_caption("Snake RL")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 36)
            self.render_mode = True
        elif not render_mode and self.render_mode:
            # Desativando renderizacao
            pygame.quit()
            self.screen = None
            self.clock = None
            self.font = None
            self.render_mode = False

    def reset(self):
        """
        Reinicia o jogo para o estado inicial
        
        Returns:
            numpy.array: Estado inicial do jogo
        """
        self.snake = deque()
        start_x = self.grid_size // 2
        start_y = self.grid_size // 2
        self.snake.append((start_x, start_y))
        self.direction = random.choice(list(Direction))
        self.food = self._generate_food()
        self.score = 0
        self.steps_without_food = 0
        self.done = False
        return self.get_state()
    
    def _generate_food(self):
        """
        Gera uma nova comida em posicao aleatoria nao ocupada pela cobra
        
        Returns:
            tuple: (x, y) posicao da comida
        """
        while True:
            food = (
                random.randint(0, self.grid_size - 1),
                random.randint(0, self.grid_size - 1)
            )
            if food not in self.snake:
                return food
    
    def _get_new_direction(self, action):
        """
        Calcula nova direcao baseado na acao
        
        Args:
            action (int): 0=frente, 1=esquerda, 2=direita
        
        Returns:
            Direction: Nova direcao
        """
        directions = list(Direction)
        current_index = directions.index(self.direction)
        
        if action == 0:  # Frente
            return self.direction
        elif action == 1:  # Esquerda
            return directions[(current_index - 1) % 4]
        elif action == 2:  # Direita
            return directions[(current_index + 1) % 4]

    def _get_next_head(self):
        """
        Calcula a proxima posicao da cabeca da cobra
        
        Returns:
            tuple: (x, y) proxima posicao
        """
        head = self.snake[0]
        if self.direction == Direction.UP:
            return (head[0], head[1] - 1)
        elif self.direction == Direction.RIGHT:
            return (head[0] + 1, head[1])
        elif self.direction == Direction.DOWN:
            return (head[0], head[1] + 1)
        elif self.direction == Direction.LEFT:
            return (head[0] - 1, head[1])

    def _check_collision(self, head):
        """
        Verifica se houve colisao com paredes ou corpo
        
        Args:
            head (tuple): Posicao da cabeca
        
        Returns:
            bool: True se houve colisao
        """
        if head[0] < 0 or head[0] >= self.grid_size or head[1] < 0 or head[1] >= self.grid_size:
            return True
        if head in list(self.snake)[1:]:
            return True
        return False
    
    def step(self, action):
        """
        Executa um passo do jogo baseado na acao
        
        Args:
            action (int): 0=frente, 1=esquerda, 2=direita
        
        Returns:
            tuple: (state, reward, done, score)
        """
        # Processa eventos do pygame (se estiver renderizando)
        if self.render_mode and self.screen:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()
        
        self.direction = self._get_new_direction(action)
        new_head = self._get_next_head()
        reward = -0.1
        
        if new_head == self.food:
            self.snake.appendleft(new_head)
            self.score += 1
            reward = 10
            self.food = self._generate_food()
            self.steps_without_food = 0
        else: 
            self.snake.appendleft(new_head)
            self.snake.pop()
            self.steps_without_food += 1
        
        if self._check_collision(new_head) or self.steps_without_food > 100:
            self.done = True
            reward = -10
        
        if self.render_mode and self.screen:
            self.render()
        
        return self.get_state(), reward, self.done, self.score
    
    def get_state(self):
        """
        Retorna o estado atual do jogo como um vetor
        
        Returns:
            numpy.array: Vetor de estado
        """
        head = self.snake[0]
        food_dx = (self.food[0] - head[0]) / self.grid_size
        food_dy = (self.food[1] - head[1]) / self.grid_size

        dir_up = 1 if self.direction == Direction.UP else 0
        dir_right = 1 if self.direction == Direction.RIGHT else 0
        dir_down = 1 if self.direction == Direction.DOWN else 0
        dir_left = 1 if self.direction == Direction.LEFT else 0

        danger_up = 1 if self._check_collision((head[0], head[1] - 1)) else 0
        danger_right = 1 if self._check_collision((head[0] + 1, head[1])) else 0
        danger_down = 1 if self._check_collision((head[0], head[1] + 1)) else 0
        danger_left = 1 if self._check_collision((head[0] - 1, head[1])) else 0

        state = np.array([
            food_dx, food_dy,
            dir_up, dir_right, dir_down, dir_left,
            danger_up, danger_right, danger_down, danger_left
        ], dtype=np.float32)
        return state
    
    def render(self):
        """Desenha o jogo na tela"""
        if not self.render_mode or not self.screen:
            return
        
        self.screen.fill(BLACK)

        # Desenha grid
        for x in range(0, WINDOW_SIZE, CELL_SIZE):
            pygame.draw.line(self.screen, WHITE, (x, 0), (x, WINDOW_SIZE))
        for y in range(0, WINDOW_SIZE, CELL_SIZE):
            pygame.draw.line(self.screen, WHITE, (0, y), (WINDOW_SIZE, y))
        
        # Desenha cobra
        for i, segment in enumerate(self.snake):
            rect = pygame.Rect(
                segment[0] * CELL_SIZE,
                segment[1] * CELL_SIZE,
                CELL_SIZE - 2,
                CELL_SIZE - 2
            )
            color = GREEN if i == 0 else DARK_GREEN
            pygame.draw.rect(self.screen, color, rect)
            pygame.draw.rect(self.screen, WHITE, rect, 1)
        
        # Desenha comida
        food_rect = pygame.Rect(
            self.food[0] * CELL_SIZE,
            self.food[1] * CELL_SIZE,
            CELL_SIZE - 2,
            CELL_SIZE - 2
        )
        pygame.draw.rect(self.screen, RED, food_rect)
        pygame.draw.rect(self.screen, WHITE, food_rect, 1)

        # Desenha pontuacao
        score_text = self.font.render(f"Score: {self.score}", True, WHITE)
        self.screen.blit(score_text, (10, 10))
        
        pygame.display.flip()
        self.clock.tick(FPS)

    def close(self):
        """Fecha o jogo"""
        if self.render_mode and pygame.get_init():
            pygame.quit()