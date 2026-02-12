import pygame
import numpy as np
import random
import sys

# Налаштування
GRID_SIZE = 10
CELL_SIZE = 60
WIDTH, HEIGHT = GRID_SIZE * CELL_SIZE, GRID_SIZE * CELL_SIZE

class MazeGame:
    def __init__(self):
        self.reset()
        # Малюємо стіни лабіринту (координати стін)
        self.walls = [
            (0, 1), (1, 1), (2, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1),
            (8, 2), (8, 3), (8, 4), (8, 5), (8, 6), (8, 7), (8, 8),
            (2, 2), (2, 3), (2, 4), (2, 5), (2, 6),
            (4, 3), (4, 4), (4, 5), (4, 6), (4, 7), (4, 8),
            (6, 3), (6, 4), (6, 5)
        ]

    def reset(self):
        self.player_pos = [0, 0]
        self.goal_pos = [9, 9]
        return (self.player_pos[0], self.player_pos[1])

    def step(self, action):
        old_pos = list(self.player_pos)
        # Рух
        if action == 0 and self.player_pos[0] > 0: self.player_pos[0] -= 1
        elif action == 1 and self.player_pos[0] < GRID_SIZE - 1: self.player_pos[0] += 1
        elif action == 2 and self.player_pos[1] > 0: self.player_pos[1] -= 1
        elif action == 3 and self.player_pos[1] < GRID_SIZE - 1: self.player_pos[1] += 1

        # Якщо врізався у стіну - повертаємо назад
        if tuple(self.player_pos) in self.walls:
            self.player_pos = old_pos
            return tuple(self.player_pos), -5, False # Штраф за удар об стіну

        state = tuple(self.player_pos)
        if self.player_pos == self.goal_pos:
            return state, 100, True # Велика нагорода за вихід
        
        return state, -1, False # Штраф за час

class QLearningAgent:
    def __init__(self):
        self.q_table = np.zeros((GRID_SIZE, GRID_SIZE, 4))
        self.lr = 0.2
        self.gamma = 0.95
        self.epsilon = 0.2

    def choose_action(self, state):
        if random.uniform(0, 1) < self.epsilon:
            return random.randint(0, 3)
        return np.argmax(self.q_table[state[0], state[1]])

    def learn(self, state, action, reward, next_state):
        old_value = self.q_table[state[0], state[1], action]
        next_max = np.max(self.q_table[next_state[0], next_state[1]])
        self.q_table[state[0], state[1], action] = (1 - self.lr) * old_value + self.lr * (reward + self.gamma * next_max)

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    game = MazeGame()
    agent = QLearningAgent()
    clock = pygame.time.Clock()

    for episode in range(500): # Треба більше спроб для великого лабіринту
        state = game.reset()
        done = False
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT: pygame.quit(); sys.exit()

            action = agent.choose_action(state)
            next_state, reward, done = game.step(action)
            agent.learn(state, action, reward, next_state)
            state = next_state

            # Малювання
            screen.fill((255, 255, 255))
            for i in range(GRID_SIZE):
                for j in range(GRID_SIZE):
                    rect = (j*CELL_SIZE, i*CELL_SIZE, CELL_SIZE, CELL_SIZE)
                    if (i, j) in game.walls:
                        pygame.draw.rect(screen, (50, 50, 50), rect) # Стіни
                    else:
                        pygame.draw.rect(screen, (230, 230, 230), rect, 1)
            
            pygame.draw.circle(screen, (255, 215, 0), (9*CELL_SIZE+30, 9*CELL_SIZE+30), 20) # Золото
            pygame.draw.rect(screen, (0, 0, 255), (state[1]*CELL_SIZE+10, state[0]*CELL_SIZE+10, 40, 40)) # Агент
            
            pygame.display.flip()
            clock.tick(120) # Швидко вчимося (можна поставити 30, щоб бачити краще)

    pygame.quit()

if __name__ == "__main__":
    main()