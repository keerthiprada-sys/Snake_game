import pygame
import torch
import torch.nn as nn
import numpy as np
import random
import os

# =========================================================
#                  🐍 GAME ENVIRONMENT
# =========================================================
class SnakeGame:
    def __init__(self, w=200, h=200, block_size=20):
        self.w, self.h, self.block_size = w, h, block_size
        self.reset()

    def reset(self):
        self.snake = [(self.w // 2, self.h // 2)]
        self.direction = random.choice(['UP', 'DOWN', 'LEFT', 'RIGHT'])
        self._place_food()
        self.score = 0
        return self.get_state()

    def _place_food(self):
        self.food = (random.randrange(0, self.w // self.block_size) * self.block_size,
                     random.randrange(0, self.h // self.block_size) * self.block_size)
        if self.food in self.snake:
            self._place_food()

    def get_state(self):
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        return np.array([
            (food_x - head_x) / self.w,
            (food_y - head_y) / self.h,
            int(self.direction == 'UP'),
            int(self.direction == 'DOWN'),
            int(self.direction == 'LEFT'),
            int(self.direction == 'RIGHT')
        ], dtype=np.float32)

    def step(self, action):
        directions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        self.direction = directions[action]
        x, y = self.snake[0]

        if self.direction == 'UP': y -= self.block_size
        elif self.direction == 'DOWN': y += self.block_size
        elif self.direction == 'LEFT': x -= self.block_size
        elif self.direction == 'RIGHT': x += self.block_size

        self.snake.insert(0, (x, y))
        reward, done = 0, False

        # Collision check
        if x < 0 or x >= self.w or y < 0 or y >= self.h or len(self.snake) != len(set(self.snake)):
            done, reward = True, -10
        elif (x, y) == self.food:
            reward = 10
            self.score += 1
            self._place_food()
        else:
            self.snake.pop()
        return self.get_state(), reward, done

    def render(self, surface):
        surface.fill((15, 15, 15))
        # Snake
        for i, (x, y) in enumerate(self.snake):
            color = (0, 200 - i * 5, 0)
            pygame.draw.rect(surface, color, pygame.Rect(x + 1, y + 1, self.block_size - 2, self.block_size - 2))
        # Food (soft glow)
        for g in range(3):
            pygame.draw.rect(surface, (255, 80 - g * 20, 80 - g * 20),
                             pygame.Rect(self.food[0] - g, self.food[1] - g,
                                         self.block_size + 2 * g, self.block_size + 2 * g), 1)

# =========================================================
#                🧩 AGENTS: Q-Learning & DQN
# =========================================================

# ------------- Q-LEARNING (TABLE-BASED) -------------------
class QAgent:
    def __init__(self, n_actions=4, epsilon=0.2):
        self.q_table = {}
        self.n_actions = n_actions
        self.epsilon = epsilon
        self.alpha = 0.7
        self.gamma = 0.9

    def _discretize(self, state):
        return tuple((state * 10).astype(int))

    def act(self, state):
        s = self._discretize(state)
        if random.random() < self.epsilon or s not in self.q_table:
            return random.randint(0, self.n_actions - 1)
        return int(np.argmax(self.q_table[s]))

    def update(self, state, action, reward, next_state, done):
        s, ns = self._discretize(state), self._discretize(next_state)
        if s not in self.q_table:
            self.q_table[s] = np.zeros(self.n_actions)
        if ns not in self.q_table:
            self.q_table[ns] = np.zeros(self.n_actions)

        q_old = self.q_table[s][action]
        q_target = reward + (0 if done else self.gamma * np.max(self.q_table[ns]))
        self.q_table[s][action] = q_old + self.alpha * (q_target - q_old)


# ------------------ DQN (Neural Network) -------------------
class DQNet(nn.Module):
    
    def __init__(self, input_dim=6, hidden_dim=128, output_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    


    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self, model_path="snake_dqn.pth"):
        self.model = DQNet()  # initialize your current network
        if os.path.exists(model_path):
            try:
                # Load checkpoint
                checkpoint = torch.load(model_path, map_location="cpu")
                print("🧠 Saved model parameter shapes:")
                for name, param in checkpoint.items():
                    print(name, param.shape)

                print("\n🧩 Current model parameter shapes:")
                for name, param in self.model.state_dict().items():
                    print(name, param.shape)

                # Try loading the weights
                self.model.load_state_dict(checkpoint)
                print("✅ DQN model loaded successfully.")
            except Exception as e:
                print(f"⚠️ Error loading model: {e}. Using random weights.")
        else:
            print("⚠️ model.pth not found, using random weights.")

    def act(self, state):
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            return int(self.model(state_t).argmax().item())


    


# =========================================================
#                  🎮 SIDE-BY-SIDE VISUAL
# =========================================================
def compare_visual(q_agent, dqn_agent, episodes=5):
    pygame.init()
    screen = pygame.display.set_mode((900, 400))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 22, bold=True)

    for ep in range(episodes):
        q_game, dqn_game = SnakeGame(), SnakeGame()
        s1, s2 = q_game.reset(), dqn_game.reset()
        done1 = done2 = False

        while not (done1 and done2):
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    pygame.quit()
                    return

            if not done1:
                a1 = q_agent.act(s1)
                s1_next, r1, done1 = q_game.step(a1)
                q_agent.update(s1, a1, r1, s1_next, done1)
                s1 = s1_next

            if not done2:
                a2 = dqn_agent.act(s2)
                s2, _, done2 = dqn_game.step(a2)

            screen.fill((25, 25, 25))
            left, right = pygame.Surface((400, 400)), pygame.Surface((400, 400))
            q_game.render(left)
            dqn_game.render(right)

            screen.blit(left, (30, 0))
            screen.blit(right, (470, 0))
            screen.blit(font.render(f"Q-Learning | Score: {q_game.score}", True, (255, 255, 255)), (80, 365))
            screen.blit(font.render(f"DQN | Score: {dqn_game.score}", True, (255, 255, 255)), (540, 365))
            pygame.display.flip()
            clock.tick(15)

        print(f"Episode {ep + 1}: Q={q_game.score} | DQN={dqn_game.score}")

    pygame.quit()

# =========================================================
#                      🚀 RUN
# =========================================================
if __name__ == "__main__":
    q_agent = QAgent()
    dqn_agent = DQNAgent("model.pth")
    compare_visual(q_agent, dqn_agent, episodes=5)

