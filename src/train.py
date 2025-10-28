# =========================
# src/train.py — Stable & Optimized DQN Training for Snake
# =========================
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
import pygame
import os
from collections import deque
from tqdm import trange
import time

# -------------------------
# Environment + Config
# -------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Using device: {DEVICE}")

# Training hyperparameters
NUM_EPISODES = 1000
MAX_STEPS_PER_EP = 200
TARGET_UPDATE_FREQ = 10
REPLAY_SIZE = 20000
BATCH_SIZE = 64
LR = 1e-4
GAMMA = 0.99
OPT_ITERS_PER_EPISODE = 4
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY_FRAC = 0.6
EPS_DECAY_PER_EP = (EPS_START - EPS_END) / (NUM_EPISODES * EPS_DECAY_FRAC)
SAVE_PATH = "snake_dqn.pth"

# -------------------------
# Snake Game Environment
# -------------------------
class SnakeGame:
    def __init__(self, width=10, height=10, render=False, max_steps=200):
        self.width = width
        self.height = height
        self.render_mode = render
        self.max_steps = max_steps
        if self.render_mode:
            pygame.init()
            self.cell_size = 40
            self.display = pygame.display.set_mode((self.width * self.cell_size, self.height * self.cell_size))
            pygame.display.set_caption("Snake AI")
        self.reset()

    def reset(self):
        self.snake = [[5, 5]]
        self.direction = [0, -1]
        self._spawn_food()
        self.score = 0
        self.done = False
        self.steps = 0
        return self.get_state()

    def _spawn_food(self):
        while True:
            x, y = np.random.randint(0, self.width), np.random.randint(0, self.height)
            if [x, y] not in self.snake:
                self.food = [x, y]
                break

    def step(self, action):
        dirs = [[0, -1], [0, 1], [-1, 0], [1, 0]]  # up, down, left, right
        self.direction = dirs[int(action)]
        head = self.snake[0]
        new_head = [head[0] + self.direction[0], head[1] + self.direction[1]]
        self.steps += 1

        reward = -0.01  # step penalty

        # Collision
        if (new_head in self.snake or
            new_head[0] < 0 or new_head[0] >= self.width or
            new_head[1] < 0 or new_head[1] >= self.height):
            self.done = True
            reward = -1.0
            if self.render_mode:
                self._render_once()
            return self.get_state(), reward, self.done, self.score

        # Move
        self.snake.insert(0, new_head)

        # Eat food
        if new_head == self.food:
            self.score += 1
            reward = +1.0
            self._spawn_food()
        else:
            self.snake.pop()

        # Reward shaping — encourage getting closer to food
        old_dist = abs(head[0] - self.food[0]) + abs(head[1] - self.food[1])
        new_dist = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])
        if new_dist < old_dist:
            reward += 0.1

        if self.steps >= self.max_steps:
            self.done = True

        if self.render_mode:
            self._render_once()

        return self.get_state(), reward, self.done, self.score

    def _render_once(self):
        if not self.render_mode:
            return
        self.display.fill((0, 0, 0))
        cell = 40
        for (x, y) in self.snake:
            pygame.draw.rect(self.display, (0, 255, 0), (x * cell, y * cell, cell, cell))
        pygame.draw.rect(self.display, (255, 0, 0), (self.food[0] * cell, self.food[1] * cell, cell, cell))
        pygame.display.flip()

    def get_state(self):
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        return np.array([
            head_x / self.width,
            head_y / self.height,
            food_x / self.width,
            food_y / self.height,
            self.direction[0],
            self.direction[1]
        ], dtype=np.float32)

    def close(self):
        if self.render_mode:
            pygame.quit()

# -------------------------
# DQN Agent
# -------------------------
class DQNet(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.net(x)


class FastAgent:
    def __init__(self, state_dim=6, action_dim=4, gamma=0.99, lr=1e-4):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = 1.0
        self.memory = deque(maxlen=REPLAY_SIZE)
        self.batch_size = BATCH_SIZE

        self.policy = DQNet(state_dim, action_dim).to(DEVICE)
        self.target = DQNet(state_dim, action_dim).to(DEVICE)
        self.target.load_state_dict(self.policy.state_dict())

        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        state_t = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            return self.policy(state_t).argmax().item()

    def act_greedy(self, state):
        """Greedy selection for testing (no exploration)"""
        state_t = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            return self.policy(state_t).argmax().item()

    def store(self, transition):
        self.memory.append(transition)

    def optimize(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(states, dtype=torch.float32, device=DEVICE)
        actions = torch.tensor(actions, dtype=torch.long, device=DEVICE)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=DEVICE)
        next_states = torch.tensor(next_states, dtype=torch.float32, device=DEVICE)
        dones = torch.tensor(dones, dtype=torch.float32, device=DEVICE)

        q_values = self.policy(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # ✅ Corrected target calculation (uses dones)
        with torch.no_grad():
            next_actions = self.policy(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target(next_states).gather(1, next_actions).squeeze(1)
            target_q = rewards + self.gamma * next_q * (1 - dones)

        loss = self.loss_fn(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()

    def update_target(self):
        self.target.load_state_dict(self.policy.state_dict())

# -------------------------
# Training Function
# -------------------------
def train_dqn():
    env = SnakeGame(render=False)
    agent = FastAgent(state_dim=6, action_dim=4)
    eps_start, eps_end = EPS_START, EPS_END
    eps_decay = EPS_DECAY_PER_EP
    agent.epsilon = eps_start

    print("\n🚀 Starting DQN training...\n")
    for ep in trange(1, NUM_EPISODES + 1):
        state = env.reset()
        done = False
        total_reward = 0

        while not done:
            action = agent.act(state)
            next_state, reward, done, score = env.step(action)
            agent.store((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward

        for _ in range(OPT_ITERS_PER_EPISODE):
            agent.optimize()

        if ep % TARGET_UPDATE_FREQ == 0:
            agent.update_target()

        agent.epsilon = max(eps_end, agent.epsilon - eps_decay)
        print(f"Ep {ep:03d}/{NUM_EPISODES} | Score: {score} | Reward: {total_reward:.2f} | eps: {agent.epsilon:.3f}")

    print(f"\n✅ Training complete. Model saved → {SAVE_PATH}\n")
    torch.save(agent.policy.state_dict(), SAVE_PATH)
    env.close()
    return agent

# -------------------------
# Visual Test
# -------------------------
def visual_test(agent, episodes=5, render=True):
    print("\n🎮 Running visual test...")
    test_env = SnakeGame(render=render, max_steps=MAX_STEPS_PER_EP)
    agent.epsilon = 0.0
    scores = []
    for ep in range(1, episodes + 1):
        state = test_env.reset()
        done = False
        score = 0
        while not done:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.quit()
                    raise SystemExit()
            action = agent.act_greedy(state)
            next_state, _, done, score = test_env.step(action)
            state = next_state
            time.sleep(0.03)
        scores.append(score)
        print(f"🎯 Test Ep {ep}: Score = {score}")
        time.sleep(0.5)
    test_env.close()
    avg_score = np.mean(scores)
    print(f"\n🏁 Average Test Score over {episodes} episodes: {avg_score:.2f}")

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    agent = train_dqn()
    agent.policy.eval()
    visual_test(agent, episodes=3, render=True)
