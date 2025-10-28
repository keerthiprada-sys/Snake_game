import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt

# --- CONFIG ---
GRID_SIZE = 10
EPISODES = 5000
ALPHA = 0.1        # learning rate
GAMMA = 0.9        # discount factor
EPSILON = 1.0      # exploration rate
EPSILON_DECAY = 0.999
EPSILON_MIN = 0.05

# --- ACTIONS ---
ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']

# --- ENVIRONMENT ---
class SnakeGame:
    def __init__(self):
        self.reset()

    def reset(self):
        self.snake = [(5, 5)]
        self.food = self._place_food()
        self.direction = random.choice(ACTIONS)
        self.done = False
        return self._get_state()

    def _place_food(self):
        while True:
            f = (random.randint(0, GRID_SIZE - 1), random.randint(0, GRID_SIZE - 1))
            if f not in self.snake:
                return f

    def _get_state(self):
        head = self.snake[0]
        food = self.food
        return (head[0], head[1], food[0], food[1], self.direction)

    def step(self, action):
        x, y = self.snake[0]
        if action == 'UP': y -= 1
        elif action == 'DOWN': y += 1
        elif action == 'LEFT': x -= 1
        elif action == 'RIGHT': x += 1

        new_head = (x, y)
        reward = 0
        self.done = False

        if (
            x < 0 or x >= GRID_SIZE or
            y < 0 or y >= GRID_SIZE or
            new_head in self.snake
        ):
            self.done = True
            reward = -10
        elif new_head == self.food:
            self.snake.insert(0, new_head)
            self.food = self._place_food()
            reward = 10
        else:
            self.snake.insert(0, new_head)
            self.snake.pop()
            reward = -1

        self.direction = action
        return self._get_state(), reward, self.done

# --- Q-LEARNING AGENT ---
class QLearningAgent:
    def __init__(self):
        self.q_table = {}
    
    def get_qs(self, state):
        return self.q_table.get(state, np.zeros(len(ACTIONS)))
    
    def choose_action(self, state, epsilon):
        if random.random() < epsilon:
            return random.choice(ACTIONS)
        qs = self.get_qs(state)
        return ACTIONS[np.argmax(qs)]
    
    def learn(self, state, action, reward, next_state):
        qs = self.get_qs(state)
        next_qs = self.get_qs(next_state)
        a = ACTIONS.index(action)
        qs[a] += ALPHA * (reward + GAMMA * np.max(next_qs) - qs[a])
        self.q_table[state] = qs

# --- TRAINING LOOP ---
env = SnakeGame()
agent = QLearningAgent()

episode_rewards = []

for ep in range(EPISODES):
    state = env.reset()
    total_reward = 0
    for t in range(200):  # limit steps
        action = agent.choose_action(state, EPSILON)
        next_state, reward, done = env.step(action)
        agent.learn(state, action, reward, next_state)
        state = next_state
        total_reward += reward
        if done:
            break

    EPSILON = max(EPSILON_MIN, EPSILON * EPSILON_DECAY)
    episode_rewards.append(total_reward)

    if ep % 500 == 0:
        avg = np.mean(episode_rewards[-100:])
        print(f"Episode {ep}, Avg Reward: {avg:.2f}, Epsilon: {EPSILON:.3f}")

# --- SAVE RESULTS ---
df = pd.DataFrame({
    "Episode": list(range(1, len(episode_rewards)+1)),
    "Score": episode_rewards
})
df.to_csv("qlearning_results.csv", index=False)
print("Saved training results to qlearning_results.csv")
window_size = 100
df["Smoothed_Score"] = df["Score"].rolling(window=window_size).mean()

# Plot
plt.figure(figsize=(10,6))
plt.plot(df["Episode"], df["Score"], label="Raw Rewards", alpha=0.3)
plt.plot(df["Episode"], df["Smoothed_Score"], label=f"Smoothed ({window_size}-episode avg)", linewidth=2, color='orange')

plt.title("Q-Learning Performance (Smoothed Curve)")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.legend()
plt.grid(True)
plt.show()
