# =========================
# test.py — Visual Test for Trained Snake AI
# =========================
import torch
import time
import numpy as np
from train import SnakeGame, FastAgent as DQNAgent  # ✅ Import from train.py

MODEL_PATH = "snake_dqn.pth"  # Path to your saved model

# --- Config ---
TEST_EPISODES = 5
RENDER = True

# --- Create environment ---
env = SnakeGame(render=RENDER)
state_size = len(env.reset())     # Automatically detect state size
action_size = 4                   # up, down, left, right

# --- Initialize DQN Agent ---
agent = DQNAgent(state_size, action_size)

# --- Load trained model ---
try:
    checkpoint = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
    agent.policy.load_state_dict(checkpoint)
    agent.policy.eval()
    print(f"✅ DQN model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"⚠️ Error loading model: {e}")
    print("Using random weights instead.")

# --- Run visual test ---
print("\n🎮 Running visual test...\n")
total_scores = []

for episode in range(TEST_EPISODES):
    state = env.reset()
    done = False
    total_reward = 0

    while not done:
        action = agent.act_greedy(state)  # ✅ Greedy for evaluation
        next_state, reward, done, score = env.step(action)
        total_reward += reward
        state = next_state

        if RENDER:
            env._render_once()  # ✅ Fixed render function

    total_scores.append(score)
    print(f"🎯 Episode {episode + 1}: Score = {score}, Total Reward = {total_reward:.2f}")

env.close()
print(f"\n🏁 Average Score: {np.mean(total_scores):.2f}")
print("✅ Test complete.")
