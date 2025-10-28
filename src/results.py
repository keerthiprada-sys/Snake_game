import pandas as pd
import matplotlib.pyplot as plt

# Load your data
data = pd.read_csv("training_results.csv")

data["Smoothed_Score"] = data["Score"].ewm(span=10, adjust=False).mean()

plt.figure(figsize=(8, 5))
plt.plot(data["Episode"], data["Score"], alpha=0.3, label="Raw Score")
plt.plot(data["Episode"], data["Smoothed_Score"], color='red', label="Smoothed (EMA)")
plt.title("Episode vs Score (Smoothed)")
plt.xlabel("Episode")
plt.ylabel("Score")
plt.legend()
plt.grid(True)
plt.savefig("episode_vs_score_smooth.png")
plt.show()

# Plot Loss vs Episodes (if available)
if "Loss" in data.columns:
    plt.figure(figsize=(8, 5))
    plt.plot(data["Episode"], data["Loss"], color='orange')
    plt.title("Episode vs Loss")
    plt.xlabel("Episode")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig("episode_vs_loss.png")
    plt.show()
    
plt.savefig("episode_vs_score.png")
plt.savefig("episode_vs_loss.png")
