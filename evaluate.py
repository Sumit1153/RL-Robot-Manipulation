"""Evaluate a trained Fetch Pick-and-Place policy."""
import argparse
import os
import numpy as np
from stable_baselines3 import SAC
from robot_env import make_env

MODEL_PATH = "models/fetch_sac_her.zip"

def evaluate(episodes=5, render=True):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Train first with: python main.py train"
        )

    env = make_env(render_mode="human" if render else None)
    model = SAC.load("models/fetch_sac_her", device="auto")
    successes = 0

    try:
        for episode in range(episodes):
            obs, info = env.reset()
            episode_reward = 0.0
            for step in range(1000):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += float(reward)

                # Fetch environments expose success in info.
                if info.get("is_success", 0.0) > 0.5:
                    successes += 1
                    break
                if terminated or truncated:
                    break

            print(
                f"Episode {episode + 1}/{episodes} | "
                f"reward={episode_reward:.2f} | "
                f"success={bool(info.get('is_success', 0.0) > 0.5)}"
            )
    finally:
        env.close()

    print(f"Successes: {successes}/{episodes}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    evaluate(args.episodes, render=not args.no_render)
