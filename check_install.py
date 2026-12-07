"""Check that the project dependencies and Fetch environment work."""
import gymnasium as gym
import gymnasium_robotics
import mujoco
import torch
import stable_baselines3
from robot_env import make_env

print("PyTorch:", torch.__version__)
print("Gymnasium:", gym.__version__)
print("MuJoCo:", mujoco.__version__)
print("Stable-Baselines3:", stable_baselines3.__version__)

env = make_env()
obs, info = env.reset(seed=42)
print("Environment:", env.spec.id)
print("Observation keys:", list(obs.keys()))
print("Action space:", env.action_space)
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)
print("One environment step: OK")
env.close()
print("Installation check passed.")
