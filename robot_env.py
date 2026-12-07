"""Environment factory for Fetch Pick-and-Place."""
import gymnasium as gym
import gymnasium_robotics  # registers Fetch environments

ENV_ID = "FetchPickAndPlace-v4"

def make_env(render_mode=None):
    return gym.make(ENV_ID, render_mode=render_mode)
