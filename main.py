"""Quick launcher for the RL Robot Manipulation project."""
import argparse
from train import train
from evaluate import evaluate

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["train", "test"], nargs="?", default="train")
parser.add_argument("--timesteps", type=int, default=500_000)
parser.add_argument("--episodes", type=int, default=5)
args = parser.parse_args()

if args.mode == "train":
    train(total_timesteps=args.timesteps)
else:
    evaluate(episodes=args.episodes, render=True)
