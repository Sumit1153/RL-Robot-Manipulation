"""Train SAC with Hindsight Experience Replay (HER)."""
import os
from stable_baselines3 import SAC
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from robot_env import make_env

def train(total_timesteps=500_000):
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    env = Monitor(make_env())
    model = SAC(
        policy="MultiInputPolicy",
        env=env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs={
            "n_sampled_goal": 4,
            "goal_selection_strategy": "future",
        },
        learning_rate=1e-3,
        buffer_size=1_000_000,
        learning_starts=10_000,
        batch_size=256,
        tau=0.05,
        gamma=0.98,
        train_freq=(1, "step"),
        gradient_steps=1,
        verbose=1,
        tensorboard_log="logs/",
        device="auto",
        seed=42,
    )

    checkpoint = CheckpointCallback(
        save_freq=50_000,
        save_path="models/checkpoints/",
        name_prefix="fetch_sac_her",
    )

    print(f"Training {total_timesteps:,} timesteps on {model.device}...")
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=checkpoint,
            log_interval=10,
            tb_log_name="SAC_HER_Fetch",
        )
        model.save("models/fetch_sac_her")
        print("Training finished. Model saved to models/fetch_sac_her.zip")
    finally:
        env.close()

if __name__ == "__main__":
    train()
