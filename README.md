# RL Robot Manipulation – Fetch Pick-and-Place

Train a simulated Fetch robotic arm to pick up a cube and move it to a target using **Soft Actor-Critic (SAC)** with **Hindsight Experience Replay (HER)**.

## Requirements

- Python 3.10–3.12 recommended
- Windows, Linux, or macOS (MuJoCo rendering support depends on your graphics setup)
- The project uses `FetchPickAndPlace-v4`.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If your existing virtual environment already has these packages, you can skip installation and run the check.

## Verify installation

```powershell
python check_install.py
```

## Train

```powershell
python main.py train
```

For a quick smoke-test run (not enough to expect a good policy):

```powershell
python main.py train --timesteps 20000
```

For longer training:

```powershell
python main.py train --timesteps 500000
```

The final model is saved to `models/fetch_sac_her.zip`. Checkpoints are saved under `models/checkpoints/`.

## Evaluate and visualize

After training:

```powershell
python main.py test --episodes 5
```

Or:

```powershell
python evaluate.py --episodes 5
```

## TensorBoard

In another terminal:

```powershell
tensorboard --logdir logs
```

Open the local address printed by TensorBoard in your browser.

## Project structure

```text
RL_Robot_Manipulation_Complete/
├── main.py
├── robot_env.py
├── train.py
├── evaluate.py
├── check_install.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
└── logs/
```

## Important notes

- A successful script run is not the same as a successful learned manipulation policy.
- The 20,000-step run only checks that training starts; meaningful pick-and-place performance generally needs substantially more training and evaluation.
- Training on CPU can take a long time. The code automatically selects CUDA when available.
- This project is a simulation, not control software for a physical robot.
- The default environment uses a goal-conditioned observation dictionary, so SAC uses `MultiInputPolicy` and HER replay.
