"""Inference controllers adapted from G3 final coding.ipynb (FloodSim)."""
from pathlib import Path
import pickle
import random

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO, A2C
from flood_env import FloodSim

MODEL_DIR = Path(__file__).resolve().parent / "models"
CONTROLLERS = ("Baseline", "SARSA", "PPO", "DQN", "A2C")


class DQN(nn.Module):
    # Exact network architecture from the group notebook.
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 25), nn.ReLU(),
            nn.Linear(25, 40), nn.ReLU(),
            nn.Linear(40, 30), nn.ReLU(),
            nn.Linear(30, action_dim),
        )

    def forward(self, x):
        return self.net(x)


def baseline_policy(obs, env):
    pump_num = env.step_count % 4
    mode = 2 if env.water_l > env.safe_h else (1 if env.water_l > env.safe_h / 2 else 0)
    return pump_num * 5 + mode


def sarsa_view(obs, env, use_mask):
    water = float(obs[0]) * env.water_h
    rain = float(obs[1]) * 100
    tank = float(obs[3])
    clean_tank = int(obs[5])
    clean_outside = int(float(obs[6]) > env.safe_p / env.max_p)
    water_band = int(obs[2] == 0) + int(water >= 2 * env.safe_h)
    rain_band = int(rain >= 20) + int(rain >= 40)
    modes = obs[7:11]
    order = sorted(range(4), key=modes.__getitem__)
    pump_modes = tuple(round(float(modes[pump]) * 4) for pump in order)
    all_actions = np.arange(20)

    if not use_mask:
        tank_band = int(tank > 0) + int(tank >= 1)
        return (water_band, rain_band, tank_band, clean_tank, clean_outside) + pump_modes, order, all_actions

    water_band += int(water >= env.safe_h / 2)
    can_store = clean_outside and tank < 1
    state = (water_band, rain_band, int(can_store), clean_tank) + pump_modes
    if can_store:
        return state, order, all_actions

    tank_slots = [slot for slot, mode in enumerate(pump_modes) if mode >= 3]
    slots = tank_slots or range(4)
    allowed = np.array([slot * 5 + mode for slot in slots for mode in (0, 1, 2)])
    return state, order, allowed


def load_controller(name, env, seed=42):
    """Load a controller and return a callable policy(obs, env) -> int.

    Call once per simulation. Only load model files from trusted teammates.
    """
    if name not in CONTROLLERS:
        raise ValueError(f"Unknown controller: {name}")
    if name == "Baseline":
        return baseline_policy

    if env.observation_space.shape != (15,) or env.action_space.n != 20:
        raise ValueError("Expected 15 observation features and 20 discrete actions.")

    if name in ("PPO", "A2C"):
        cls = PPO if name == "PPO" else A2C
        path = MODEL_DIR / f"{name.lower()}_flood_model.zip"
        model = cls.load(str(path), device="cpu")
        if model.observation_space != env.observation_space or model.action_space != env.action_space:
            raise ValueError(f"{name} model spaces do not match FloodSim.")
        # Latest notebook uses stochastic PPO, deterministic A2C.
        # Seed CPU Torch sampling for repeatable sequential simulations.
        torch.manual_seed(seed)

        def sb3_policy(obs, current_env):
            action, _ = model.predict(obs, deterministic=(name == "A2C"))
            return int(np.asarray(action).item())

        return sb3_policy

    if name == "DQN":
        model = DQN(env.observation_space.shape[0], env.action_space.n)
        path = MODEL_DIR / "dqn_flood_model.pth"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()

        def dqn_policy(obs, current_env):
            with torch.inference_mode():
                x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                return int(model(x).argmax(dim=1).item())

        return dqn_policy

    # SARSA: this export contains the same Q-table and mask config as Colab.
    # Pickle can execute code; use only the file exported by your group.
    with (MODEL_DIR / "sarsa_q_table.pkl").open("rb") as f:
        saved = pickle.load(f)
    q_table = saved["q_table"]
    use_mask = saved["config"]["mask"]
    if not q_table:
        raise ValueError("SARSA Q-table is empty.")
    rng = random.Random(seed)
    unseen_values = np.zeros(env.action_space.n)

    def sarsa_policy(obs, current_env):
        state, order, allowed = sarsa_view(obs, current_env, use_mask)
        values = q_table.get(state, unseen_values)
        allowed_values = values[allowed]
        action = int(rng.choice(allowed[allowed_values == allowed_values.max()]))
        slot, mode = divmod(action, 5)
        return order[slot] * 5 + mode

    return sarsa_policy


if __name__ == "__main__":
    # Smoke test: actual inference and environment steps, not retraining.
    failures = []
    for name in CONTROLLERS:
        env = FloodSim(random_rain=True, sensor_noise=True)
        try:
            obs, _ = env.reset(seed=42)
            policy = load_controller(name, env, seed=42)
            steps = 0
            for _ in range(10):
                action = policy(obs, env)
                if not env.action_space.contains(action):
                    raise ValueError(f"Invalid action: {action}")
                obs, reward, terminated, truncated, info = env.step(action)
                steps += 1
                if terminated or truncated:
                    break
            print(f"{name}: OK ({steps} simulation steps)")
        except Exception as exc:
            failures.append(name)
            print(f"{name}: FAILED - {type(exc).__name__}: {exc}")
        finally:
            env.close()
    if failures:
        raise SystemExit("Failed controllers: " + ", ".join(failures))
    print("All five controllers passed the inference smoke test!")
