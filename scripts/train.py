from pathlib import Path
import sys

# Add project root to Python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from src.envs.hvac_env import HVACEnv


def make_env(seed):
    def _init():
        return HVACEnv(seed=seed)
    return _init


def main():
    train_seeds = [11, 22, 33, 44, 55, 66, 77, 88]
    env = DummyVecEnv([make_env(seed) for seed in train_seeds])

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        ent_coef=0.01,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
    )

    model.learn(total_timesteps=1_000_000)

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    model.save(models_dir / "ppo_hvac_multiseed_1m")


if __name__ == "__main__":
    main()