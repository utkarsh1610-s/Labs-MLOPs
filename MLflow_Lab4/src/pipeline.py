"""Run every step in order: baselines -> tuning -> register + gate -> batch predict.

    python -m src.pipeline                 # full run, 30 Hyperopt trials
    python -m src.pipeline --max-evals 10  # quicker
"""
import argparse

from src import predict, register, train, tune
from src.config import SEED


def main(max_evals: int = 30, seed: int = SEED) -> dict:
    print("== 1/4 baselines")
    train.main(seed)
    print("\n== 2/4 hyperopt tuning")
    tune.main(max_evals, seed)
    print("\n== 3/4 register + promotion gate")
    result = register.main()
    print("\n== 4/4 batch inference")
    result["predictions"] = str(predict.score())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--max-evals", type=int, default=30)
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    main(a.max_evals, a.seed)
