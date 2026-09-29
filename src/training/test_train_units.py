"""Checks for the detector trainer's options (src/training/train_units.py).
Run: python -m src.training.test_train_units"""
from src.training.train_units import fine_tune


def test_a_given_learning_rate_names_the_optimizer_too():
    assert fine_tune(0.002) == {"lr0": 0.002, "optimizer": "SGD"}  # 'optimizer=auto' ignores lr0 and picks its own
    assert fine_tune(None) == {}


if __name__ == "__main__":
    test_a_given_learning_rate_names_the_optimizer_too()
    print("ok  test_a_given_learning_rate_names_the_optimizer_too")
