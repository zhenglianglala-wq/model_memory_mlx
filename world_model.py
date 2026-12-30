"""Learn action-conditioned dynamics, then use the learned model for planning."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

ACTIONS = (-1.0, 0.0, 1.0)


def environment(state, action):
    position, velocity = np.moveaxis(state, -1, 0)
    next_velocity = 0.83 * velocity + 0.21 * action - 0.09 * np.sin(position)
    return np.stack([position + next_velocity, next_velocity], axis=-1)


def features(state, action):
    position, velocity = np.moveaxis(state, -1, 0)
    return np.stack(
        [position, velocity, position ** 3, np.broadcast_to(action, position.shape),
         np.ones_like(position)], axis=-1,
    )


def collect(seed, count, horizon):
    rng = np.random.default_rng(seed)
    initial = rng.uniform((-1.8, -0.45), (1.8, 0.45), size=(count, 2))
    states = [initial]
    actions = rng.choice(ACTIONS, size=(count, horizon))
    for step in range(horizon):
        states.append(environment(states[-1], actions[:, step]))
    return np.stack(states, axis=1), actions


def fit(trajectories, actions, use_actions=True):
    controls = actions if use_actions else np.zeros_like(actions)
    inputs = features(trajectories[:, :-1], controls).reshape(-1, 5)
    targets = trajectories[:, 1:].reshape(-1, 2)
    weights = np.linalg.lstsq(inputs, targets, rcond=None)[0]

    def predict(states, controls):
        return features(states, controls if use_actions else 0.0) @ weights

    return predict


def rollout(predict, initial, controls):
    state = initial
    for step in range(controls.shape[1]):
        state = predict(state, controls[:, step])
    return state


def plan(predict, state, goal, sequences):
    initial = np.broadcast_to(state, (len(sequences), 2))
    future = rollout(predict, initial, sequences)
    loss = ((future[:, 0] - goal) ** 2 + 0.4 * future[:, 1] ** 2
            + 0.008 * np.sum(sequences ** 2, axis=1))
    return sequences[np.argmin(loss), 0]


def evaluate_controller(predict, starts, goal=1.25):
    sequences = np.asarray(list(itertools.product(ACTIONS, repeat=5)))
    final_states = []
    for start in starts:
        state = start
        for _ in range(15):
            state = environment(state, plan(predict, state, goal, sequences))
        final_states.append(state)
    final_states = np.asarray(final_states)
    error = np.abs(final_states[:, 0] - goal)
    success = (error < 0.15) & (np.abs(final_states[:, 1]) < 0.15)
    return {"successes": int(success.sum()), "trials": len(starts),
            "mean_final_position_error": float(error.mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train, train_actions = collect(seed=17, count=96, horizon=12)
    test, test_actions = collect(seed=91, count=40, horizon=12)
    learned = fit(train, train_actions)
    action_blind = fit(train, train_actions, use_actions=False)

    def hold_state(state, action):
        return state

    results = {}
    for name, predict in (
        ("hold_state", hold_state), ("action_blind", action_blind), ("learned_dynamics", learned)
    ):
        errors = {}
        for steps in (1, 3, 5, 10):
            estimate = rollout(predict, test[:, 0], test_actions[:, :steps])
            errors[steps] = float(np.sqrt(np.mean((estimate - test[:, steps]) ** 2)))
        results[name] = {
            "state_rmse": errors,
            "controller": evaluate_controller(predict, test[:, 0]),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
