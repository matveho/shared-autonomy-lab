"""Run the classroom simulation. Read this loop first."""
from runtime import ensure_environment
ensure_environment()

import argparse
import time
import numpy as np
from config import EpisodeConfig, MODEL_PATHS
from controller import get_action
from simulation import Environment
from shared_control import SharedControl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--require-policy', action='store_true')
    args = parser.parse_args()
    environment = Environment(config=EpisodeConfig(seed=args.seed))
    observation = environment.reset()
    policy = None
    missing = [p.name for p in MODEL_PATHS if not p.is_file()]
    if missing:
        message = 'Policies unavailable. See models/README.md.'
        if args.require_policy:
            raise SystemExit(message + ' Missing: ' + ', '.join(missing))
        print(message)
    else:
        from policy import ACTEnsemble
        policy = ACTEnsemble(MODEL_PATHS)
        message = 'Trained ensemble loaded on CPU'
    if args.check:
        result = environment.step(get_action(set(), active=False))
        print('Simulator initialized and stepped:', result.status.value)
        if policy:
            start = time.perf_counter()
            print('CPU inference:', policy.predict(result.observation))
            print('Inference milliseconds:', (time.perf_counter()-start)*1000)
        return
    from interface import Interface
    interface = Interface(environment)
    interface.message = message
    interface.policy_available = policy is not None
    interface.assistance = policy is not None
    shared = SharedControl()
    status, finished = 'ready', False
    dt = environment.config.control_limits.control_dt
    try:
        while interface.poll():
            started = time.monotonic()
            if interface.reset_requested:
                observation = environment.reset(seed=args.seed)
                interface.attach(environment)
                interface.reset_requested = False
                shared.reset()
                if policy:
                    policy.reset()
                status, finished = 'ready', False
            observation = environment.get_observation()
            human_action = get_action(interface.keys, interface.active and not finished)
            policy_action, uncertainty = None, None
            if human_action.active and interface.assistance and policy:
                try:
                    prediction = policy.predict(observation)
                    policy_action, uncertainty = prediction['action'], prediction['uncertainty']
                    if not np.isfinite(np.r_[policy_action, uncertainty]).all():
                        raise ValueError('Nonfinite prediction')
                except (ValueError, RuntimeError) as error:
                    interface.active = False
                    human_action = get_action(set(), False)
                    policy_action = None
                    interface.message = 'Policy stopped: ' + str(error)
            elif policy:
                policy.reset()
            shared.weight = interface.requested_alpha
            shared.override_enabled = interface.override_enabled
            shared.mode = interface.mode
            try:
                command = shared.combine_actions(human_action, policy_action, dt, observation)
            except (ValueError, TypeError) as error:
                interface.active = False
                interface.message = "Control stopped: " + str(error)
                command = get_action(set(), False)
            if command.active:
                result = environment.step(command)
                observation, status, finished = result.observation, result.status.value, result.done
                if finished:
                    environment.hold()
                    interface.active = False
            else:
                environment.hold()
                status = status if finished else 'hold'
            interface.update(environment, observation, human_action.as_vector(), policy_action,
                             command.as_vector(), uncertainty, status, shared.telemetry)
            time.sleep(max(0, dt - (time.monotonic() - started)))
    finally:
        environment.hold()
        interface.close()
        environment.close()


if __name__ == '__main__':
    main()
