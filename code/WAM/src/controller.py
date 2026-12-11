"""Receding-horizon GT controller. Each call must contain a fresh observation.

The caller owns the simulator and supplies its *current* GT and rendered RGB.
This module never advances a recorded video as if it were a new viewpoint.
"""
from dataclasses import asdict
from copy import deepcopy

import torch

from .planner import GroupObservationPlanner, PlannerConfig
from .data import build_gt_inputs


class GTController:
    def __init__(self, model=None, planner_config=None, candidate_count=4,
                 sampling_steps=10, include_feedback=False):
        self.model = model
        self.planner = GroupObservationPlanner(planner_config or PlannerConfig())
        self.candidate_count = int(candidate_count)
        self.sampling_steps = int(sampling_steps)
        self.include_feedback = bool(include_feedback)
        if self.candidate_count < 1 or self.sampling_steps < 1:
            raise ValueError('Candidate count and sampling steps must be positive')
        self._history = []

    def reset(self):
        """Start a new episode; never carry member history across scenes."""
        self._history.clear()

    @torch.no_grad()
    def observe(self, frame, metadata, rgb_current=None, *, generator=None):
        """Accept one measured simulator-GT row and its newly rendered RGB.

        The model receives no future row, image, expert action or target route.
        A learned policy requires RGB from the supplied observer viewpoint.
        This API does not request or start a simulator.
        """
        if self.model is not None and rgb_current is None:
            raise ValueError('WAM observe requires freshly rendered current RGB')
        config = self.model.config if self.model is not None else None
        length = config.history_frames if config else 10
        horizon = config.horizon if config else 8
        size = config.image_size if config else 64
        history = [*self._history, deepcopy(frame)]
        inputs, identities = build_gt_inputs(history, metadata,
            history_frames_count=length, horizon=horizon,
            image_size=size, rgb_current=rgb_current)
        device = next(self.model.parameters()).device if self.model is not None else torch.device('cpu')
        batched = {key: value.unsqueeze(0).to(device) for key, value in inputs.items()}
        result = self.step(batched, generator=generator)
        result['member_ids'] = identities
        result['frame_idx'] = frame['frame_idx']
        self._history = history[-(length + 1):]
        return result

    @torch.no_grad()
    def step(self, inputs, *, generator=None):
        """Return an action chunk and its first action in metres / yaw degrees.

        ``inputs`` is a batched causal GT tensor dictionary, never a sample with
        labels. The output trajectory is a plan; execute only ``first_action``.
        """
        if 'inputs' in inputs or 'labels' in inputs or 'future_position' in inputs:
            raise ValueError('Pass only causal GT inputs, without future labels')
        horizon = inputs['future_dt'].shape[-1]
        sources = []
        candidates = []
        if self.model is not None:
            self.model.eval()
            generated = self.model.sample_actions(inputs,
                candidate_count=self.candidate_count, steps=self.sampling_steps,
                generator=generator)
            candidates.append(generated)
            sources.extend(['wam'] * generated.shape[1])
        if self.model is None or self.include_feedback:
            feedback = self.planner.feedback_candidates(inputs, horizon)
            candidates.append(feedback)
            sources.extend(['gt_cv_feedback'] * feedback.shape[1])
        result = self.planner.plan(inputs, torch.cat(candidates, dim=1))
        result['candidate_sources'] = sources
        result['selected_sources'] = [sources[i] for i in result['selected_index'].tolist()]
        result['input_source'] = 'current_and_past_simulator_gt'
        result['future_target_source'] = 'causal_gt_velocity_extrapolation'
        result['evaluation_semantics'] = 'geometric_projection_proxy'
        return result

    def configuration(self):
        return dict(planner=asdict(self.planner.config),
                    candidate_count=self.candidate_count,
                    sampling_steps=self.sampling_steps,
                    include_feedback=self.include_feedback,
                    policy='wam' if self.model is not None else 'gt_cv_feedback')


def run_closed_loop(environment, controller, max_steps=60, on_step=None):
    """Run an already initialized environment; never start or reset AirSim.

    Environment protocol:
      observe() -> (current_gt_frame, camera_metadata, fresh_rgb_or_none)
      step(first_action_numpy) -> bool (True when the episode terminates)

    ``step`` owns advancing targets/observer and obtaining new sensor data. A
    recorded image cannot stand in for a render after changing observer pose.
    No target-route or future-frame accessor is available to the controller.
    """
    if isinstance(max_steps, bool) or int(max_steps) < 1:
        raise ValueError('max_steps must be positive')
    controller.reset()
    records = []
    for index in range(int(max_steps)):
        frame, metadata, rgb = environment.observe()
        decision = controller.observe(frame, metadata, rgb)
        action = decision['first_action'][0].detach().cpu().numpy().copy()
        record = dict(step=index, frame_idx=frame['frame_idx'],
            action=action.tolist(), selected_source=decision['selected_sources'][0],
            member_ids=decision['member_ids'],
            input_source=decision['input_source'])
        terminated = bool(environment.step(action))
        record['terminated'] = terminated
        records.append(record)
        if on_step is not None:
            on_step(record)
        if terminated:
            break
    return records
