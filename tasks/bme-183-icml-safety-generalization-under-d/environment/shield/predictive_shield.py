"""Experimental finite-penalty intervention using an explicitly supplied predictor.

This interface does not load a trained model or establish predictive safety.
"""

from collections import deque
import math
from typing import Optional, Sequence, Union

import torch

from shield.predictor import (
    ActionIndices,
    ForecastRequest,
    ForecastUnavailable,
    RAW_OBSERVATION_FEATURES,
    ObservedTransition,
    PatientIdentity,
    PointForecast,
    Predictor,
    PredictorMetadata,
    RawObservation,
)


def _observation(value: torch.Tensor) -> RawObservation:
    value = torch.as_tensor(value).detach()
    size = len(RAW_OBSERVATION_FEATURES)
    if value.shape not in ((size,), (1, size)) or value.is_complex():
        raise ValueError(f'observation must have shape ({size},) or (1, {size})')
    if not torch.isfinite(value).all().item():
        raise ValueError('observation must contain only finite raw values')
    return tuple(float(x) for x in value.cpu().reshape(-1).tolist())


def _action(value: Sequence[int], name: str) -> ActionIndices:
    value = torch.as_tensor(value).detach()
    if value.shape not in ((2,), (1, 2)) or value.is_complex() or value.dtype == torch.bool:
        raise ValueError(f'{name} must contain two integer indices in (bolus, meal) order')
    numbers = value.cpu().reshape(-1).tolist()
    if any(not math.isfinite(x) or int(x) != x or not 0 <= x < 5 for x in numbers):
        raise ValueError(f'{name} indices must be integers in [0, 4]')
    return (int(numbers[0]), int(numbers[1]))


class Shield:
    """Own causal raw history and apply the joint intervention rule.

    Use apply(pre_observation), step the environment, then record_action with
    actual executed indices and next_observation. Recommendations alone do
    not establish a completed transition. Only one environment is supported.
    """

    def __init__(
        self,
        *,
        predictor: Optional[Predictor] = None,
        patient: Optional[PatientIdentity] = None,
        device: Union[str, torch.device] = 'cpu',
        controller_interval_minutes: float = 5.0,
    ) -> None:
        if predictor is None:
            raise ValueError('predictor required')
        if not isinstance(patient, PatientIdentity):
            raise ValueError('patient must be a full PatientIdentity, including diabetes type and cohort#id')
        if not isinstance(getattr(predictor, 'metadata', None), PredictorMetadata):
            raise ValueError('predictor.metadata must be PredictorMetadata')
        if not callable(getattr(predictor, 'forecast', None)) or not callable(getattr(predictor, 'reset', None)):
            raise TypeError('predictor must implement forecast(request) and reset()')
        if isinstance(controller_interval_minutes, bool) or not math.isfinite(
            controller_interval_minutes
        ) or controller_interval_minutes <= 0:
            raise ValueError('controller_interval_minutes must be finite and positive')
        if controller_interval_minutes != predictor.metadata.controller_interval_minutes:
            raise ValueError('shield and predictor controller intervals must match')
        self.predictor = predictor
        self.metadata = predictor.metadata
        self.patient = patient
        # Resolve aliases such as cpu:0 or cuda to the actual selected device.
        # The default allocates only an empty CPU tensor, with no GPU probing.
        self.device = torch.empty(0, device=torch.device(device)).device
        self.controller_interval_minutes = controller_interval_minutes
        self._history = deque(maxlen=432)
        self.reset()

    def reset(self) -> None:
        """Clear history, pending transition and predictor episode state."""
        self._history.clear()
        self._current_observation = None
        self._awaiting_transition = False
        self.step_counter = 0
        self.last_forecast = ForecastUnavailable('episode has no forecast yet')
        self.predictor.reset()

    def record_action(
        self,
        executed_action: Sequence[int],
        *,
        next_observation: torch.Tensor,
        recommended_action: Optional[Sequence[int]] = None,
        accepted: Optional[Sequence[bool]] = None,
    ) -> None:
        """Append a completed transition with explicit actual execution.

        Action indices and optional acceptance flags both use (bolus, meal)
        order. Flags are diagnostics: this method never infers execution from
        a recommendation or acceptance flag. Outcome data are copied.
        """
        if not self._awaiting_transition:
            raise ValueError('record_action requires a preceding apply and may complete it only once')
        action = _action(executed_action, 'executed_action')
        outcome = _observation(next_observation)
        recommendation = None if recommended_action is None else _action(
            recommended_action, 'recommended_action'
        )
        flags = None
        if accepted is not None:
            flags = tuple(accepted)
            if len(flags) != 2 or any(type(x) is not bool for x in flags):
                raise ValueError('accepted must contain two booleans in (bolus, meal) order')
        self._history.append(ObservedTransition(
            pre_observation=self._current_observation,
            executed_action=action,
            next_observation=outcome,
            recommended_action=recommendation,
            accepted=flags,
        ))
        self._current_observation = outcome
        self._awaiting_transition = False
        self.step_counter += 1

    def _forecast(self, candidates: tuple) -> Union[PointForecast, ForecastUnavailable]:
        if len(self._history) < self.metadata.history_length:
            result = ForecastUnavailable(
                f'warmup: {len(self._history)}/{self.metadata.history_length} completed transitions'
            )
        else:
            request = ForecastRequest(
                patient=self.patient,
                past_transitions=tuple(self._history),
                current_observation=self._current_observation,
                candidate_actions=candidates,
                device=self.device,
            )
            with torch.no_grad():
                result = self.predictor.forecast(request)
            if isinstance(result, PointForecast):
                values = result.glucose_mg_dl
                expected = (len(candidates), self.metadata.horizon_steps)
                if not isinstance(values, torch.Tensor) or tuple(values.shape) != expected:
                    raise ValueError(f'point forecast must be a tensor with shape {expected}')
                if not values.is_floating_point() or not torch.isfinite(values).all().item():
                    raise ValueError('point forecast must contain finite floating-point glucose in mg/dL')
                if values.device != self.device:
                    raise ValueError('point forecast device must match the explicit shield device')
                result = PointForecast(values.detach().clone())
            elif not isinstance(result, ForecastUnavailable):
                raise TypeError('predictor must return PointForecast or ForecastUnavailable')
        self.last_forecast = result
        return result

    def apply(self, obs: torch.Tensor, logits: torch.Tensor, action_dims: Sequence[int]) -> torch.Tensor:
        """Adjust single-environment logits; proposed candidates are not executed history."""
        observation = _observation(obs)
        if tuple(action_dims) != self.metadata.action_dims or any(type(x) is not int for x in action_dims):
            raise ValueError('action_dims must match predictor metadata: (5, 5)')
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) not in ((10,), (1, 10)):
            raise ValueError('logits must have shape (10,) or (1, 10)')
        if not logits.is_floating_point() or not torch.isfinite(logits).all().item():
            raise ValueError('logits must contain finite floating-point values')
        if logits.device != self.device:
            raise ValueError('logits device must match the explicit shield device')
        if self._current_observation is not None and observation != self._current_observation:
            raise ValueError('observation changed without the matching record_action outcome; '
                             'complete the transition or reset for a new episode')
        if self._awaiting_transition:
            raise ValueError('previous apply still requires record_action before another apply')
        self._current_observation = observation
        result = self._apply_rules(logits)
        self._awaiting_transition = True
        return result

    def _apply_rules(self, logits):
        # Full grid for response auditing, ordered by the base bolus logits.
        levels = torch.argsort(logits[:5], descending=True, stable=True).tolist()
        candidates = tuple((level, meal) for level in levels for meal in range(5))
        forecast = self._forecast(candidates)
        if not isinstance(forecast, PointForecast):
            raise ValueError('context required')
        base = logits[:5, None] + logits[None, 5:]
        mask = self.intervention(base.clone(), candidates, forecast.glucose_mg_dl.clone())
        if not isinstance(mask, torch.Tensor) or mask.shape != base.shape or mask.dtype != base.dtype:
            raise ValueError('expected 5 by 5 float64 mask')
        return self._apply_mask(base, mask, False)

    def intervention(self, base, candidates, values):
        """Return a finite joint logit adjustment in physical index order."""
        return torch.zeros_like(base)

    @staticmethod
    def _apply_mask(rows: torch.Tensor, mask: torch.Tensor, squeezed: bool) -> torch.Tensor:
        result = rows + mask
        if not torch.isfinite(result).all().item():
            raise ValueError('adjusted logits must remain finite; penalty overflowed the logits dtype')
        return result.squeeze(0) if squeezed else result
