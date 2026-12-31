"""Adapter for the open-loop trajectory generator."""
import forecast

def generate_test_guidance(obs_coords, obs_mask, n_pred, images, demos, context):
    context['plan'] = forecast.generate_test_guidance(
        obs_coords, obs_mask, n_pred, images, demos, context['sensors']).clamp(0,1)
    context['horizon'] = n_pred
    return context['plan']
