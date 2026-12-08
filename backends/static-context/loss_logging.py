"""Accumulate observed batch losses with additive role contributions."""

from context_data import ROLE_NAMES


class LossAccumulator:
    def __init__(self, state=None):
        self.state = state or dict(batches=0, total=0., position=0., visibility=0., roles={name:dict(
            position_sum=0., position_batches=0, position_contribution=0., visibility_sum=0., visibility_batches=0,
            visibility_contribution=0., total_contribution=0., valid_point_timesteps=0, known_visibility_labels=0)
            for name in ROLE_NAMES})

    def add(self, details):
        self.state['batches'] += 1
        for name in ('total', 'position', 'visibility'):
            self.state[name] += details[name]
        for name, values in details['roles'].items():
            group = self.state['roles'][name]
            for metric in ('position', 'visibility'):
                if values[metric] is not None:
                    group[metric+'_sum'] += values[metric]
                    group[metric+'_batches'] += 1
            for metric in ('position_contribution', 'visibility_contribution', 'total_contribution',
                           'valid_point_timesteps', 'known_visibility_labels'):
                group[metric] += values[metric]

    def summary(self):
        batches = self.state['batches']
        result = dict(batches=batches, roles={})
        for metric in ('total', 'position', 'visibility'):
            result[metric] = self.state[metric]/batches if batches else None
        for role, values in self.state['roles'].items():
            group = {}
            for metric in ('position', 'visibility'):
                count = values[metric+'_batches']
                group[metric] = values[metric+'_sum']/count if count else None
                group[metric+'_batches'] = count
            for metric in ('position_contribution', 'visibility_contribution', 'total_contribution'):
                group[metric] = values[metric]/batches if batches else None
            for metric in ('valid_point_timesteps', 'known_visibility_labels'):
                group[metric] = values[metric]
            result['roles'][role] = group
        return result


def format_role_losses(summary):
    items = []
    for name, values in summary['roles'].items():
        position = values['position']
        raw = f'{position:.6f}' if position is not None else '--'
        contribution = values['total_contribution']
        weighted = f'{contribution:.6f}' if contribution is not None else '--'
        label = 'pos' if name in ('object', 'gripper') else 'fixed-position diagnostic'
        items.append(f'{name} {label} {raw} contribution {weighted}')
    return ' | '.join(items)
