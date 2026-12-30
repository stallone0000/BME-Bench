"""Single-cell inference package with lazy access to the native wrapper."""


def __getattr__(name):
    if name in ('CltEngine', 'evaluate'):
        from .engine import CltEngine, evaluate
        return dict(CltEngine=CltEngine, evaluate=evaluate)[name]
    raise AttributeError(name)
