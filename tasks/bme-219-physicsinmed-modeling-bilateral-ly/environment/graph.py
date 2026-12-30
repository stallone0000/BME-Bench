"""Binary drainage graph. The accompanying distribution includes the MIT notice."""
from __future__ import annotations
from itertools import product
import numpy as np
from functools import lru_cache
@lru_cache
def comp_transition_tensor(
    num_parent: int,
    num_child: int,
    is_tumor_spread: bool,
    is_growth: bool,
    spread_prob: float,
    micro_mod: float,
) -> np.ndarray:
    """Compute the transition factors of the edge.

    The returned array is of shape (p,c,c), where p is the number of states of the
    parent node and c is the number of states of the child node.

    Essentially, the tensors computed here contain most of the parametrization of
    the model. They are used to compute the transition matrix.

    This function globally computes and caches the transition tensors, such that we
    do not need to worry about deleting and recomputing them when the parameters of the
    edge change.
    """
    tensor = np.stack([np.eye(num_child)] * num_parent)

    # this should allow edges from trinary nodes to binary nodes
    pad = [0.0] * (num_child - 2)

    if is_tumor_spread:
        # NOTE: Here we define how tumors spread to LNLs
        tensor[0, 0, :] = np.array([1.0 - spread_prob, spread_prob, *pad])
        return tensor

    if is_growth:
        # In the growth case, we can assume that two things:
        # 1. parent and child state are the same
        # 2. the child node is trinary
        tensor[1, 1, :] = np.array([0.0, (1 - spread_prob), spread_prob])
        return tensor

    if num_parent == 3:
        # NOTE: here we define how the micro_mod affects the spread probability
        micro_spread = spread_prob * micro_mod
        tensor[1, 0, :] = np.array([1.0 - micro_spread, micro_spread, *pad])

        macro_spread = spread_prob
        tensor[2, 0, :] = np.array([1.0 - macro_spread, macro_spread, *pad])

        return tensor

    tensor[1, 0, :] = np.array([1.0 - spread_prob, spread_prob, *pad])
    return tensor



class AbstractNode:
    """Abstract base class for nodes in the graph reprsenting the lymphatic system."""

    def __init__(
        self,
        name: str,
        state: int,
        allowed_states: list[int] | None = None,
    ) -> None:
        """Make a new node.

        Upon initialization, the ``name`` and ``state`` of the node must be provided.
        The ``state`` must be one of the ``allowed_states``. The constructor makes sure
        that the ``allowed_states`` are a list of ints, even when, e.g., a tuple of
        floats is provided.
        """
        self.name = name

        if allowed_states is None:
            allowed_states = [0, 1]

        _allowed_states = []
        for s in allowed_states:
            try:
                _allowed_states.append(int(s))
            except ValueError as val_err:
                raise ValueError("Allowed states must be castable to int") from val_err

        self.allowed_states = _allowed_states
        self.state = state

        # nodes can have outgoing edge connections
        self.out: list[Edge] = []

    def __str__(self) -> str:
        """Return a string representation of the node."""
        return self.name

    def __repr__(self) -> str:
        """Return a string representation of the node."""
        cls_name = type(self).__name__
        return (
            f"{cls_name}("
            f"name={self.name!r}, "
            f"state={self.state!r}, "
            f"allowed_states={self.allowed_states!r})"
        )

    def __hash__(self) -> int:
        """Return a hash of the node's name and state."""
        return hash((self.name, self.state, tuple(self.allowed_states)))

    @property
    def name(self) -> str:
        """Return the name of the node."""
        return self._name

    @name.setter
    def name(self, new_name: str) -> None:
        """Set the name of the node."""
        self._name = str(new_name)

    @property
    def state(self) -> int:
        """Return the state of the node."""
        return self._state

    @state.setter
    def state(self, new_state: int) -> None:
        """Set the state of the node."""
        new_state = int(new_state)

        if new_state not in self.allowed_states:
            raise ValueError("State of node must be one of the allowed states")

        self._state = new_state

    def comp_obs_prob(
        self,
        obs: int,
        obs_table: np.ndarray,
        log: bool = False,
    ) -> float:
        """Compute the probability of the diagnosis ``obs``, given the current state.

        The ``obs_table`` is a 2D array with the rows corresponding to the states and
        the columns corresponding to the observations. It encodes for each state and
        diagnosis the corresponding probability.
        """
        if obs is None or np.isnan(obs):
            return 0 if log else 1.0
        obs_prob = obs_table[self.state, int(obs)]
        return np.log(obs_prob) if log else obs_prob


class Tumor(AbstractNode):
    """A tumor in the graph representation of the lymphatic system."""

    def __init__(self, name: str, state: int = 1) -> None:
        """Create a new tumor node.

        It can only ever be in one ``state``, which is implemented such that the
        ``allowed_states`` are set to ``[state]``.
        """
        allowed_states = [state]
        super().__init__(name, state, allowed_states)

    def __str__(self):
        """Print basic info."""
        return f"Tumor '{super().__str__()}'"


class LymphNodeLevel(AbstractNode):
    """A lymph node level (LNL) in the graph representation of the lymphatic system."""

    def __init__(
        self,
        name: str,
        state: int = 0,
        allowed_states: list[int] | None = None,
    ) -> None:
        """Create a new lymph node level."""
        super().__init__(name, state, allowed_states)

        # LNLs can also have incoming edge connections
        self.inc: list[Edge] = []

    @classmethod
    def binary(cls, name: str, state: int = 0) -> LymphNodeLevel:
        """Create a new binary LNL."""
        return cls(name, state, [0, 1])

    @classmethod
    def trinary(cls, name: str, state: int = 0) -> LymphNodeLevel:
        """Create a new trinary LNL."""
        return cls(name, state, [0, 1, 2])

    def __str__(self):
        """Print basic info."""
        narity = "binary" if self.is_binary else "trinary"
        return f"{narity} LNL '{super().__str__()}'"

    @property
    def is_binary(self) -> bool:
        """Return whether the node is binary."""
        return len(self.allowed_states) == 2

    @property
    def is_trinary(self) -> bool:
        """Return whether the node is trinary."""
        return len(self.allowed_states) == 3

    def comp_bayes_net_prob(self, log: bool = False) -> float:
        """Compute the Bayesian network's probability for the current state."""
        if self.is_trinary:
            raise NotImplementedError("Trinary nodes are not yet supported")

        res = (-1) ** self.state
        for edge in self.inc:
            parent_state = 0 if isinstance(edge.parent, Tumor) else edge.parent.state
            res *= edge.transition_tensor[parent_state, 0, 0]

        res += self.state
        return np.log(res) if log else res


class Edge:
    """Representation of an arc in the graph representation of the lymph system."""

    def __init__(
        self,
        parent: Tumor | LymphNodeLevel,
        child: LymphNodeLevel,
        spread_prob: float = 0.5,
        micro_mod: float = 1.0,
    ) -> None:
        """Create a new edge between two nodes.

        The ``parent`` node must be a :py:class:`Tumor` or a :py:class:`LymphNodeLevel`,
        and the ``child`` node must be a :py:class:`LymphNodeLevel`.

        The ``spread_prob`` parameter is the probability of a tumor or involved LNL to
        spread to the next LNL. The ``micro_mod`` parameter is a modifier for the spread
        probability in case of only a microscopic node involvement.
        """
        self.parent: Tumor | LymphNodeLevel = parent
        self.child: LymphNodeLevel = child

        if (
            not isinstance(self.parent, Tumor)
            and self.parent.is_trinary
            and not self.is_growth
        ):
            self.micro_mod = micro_mod

        self.spread_prob = spread_prob

    def __str__(self) -> str:
        """Print basic info."""
        return f"Edge {self.get_name(middle=' to ')}"

    def __repr__(self) -> str:
        """Print basic info."""
        cls_name = type(self).__name__
        return (
            f"{cls_name}("
            f"parent={self.parent!r}, "
            f"child={self.child!r}, "
            f"spread_prob={self.spread_prob!r}, "
            f"micro_mod={self.micro_mod!r})"
        )

    def __hash__(self) -> int:
        """Return a hash of the edge's transition tensor."""
        return hash((self.get_name(), self.transition_tensor.tobytes()))

    @property
    def parent(self) -> Tumor | LymphNodeLevel:
        """Return the parent node that drains lymphatically via the edge."""
        return self._parent

    @parent.setter
    def parent(self, new_parent: Tumor | LymphNodeLevel) -> None:
        """Set the parent node of the edge."""
        if hasattr(self, "_parent"):
            self.parent.out.remove(self)

        if not issubclass(new_parent.__class__, AbstractNode):
            raise TypeError("Start must be instance of Node!")

        self._parent = new_parent
        self.parent.out.append(self)

    @property
    def child(self) -> LymphNodeLevel:
        """Return the child node of the edge, receiving lymphatic drainage."""
        return self._child

    @child.setter
    def child(self, new_child: LymphNodeLevel) -> None:
        """Set the end (child) node of the edge."""
        if hasattr(self, "_child"):
            self.child.inc.remove(self)

        if not isinstance(new_child, LymphNodeLevel):
            raise TypeError("End must be instance of Node!")

        self._child = new_child
        self.child.inc.append(self)

    def get_name(self, middle="to") -> str:
        """Return the name of the edge.

        An edge's name is simply the name of the parent node and the child node,
        connected by the string provided via the ``middle`` argument.

        This is used to identify and assign spread probabilities to it e.g. in the
        :py:class:`~models.Unilateral.set_params()` method and elsewhere.

        >>> lnl_II = LymphNodeLevel("II")
        >>> lnl_III = LymphNodeLevel("III")
        >>> edge = Edge(lnl_II, lnl_III)
        >>> edge.get_name()
        'IItoIII'
        >>> edge.get_name(middle='->')
        'II->III'
        """
        if self.is_growth:
            return self.parent.name

        return f"{self.parent.name}{middle}{self.child.name}"

    @property
    def is_growth(self) -> bool:
        """Check if this edge represents a node's growth."""
        return self.parent == self.child

    @property
    def is_tumor_spread(self) -> bool:
        """Check if this edge represents spread from a tumor to an LNL."""
        return isinstance(self.parent, Tumor)

    def get_micro_mod(self) -> float:
        """Return the spread probability."""
        if (
            not hasattr(self, "_micro_mod")
            or isinstance(self.parent, Tumor)
            or self.parent.is_binary
        ):
            self._micro_mod = 1.0
        return self._micro_mod

    def set_micro_mod(self, new_micro_mod: float | None) -> None:
        """Set the spread modifier for LNLs with microscopic involvement."""
        if new_micro_mod is None:
            return

        if isinstance(self.parent, Tumor) or self.parent.is_binary:
            warnings.warn("Microscopic spread modifier is not used for binary nodes!")

        if not 0.0 <= new_micro_mod <= 1.0:
            raise ValueError("Microscopic spread modifier must be between 0 and 1!")

        self._micro_mod = new_micro_mod

    micro_mod = property(
        fget=get_micro_mod,
        fset=set_micro_mod,
        doc="Parameter modifying spread probability in case of macroscopic involvement",
    )

    def get_spread_prob(self) -> float:
        """Return the spread probability."""
        if not hasattr(self, "_spread_prob"):
            self._spread_prob = 0.5
        return self._spread_prob

    def set_spread_prob(self, new_spread_prob: float | None) -> None:
        """Set the spread probability of the edge."""
        if new_spread_prob is None:
            return

        if not 0.0 <= new_spread_prob <= 1.0:
            raise ValueError("Spread probability must be between 0 and 1!")

        self._spread_prob = new_spread_prob

    spread_prob = property(
        fget=get_spread_prob,
        fset=set_spread_prob,
        doc="Spread probability of the edge",
    )

    @property
    def transition_tensor(self) -> np.ndarray:
        """Return the transition tensor of the edge.
        """
        return comp_transition_tensor(
            num_parent=len(self.parent.allowed_states),
            num_child=len(self.child.allowed_states),
            is_tumor_spread=self.is_tumor_spread,
            is_growth=self.is_growth,
            spread_prob=self.spread_prob,
            micro_mod=self.micro_mod,
        )

class Representation:
    def __init__(self, parameters):
        self.lnls = {k: LymphNodeLevel.binary(k) for k in ("I","II","III","IV")}
        source = Tumor("T")
        nodes = list(self.lnls.values())
        for j, node in enumerate(nodes):
            Edge(source, node, parameters[j])
            if j:
                Edge(nodes[j-1], node, parameters[j+3])

    def set_state(self, *new_states_args, **new_states_kwargs) -> None:
        """Assign a new state to the system's LNLs.

        The state can either be provided with positional arguments or as keyword
        arguments. In case of positional arguments, the order must be the same as the
        order of the LNLs in the graph. If keyword arguments are used, the keys must be
        the names of the LNLs. The order of the keyword arguments does not matter.

        The keyword arguments override the positional arguments.
        """
        for new_lnl_state, lnl in zip(
            new_states_args,
            self.lnls.values(),
            strict=False,
        ):
            lnl.state = new_lnl_state
        for name, value in new_states_kwargs.items():
            self.lnls[name].state = value

    def _gen_state_list(self):
        """Generate the list of (hidden) states."""
        allowed_states_list = []
        for lnl in self.lnls.values():
            allowed_states_list.append(lnl.allowed_states)

        self._state_list = np.array(list(product(*allowed_states_list)))

    @property
    def state_list(self):
        """Return list of all possible hidden states.

        """
        try:
            return self._state_list
        except AttributeError:
            self._gen_state_list()
            return self._state_list
