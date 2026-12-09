"""Readiness checks for the two passes of model initialization."""

from andes.core.service import VarService
from andes.core.var import BaseVar


class InitPass:
    """Execute each service and discrete check after its local inputs are ready.

    ``init_previous`` services are explicit feedback seeds. Their value was
    computed before the pass and is intentionally not recomputed here.
    """

    def __init__(self, model, constrained):
        self.model = model
        self.constrained = constrained
        self.local = set(model.cache.all_vars) | set(model.observables)
        self.ready = set()
        self.services_done = set()
        self.services_active = set()
        self.discretes_done = set()
        self.discretes_active = set()
        self.flags = {flag: discrete for discrete in model.discrete.values()
                      for flag in discrete.get_names()}
        if constrained:
            for discrete in model.discrete.values():
                discrete.invalidate_init_cache()

    @staticmethod
    def seed_flags(model):
        """Carry flags computed from pass-one values into pass two."""
        seen = set()
        for group in model.calls.init_seq:
            for name in (group,) if isinstance(group, str) else group:
                instance = model.__dict__[name]
                if instance.discrete is None:
                    continue
                discretes = (instance.discrete if isinstance(instance.discrete, (list, tuple, set))
                             else (instance.discrete,))
                for discrete in discretes:
                    if discrete not in seen:
                        discrete.invalidate_init_cache()
                        discrete.check_var()
                        seen.add(discrete)

    def _require(self, name, consumer, allowed=()):
        if name in self.local and name not in self.ready and name not in allowed:
            raise ValueError(f'{self.model.class_name}: {consumer} reads '
                             f'uninitialized {name}')

    def service(self, name):
        if name in self.services_done:
            return
        if name in self.services_active:
            raise ValueError(f'{self.model.class_name}: service cycle at {name}')
        service = self.model.services_var[name]
        if service.init_previous or service.v_numeric is not None:
            self.services_done.add(name)
            return
        self.services_active.add(name)
        try:
            for arg in self.model.calls.s_args[name]:
                self._require(arg, f'service {name}')
                if arg in self.model.services_var:
                    self.service(arg)
                elif arg in self.flags:
                    self.discrete(self.flags[arg])
            self.model.get_inputs(refresh=True)
            service.v[:] = self.model.calls.s[name](*self.model.s_args[name])
            self.services_done.add(name)
        finally:
            self.services_active.remove(name)

    def discrete(self, discrete):
        if discrete in self.discretes_done:
            return
        if discrete in self.discretes_active:
            raise ValueError(f'{self.model.class_name}: discrete cycle at {discrete.name}')
        self.discretes_active.add(discrete)
        try:
            for inp in discrete.init_inputs():
                if isinstance(inp, BaseVar):
                    self._require(inp.name, f'discrete {discrete.name}')
                elif isinstance(inp, VarService):
                    self.service(inp.name)
            discrete.check_var(allow_adjust=self.model.config.allow_adjust,
                               adjust_lower=self.model.config.adjust_lower,
                               adjust_upper=self.model.config.adjust_upper,
                               is_init=True)
            discrete.check_eq(allow_adjust=self.model.config.allow_adjust,
                              adjust_lower=self.model.config.adjust_lower,
                              adjust_upper=self.model.config.adjust_upper,
                              is_init=True)
            self.discretes_done.add(discrete)
        finally:
            self.discretes_active.remove(discrete)

    def before(self, consumer, args, allowed=()):
        """Resolve every local input before the initializer reads it."""
        for arg in args:
            self._require(arg, consumer, allowed)
            if self.constrained and arg in self.model.services_var:
                self.service(arg)
            if self.constrained and arg in self.flags:
                self.discrete(self.flags[arg])

    def after(self, name):
        """An attached limiter must see the newly assigned value."""
        self.ready.add(name)
        if name in self.model.observables:
            return
        self.attached(name)

    def attached(self, name):
        """Evaluate an Observable gate before its value, or a state limiter after."""
        if not self.constrained:
            return
        instance = self.model.__dict__[name]
        if instance.discrete is None:
            return
        discretes = (instance.discrete if isinstance(instance.discrete, (list, tuple, set))
                     else (instance.discrete,))
        for discrete in discretes:
            self.discrete(discrete)
