#  [ANDES] (C)2015-2022 Hantao Cui
#
#  This program is free software; you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation; either version 3 of the License, or
#  (at your option) any later version.
#

"""
Module for ANDES models.
"""

import logging
import pprint
import warnings
from collections import OrderedDict
from textwrap import wrap
from typing import Callable, Iterable, Union

import numpy as np
import scipy as sp
from andes.core.block import Block
from andes.core.common import Config, JacTriplet, ModelFlags
from andes.core.discrete import Discrete
from andes.core.documenter import Documenter
from andes.core.model.modelcache import ModelCache, cache_field
from andes.core.model.modelcall import ModelCall
from andes.core.model.model_evaluator import ModelEvaluator
from andes.core.model.initplan import InitPass
from andes.core.param import ExtParam
from andes.core.observable import Observable
from andes.core.service import (ApplyFunc, BackRef, BaseService, ConstService,
                                DeviceFinder, ExtService, FlagValue,
                                InitChecker, NumReduce, NumRepeat, NumSelect,
                                ParamCalc, PostInitService, RandomService,
                                Replace, SwBlock, VarService)
from andes.core.symprocessor import SymProcessor
from andes.core.var import Algeb, BaseVar, ExtAlgeb, ExtState, State
from andes.shared import numba
from andes.utils.func import list_flatten
from andes.utils.tab import Tab

logger = logging.getLogger(__name__)


class Model:
    r"""
    Base class for power system DAE models.


    After subclassing `ModelData`, subclass `Model`` to complete a DAE model.
    Subclasses of `Model` define DAE variables, services, and other types of
    parameters, in the constructor ``__init__``.

    Attributes
    ----------
    num_params : OrderedDict
        {name: instance} of numerical parameters, including internal and
        external ones

    _setpoints : dict, optional
        Class-level dict mapping setpoint names to model attribute names.
        Used by ``GroupBase.set_setpoint()`` / ``get_setpoint()`` and
        their convenience wrappers (``set_pref``, ``get_vref``, etc.)
        to resolve which attribute to read/write.

        Keys are arbitrary strings (common ones: ``'pref'``, ``'vref'``,
        ``'qref'``).  Values must be names of attributes on the model
        that have a ``.v`` array (typically ``ConstService`` or
        ``PostInitService``).

        The group's ``_setpoint_priority`` dict controls controller-chain
        resolution — see ``GroupBase._resolve_setpoint`` for details.

        Validated during ``System.setup()``.  A typo in the target name
        will raise an error at load time.

        Example (governor base class)::

            _setpoints = {'pref': 'pref0'}

    Examples
    --------
    Take the static PQ as an example, the subclass of `Model`, `PQ`, should look
    like ::

        class PQ(PQData, Model):
            def __init__(self, system, config):
                PQData.__init__(self) Model.__init__(self, system, config)

    Since `PQ` is calling the base class constructors, it is meant to be the
    final class and not further derived. It inherits from `PQData` and `Model`
    and must call constructors in the order of `PQData` and `Model`. If the
    derived class of `Model` needs to be further derived, it should only derive
    from `Model` and use a name ending with `Base`. See
    :py:class:`andes.models.synchronous.genbase.GENBase`.

    Next, in `PQ.__init__`, set proper flags to indicate the routines in which
    the model will be used ::

        self.flags.update({'pflow': True})

    Currently, flags `pflow` and `tds` are supported. Both are `False` by
    default, meaning the model is neither used in power flow nor in time-domain
    simulation. **A very common pitfall is forgetting to set the flag**.

    Next, the group name can be provided. A group is a collection of models with
    common parameters and variables. Devices' idx of all models in the same
    group must be unique. To provide a group name, use ::

        self.group = 'StaticLoad'

    The group name must be an existing class name in
    :py:mod:`andes.models.group`. The model will be added to the specified group
    and subject to the variable and parameter policy of the group. If not
    provided with a group class name, the model will be placed in the
    `Undefined` group.

    Next, additional configuration flags can be added. Configuration flags for
    models are load-time variables, specifying the behavior of a model. They can
    be exported to an `andes.rc` file and automatically loaded when creating the
    `System`. Configuration flags can be used in equation strings, as long as
    they are numerical values. To add config flags, use ::

        self.config.add(OrderedDict((('pq2z', 1), )))

    It is recommended to use `OrderedDict` instead of `dict`, although the
    syntax is verbose. Note that booleans should be provided as integers (1 or
    0), since `True` or `False` is interpreted as a string when loaded from the
    `rc` file and will cause an error.

    Next, it's time for variables and equations! The `PQ` class does not have
    internal variables itself. It uses its `bus` parameter to fetch the
    corresponding `a` and `v` variables of buses. Equation wise, it imposes an
    active power and a reactive power load equation.

    To define external variables from `Bus`, use ::

            self.a = ExtAlgeb(model='Bus', src='a',
                              indexer=self.bus, tex_name=r'\theta')
            self.v = ExtAlgeb(model='Bus', src='v',
                              indexer=self.bus, tex_name=r'V')

    Refer to the subsection Variables for more details.

    The simplest `PQ` model will impose constant P and Q, coded as ::

            self.a.e_str = "u * p"
            self.v.e_str = "u * q"

    where the `e_str` attribute is the equation string attribute. `u` is the
    connectivity status. Any parameter, config, service or variable can be used
    in equation strings.

    Three additional scalars can be used in equations: - ``dae_t`` for the
    current simulation time (can be used if the model has flag `tds`). -
    ``sys_f`` for system frequency (from ``system.config.freq``). - ``sys_mva``
    for system base mva (from ``system.config.mva``).

    The above example is overly simplified. Our `PQ` model wants a feature to
    switch itself to a constant impedance if the voltage is out of the range
    `(vmin, vmax)`. To implement this, we need to introduce a discrete component
    called `Limiter`, which yields three arrays of binary flags, `zi`, `zl`, and
    `zu` indicating in-range, below lower-limit, and above upper-limit,
    respectively.

    First, create an attribute `vcmp` as a `Limiter` instance ::

            self.vcmp = Limiter(u=self.v, lower=self.vmin, upper=self.vmax,
                                 enable=self.config.pq2z)

    where `self.config.pq2z` is a flag to turn this feature on or off. After
    this line, we can use `vcmp_zi`, `vcmp_zl`, and `vcmp_zu` in other equation
    strings. ::

            self.a.e_str = "u * (p0 * vcmp_zi + " \
                           "p0 * vcmp_zl * (v ** 2 / vmin ** 2) + " \
                           "p0 * vcmp_zu * (v ** 2 / vmax ** 2))"

            self.v.e_str = "u * (q0 * vcmp_zi + " \
                           "q0 * vcmp_zl * (v ** 2 / vmin ** 2) + "\
                           "q0 * vcmp_zu * (v ** 2 / vmax ** 2))"

    Note that `PQ.a.e_str` can use the three variables from `vcmp` even before
    defining `PQ.vcmp`, as long as `PQ.vcmp` is defined, because `vcmp_zi` is
    just a string literal in `e_str`.

    The two equations above implement a piece-wise power injection equation. It
    selects the original power demand if within range, and uses the calculated
    power when out of range.

    Finally, to let ANDES pick up the model, the model name needs to be added to
    `models/__init__.py`. Follow the examples in the `OrderedDict`, where the
    key is the file name, and the value is the class name.
    """

    _CACHE_COMBINED = {
        'all_vars':         ('states', 'states_ext', 'algebs', 'algebs_ext'),
        'vars_int':         ('states', 'algebs'),
        'vars_ext':         ('states_ext', 'algebs_ext'),
        'algebs_and_ext':   ('algebs', 'algebs_ext'),
        'states_and_ext':   ('states', 'states_ext'),
        'services_and_ext': ('services', 'services_ext'),
        'all_params':       ('num_params', 'services', 'services_ext',
                             'services_ops', 'observables', 'discrete'),
    }

    def __init__(self, system=None, config=None):
        self.system = system

        # duplicate attributes from ModelData. Keep for now.
        self.n = 0
        self.group = 'Undefined'

        # params and vars that exist in the group but not in this model
        # normally empty but can be used in special cases to bypass
        # shared param/var checking
        self.group_param_exception = list()
        self.group_var_exception = list()

        if not hasattr(self, 'num_params'):
            self.num_params = OrderedDict()
        if not hasattr(self, 'cache'):
            self.cache = ModelCache()

        # variables
        self.states = OrderedDict()  # internal states
        self.states_ext = OrderedDict()  # external states
        self.algebs = OrderedDict()  # internal algebraic variables
        self.algebs_ext = OrderedDict()  # external algebraic vars
        self.vars_decl_order = OrderedDict()  # variable in the order of declaration

        self.params_ext = OrderedDict()  # external parameters

        self.discrete = OrderedDict()  # discrete comp.
        self.blocks = OrderedDict()  # blocks

        self.services = OrderedDict()  # service/temporary variables
        self.services_var = OrderedDict()  # variable services updated each step/iter
        self.services_var_seq = OrderedDict()
        self.services_var_nonseq = OrderedDict()
        self.services_post = OrderedDict()  # post-initialization storage services
        self.observables = OrderedDict()  # observable variables (substituted + recorded)
        self.services_icheck = OrderedDict()  # post-initialization check services
        self.services_ref = OrderedDict()  # BackRef
        self.services_fnd = OrderedDict()  # services to find/add devices
        self.services_ext = OrderedDict()  # external services (to be retrieved)
        self.services_ops = OrderedDict()  # operational services (for special usages)

        self.tex_names = OrderedDict((('dae_t', 't_{dae}'),
                                      ('sys_f', 'f_{sys}'),
                                      ('sys_mva', 'S_{b,sys}'),
                                      ))

        # Model behavior flags
        self.flags = ModelFlags()

        # `in_use` is used by models with `BackRef` when not reference
        self.in_use = True  # True if this model is in use, False removes this model from all calls

        self.config = Config(name=self.class_name)  # `config` that can be exported
        if config is not None:
            self.config.load(config)

        # basic configs
        self.config.add(OrderedDict((('allow_adjust', 1),
                                    ('adjust_lower', 0),
                                    ('adjust_upper', 1),
                                     )))

        self.config.add_extra("_help",
                              allow_adjust='allow adjusting upper or lower limits',
                              adjust_lower='adjust lower limit',
                              adjust_upper='adjust upper limit',
                              )

        self.config.add_extra("_alt",
                              allow_adjust=(0, 1),
                              adjust_lower=(0, 1),
                              adjust_upper=(0, 1),
                              )

        self.calls = ModelCall()  # callback and LaTeX string storage
        self.triplets = JacTriplet()  # Jacobian triplet storage
        self.syms = SymProcessor(self)  # symbolic processor instance
        self.docum = Documenter(self)  # documenter instance

        # cached class attributes — combination fields from _CACHE_COMBINED,
        # filter fields discovered from @cache_field-decorated methods
        for name, attrs in self._CACHE_COMBINED.items():
            self.cache.add_combined(name, self, attrs)
        self.cache.register_fields(self)

        self._input = OrderedDict()  # cached dictionary of inputs
        self._input_z = OrderedDict()  # discrete flags, storage only.
        self._rhs_f = OrderedDict()  # RHS of external f
        self._rhs_g = OrderedDict()  # RHS of external g

        self.f_args = []
        self.g_args = []  # argument value lists
        self.b_args = []  # observable argument value lists
        self.j_args = dict()
        self.s_args = OrderedDict()
        self.ia_args = OrderedDict()
        self.ii_args = OrderedDict()
        self.ij_args = OrderedDict()

        self.coeffs = dict()  # pu conversion coefficient storage
        self.bases = dict()   # base storage, such as Vn, Vb, Zn, Zb
        self.debug_equations = list()  # variable names for debugging corresponding equation
        self.non_top_level = list()  # list of non-top-level components

        # effective online status: equals ``u`` by default, but may be
        # overwritten by status propagation (parent offline → child offline).
        # Models should use ``ue`` instead of ``u`` in equations so that
        # turning off a parent device automatically disables its children.
        #
        # Implemented as an ExtParam(model='__self__') so the value is
        # retrieved during ``link_ext_param()`` — well before any routine's
        # ``s_update`` — and is therefore available to all models regardless
        # of their ``flags.pflow`` / ``flags.tds`` settings.
        self.ue = ExtParam(model='__self__', src='u',
                           info='effective online status',
                           tex_name='u_e',
                           export=False,
                           )

        self._replaced = None  # bool array marking devices replaced by dynamic models
        self.evaluator = ModelEvaluator(self)

    @property
    def _all_replaced(self):
        """Return True if all devices in this model are replaced by dynamic models."""
        return self._replaced is not None and np.all(self._replaced)

    def _register_attribute(self, key, value):
        """
        Register a pair of attributes to the model instance.

        Called within ``__setattr__``, this is where the magic happens.
        Subclass attributes are automatically registered based on the variable type.
        Block attributes will be exported and registered recursively.
        """
        if isinstance(value, Observable):
            self.observables[key] = value
        elif isinstance(value, Algeb):
            self.algebs[key] = value
        elif isinstance(value, ExtAlgeb):
            self.algebs_ext[key] = value
        elif isinstance(value, State):
            self.states[key] = value
        elif isinstance(value, ExtState):
            self.states_ext[key] = value
        elif isinstance(value, ExtParam):
            self.params_ext[key] = value
        elif isinstance(value, Discrete):
            self.discrete[key] = value
        elif isinstance(value, ConstService):  # services with only `v_str`
            self.services[key] = value
            # store VarService in an additional dict
            if isinstance(value, VarService):
                self.services_var[key] = value
                if value.sequential:
                    self.services_var_seq[key] = value
                else:
                    self.services_var_nonseq[key] = value
            elif isinstance(value, PostInitService):
                self.services_post[key] = value
        elif isinstance(value, DeviceFinder):
            self.services_fnd[key] = value
        elif isinstance(value, BackRef):
            self.services_ref[key] = value
        elif isinstance(value, ExtService):
            self.services_ext[key] = value
        elif isinstance(value, (NumRepeat, NumReduce, NumSelect,
                                FlagValue, RandomService,
                                SwBlock,
                                ParamCalc, Replace, ApplyFunc)):
            self.services_ops[key] = value
        elif isinstance(value, InitChecker):
            self.services_icheck[key] = value
        elif isinstance(value, Block):
            self.blocks[key] = value
            # pull in sub-variables from control blocks
            if value.namespace == 'local':
                prepend = value.name + '_'
                tex_append = value.tex_name
            else:
                prepend = ''
                tex_append = ''

            for var_name, var_instance in value.export().items():
                var_instance.name = f'{prepend}{var_name}'
                var_instance.tex_name = f'{var_instance.tex_name}_{{{tex_append}}}'
                self.__setattr__(var_instance.name, var_instance)
                var_instance.not_top_level = True

    def _check_attribute(self, key, value):
        """
        Check the attribute pair for valid names while instantiating the class.

        This function assigns `owner` to the model itself, assigns the name and tex_name.
        """
        if isinstance(value, (BaseVar, BaseService, Discrete, Block)):
            if not value.owner:
                value.owner = self
            if not value.name:
                value.name = key
            if not value.tex_name:
                value.tex_name = key
            if key in self.__dict__:
                logger.warning(f"{self.class_name}: redefinition of member <{key}>. Likely a modeling error.")

    def __setattr__(self, key, value):
        """
        Overload the setattr function to register attributes.

        Parameters
        ----------
        key : str
            name of the attribute
        value : [BaseVar, BaseService, Discrete, Block]
            value of the attribute
        """

        self._check_attribute(key, value)

        # store the variable declaration order
        if isinstance(value, BaseVar):
            value.id = len(self.vars_decl_order)  # NOT in use yet
            self.vars_decl_order[key] = value

        self._register_attribute(key, value)

        super(Model, self).__setattr__(key, value)

    def idx2uid(self, idx):
        """
        Convert idx to the 0-indexed unique index.

        Parameters
        ----------
        idx : array-like, numbers, or str
            idx of devices

        Returns
        -------
        list
            A list containing the unique indices of the devices
        """
        if idx is None:
            logger.debug("idx2uid returned None for idx None")
            return None
        if isinstance(idx, (float, int, str, np.integer, np.floating)):
            return self._one_idx2uid(idx)
        elif isinstance(idx, Iterable):
            if len(idx) > 0 and isinstance(idx[0], (list, np.ndarray)):
                idx = list_flatten(idx)
            return [self._one_idx2uid(i) if i is not None else None
                    for i in idx]
        else:
            raise NotImplementedError(f'Unknown idx type {type(idx)}')

    def _one_idx2uid(self, idx):
        """
        Helper function for checking if an idx exists and
        converting it to uid.
        """

        if idx not in self.uid:
            raise KeyError("<%s>: device not exist with idx=%s." %
                           (self.class_name, idx))

        return self.uid[idx]

    def set_backref(self, name, from_idx, to_idx):
        """
        Helper function for setting idx-es to ``BackRef``.
        """

        if name not in self.services_ref:
            return

        uid = self.idx2uid(to_idx)
        self.services_ref[name].v[uid].append(from_idx)

    def get(self, src: str, idx, attr: str = 'v', allow_none=False, default=0.0):
        """
        Get the value of an attribute of a model property.

        The return value is ``self.<src>.<attr>[idx]``

        Parameters
        ----------
        src : str
            Name of the model property
        idx : str, int, float, array-like
            Indices of the devices
        attr : str, optional, default='v'
            The attribute of the property to get.
            ``v`` for values, ``a`` for address, and ``e`` for equation value.
        allow_none : bool
            True to allow None values in the indexer
        default : float
            If `allow_none` is true, the default value to use for None indexer.

        Returns
        -------
        array-like
            ``self.<src>.<attr>[idx]``

        """
        uid = self.idx2uid(idx)
        if isinstance(self.__dict__[src].__dict__[attr], list):
            if isinstance(uid, Iterable):
                if not allow_none and (uid is None or None in uid):
                    raise KeyError('None not allowed in uid/idx. Enable through '
                                   '`allow_none` and provide a `default` if needed.')
                return [self.__dict__[src].__dict__[attr][i] if i is not None else default
                        for i in uid]

        return self.__dict__[src].__dict__[attr][uid]

    # Sentinel for distinguishing "not passed" from None/0/False
    _SENTINEL = object()

    def set(self, src, idx, *args, value=_SENTINEL, attr='v', base=None):
        """
        Set the value of a model parameter, service, or variable.

        This method is for modifying numerical data such as inertia,
        impedance, setpoints, etc. To change a device's online/offline
        status, use :meth:`set_status` instead.

        By default, ``value`` is in system base and is written directly to
        the internal storage (``self.<src>.<attr>``). No per-unit conversion
        is applied and the input-base record (``vin``) is not updated.

        Use ``base='device'`` to provide a value in device/input base (as
        in the case file). The value is converted to system base via
        ``pu_coeff`` and stored in both ``vin`` (input record) and ``v``
        (system-base working copy).

        Parameters
        ----------
        src : str
            Name of the model property (e.g. ``'M'``, ``'p0'``).
        idx : str, int, float, array-like
            Device index or indices.
        value : float or array-like
            The value to set. Can be passed as the third positional argument
            or as a keyword.
        attr : str, optional
            Attribute to write when ``base=None`` (default ``'v'``).
            Ignored when ``base='device'``.
        base : ``None`` or ``'device'``, optional
            ``None`` (default): system-base direct write.
            ``'device'``: device/input-base with per-unit conversion;
            also updates ``vin`` for case file consistency.

        Returns
        -------
        bool
            True when successful.

        Examples
        --------
        System-base write (default):

        >>> ss.GENROU.set('M', 'GENROU_1', 2.0)

        Device/input-base write (like the old ``alter``):

        >>> ss.GENROU.set('M', 'GENROU_1', 10.0, base='device')

        See Also
        --------
        set_status : Change device online/offline status with ``ue``
            propagation.
        """

        # ---- Parse arguments (backward compat + new style) ----
        _VALID_ATTRS = {'v', 'a', 'e', 'vin'}
        _S = self._SENTINEL

        if len(args) == 2 and isinstance(args[0], str) and args[0] in _VALID_ATTRS:
            # Old-style positional: set('M', 1, 'v', 10.0)
            warnings.warn(
                f"set(src, idx, attr, value) is deprecated. "
                f"Use set('{src}', {idx!r}, {args[1]!r}, attr='{args[0]}') instead.",
                FutureWarning, stacklevel=2
            )
            attr = args[0]
            actual_value = args[1]
        elif len(args) == 1 and value is _S:
            # New-style positional: set('M', 1, 10.0)
            actual_value = args[0]
        elif len(args) == 0 and value is not _S:
            # Keyword style: set('M', 1, value=10.0)
            actual_value = value
        elif len(args) == 0 and value is _S:
            raise TypeError(
                f"set() missing 'value'. "
                f"Usage: ss.{self.class_name}.set('{src}', {idx!r}, <value>)"
            )
        else:
            raise TypeError(
                f"set() got unexpected arguments. "
                f"Usage: ss.{self.class_name}.set(src, idx, value, *, attr='v', base=None)"
            )

        # ---- Validate base ----
        if base is not None and base != 'device':
            raise ValueError(
                f"base must be None (system base) or 'device', got {base!r}"
            )

        uid = self.idx2uid(idx)

        # Route u.v changes through set_status for ue propagation.
        # set_status sets u.v, recomputes ue, propagates, and invalidates PFlow.
        if src == 'u' and attr == 'v' and self.system.is_setup:
            warnings.warn(
                f"Use set_status() to change device online status:\n"
                f"  ss.{self.class_name}.set_status({idx!r}, {actual_value!r})",
                FutureWarning, stacklevel=2
            )
            self.system.set_status(self.class_name, idx, actual_value)
            return True

        instance = self.__dict__[src]

        if base == 'device':
            # Device/input base: store input value in vin, convert for v
            if hasattr(instance, 'vin') and instance.vin is not None:
                self._write_field(instance, 'vin', uid, actual_value)
                converted = actual_value * instance.pu_coeff[uid]
                self._write_field(instance, 'v', uid, converted)
            else:
                # No vin (e.g. ConstService) — just set v directly
                self._write_field(instance, 'v', uid, actual_value)
            self._update_time_constants(instance, uid)
        else:
            # System base: write directly
            self._write_field(instance, attr, uid, actual_value)
            if attr == 'v':
                self._update_time_constants(instance, uid)

        return True

    @staticmethod
    def _write_field(instance, field, uid, value):
        """Write ``value`` to ``instance.<field>[uid]``, handling list vs array."""
        target = instance.__dict__[field]
        if isinstance(target, list):
            if isinstance(uid, list):
                for i, u in enumerate(uid):
                    target[u] = value[i]
            else:
                target[uid] = value
        else:
            target[uid] = value

    def _update_time_constants(self, instance, uid):
        """Update ``dae.Tf`` and ``TDS.Teye`` when a time constant parameter changes."""
        for state in self.states.values():
            if (state.t_const is instance) and len(state.a) > 0:
                self.system.dae.Tf[state.a[uid]] = instance.v[uid]
                # convert scalar uid to list for iteration
                uid_list = uid if isinstance(uid, list) else [uid]
                uid_int = state.a.tolist()
                for ii in uid_list:
                    self.system.TDS.Teye[uid_int[ii], uid_int[ii]] = instance.v[ii]

    def set_status(self, idx, value):
        """
        Set the online status of a device and propagate to dependents.

        Parameters
        ----------
        idx : str, int, float
            Device idx.
        value : int or float
            New status value (0 or 1).
        """
        return self.system.set_status(self.class_name, idx, value)

    def get_status(self, idx=None):
        """
        Get the effective online status of a device or all devices.

        When ``idx`` is ``None``, returns the full ``ue.v`` array for
        all devices. Otherwise, returns the scalar status for the
        given device.

        Parameters
        ----------
        idx : str, int, float, or None
            Device idx. If ``None``, return the status array for all
            devices.

        Returns
        -------
        float or numpy.ndarray
            Effective status value(s) (0 or 1).
        """
        if idx is None:
            return self.ue.v
        return self.system.get_status(self.class_name, idx)

    def alter(self, src, idx, value, attr='v'):
        """
        Alter values of input parameters or constant service.

        .. deprecated::
            Use :meth:`set` with ``base='device'`` instead::

                # Old
                ss.GENROU.alter('M', idx=1, value=10.0)
                # New
                ss.GENROU.set('M', idx=1, value=10.0, base='device')

        Parameters
        ----------
        src : str
            The parameter name to alter
        idx : str, float, int
            The device to alter
        value : float
            The desired value
        attr : str
            The attribute to alter, default is 'v'.
        """

        warnings.warn(
            f"alter() is deprecated. Use set() with base='device' instead.\n"
            f"  Old: ss.{self.class_name}.alter('{src}', {idx!r}, {value!r})\n"
            f"  New: ss.{self.class_name}.set('{src}', {idx!r}, {value!r}, base='device')",
            FutureWarning, stacklevel=2
        )

        instance = self.__dict__[src]

        if attr == 'vin':
            if hasattr(instance, 'vin') and (instance.vin is not None):
                # attr='vin' legacy: value is system-base, write v directly
                self.set(src, idx, value, attr='v')
                # reverse-convert for vin record
                uid = self.idx2uid(idx)
                self._write_field(instance, 'vin', uid, value / instance.pu_coeff[uid])
            else:
                logger.warning(f"{self.class_name}.{src} has no `vin` attribute, changing `v`.")
                self.set(src, idx, value, attr='v')
        else:
            # Default attr='v': value is device-base → delegate to set(base='device')
            self.set(src, idx, value, base='device')

    def get_inputs(self, refresh=False):
        return self.evaluator.get_inputs(refresh=refresh)

    def refresh_inputs(self):
        return self.evaluator.refresh_inputs()

    def refresh_inputs_arg(self):
        return self.evaluator.refresh_inputs_arg()

    def l_update_var(self, dae_t, *args, niter=None, err=None, **kwargs):
        return self.evaluator.l_update_var(dae_t, *args, niter=niter, err=err, **kwargs)

    def l_check_eq(self, init=False, niter=0, **kwargs):
        return self.evaluator.l_check_eq(init=init, niter=niter, **kwargs)

    def s_update(self):
        return self.evaluator.s_update()

    def s_update_var(self):
        return self.evaluator.s_update_var()

    def s_update_post(self):
        return self.evaluator.s_update_post()

    def mock_refresh_inputs(self):
        """
        Use mock data to fill the inputs.

        This function is used to generate input data of the desired type
        to trigger JIT compilation.
        """

        self.get_inputs()
        mock_arr = np.array([1.])

        for key in self._input.keys():
            try:
                key_ndim = self._input[key].ndim
            except AttributeError:
                logger.error(key)
                logger.error(self.class_name)

            key_type = self._input[key].dtype

            if key_ndim == 0:
                self._input[key] = mock_arr.reshape(()).astype(key_type)
            elif key_ndim == 1:
                self._input[key] = mock_arr.astype(key_type)

            else:
                raise NotImplementedError("Unkonwn input data dimension %s" % key_ndim)

    def _init_wrap(self, x0, params):
        """
        A wrapper for converting the initialization equations into standard forms g(x) = 0, where x is an array.
        """
        vars_input = []
        for i, _ in enumerate(self.cache.iter_vars.values()):
            vars_input.append(x0[i * self.n: (i + 1) * self.n])

        ret = np.ravel(self.calls.init_std(vars_input, params))
        return ret

    def store_sparse_pattern(self):
        return self.evaluator.store_sparse_pattern()

    def _jac_eq_var_name(self, j_name, idx):
        return self.evaluator._jac_eq_var_name(j_name=j_name, idx=idx)

    def get_init_order(self):
        """
        Get variable initialization order and send to `logger.info`.
        """
        out = []
        for name in self.vars_decl_order.keys():
            out.append(name)

        logger.info(f'Initialization order: \n{", ".join(out)}')

    def f_update(self):
        return self.evaluator.f_update()

    def g_update(self):
        return self.evaluator.g_update()

    def b_update(self):
        return self.evaluator.b_update()

    def j_update(self):
        return self.evaluator.j_update()

    def get_times(self):
        """
        Get event switch_times from `TimerParam`.

        Returns
        -------
        list
            A list containing all switching times defined in TimerParams
        """
        out = []
        if self.n > 0:
            for instance in self.timer_params.values():
                out.append(instance.v)

        return out

    def switch_action(self, dae_t):
        """
        Call the switch actions.

        Parameters
        ----------
        dae_t : float
            Current simulation time

        Returns
        -------
        None

        Warnings
        --------
        Timer exported from blocks are supposed to work
        but have not been tested.
        """
        for timer in self.timer_params.values():
            if timer.callback is not None:
                timer.callback(timer.is_time(dae_t))

    @property
    def class_name(self):
        """
        Return the class name
        """
        return self.__class__.__name__

    @cache_field
    def _iter_vars(self):
        """Variables to be iteratively initialized."""
        return OrderedDict((n, v) for n, v in self.cache.all_vars.items()
                           if v.v_iter)

    @cache_field
    def _all_vars_names(self):
        out = []
        for instance in self.cache.all_vars.values():
            out += instance.get_names()
        return out

    @cache_field
    def _all_params_names(self):
        out = []
        for instance in self.cache.all_params.values():
            out += instance.get_names()
        return out

    @cache_field
    def _v_getters(self):
        return OrderedDict((n, v) for n, v in self.cache.all_vars.items()
                           if not v.v_inplace)

    @cache_field
    def _v_adders(self):
        out = OrderedDict()
        for name, var in self.cache.all_vars.items():
            if var.v_inplace is True:
                continue
            if var.v_str is None and var.v_iter is None:
                continue
            if var.v_setter is True:
                continue
            out[name] = var
        return out

    @cache_field
    def _v_setters(self):
        out = OrderedDict()
        for name, var in self.cache.all_vars.items():
            if var.v_inplace is True:
                continue
            if var.v_str is None and var.v_iter is None:
                continue
            if var.v_setter is False:
                continue
            out[name] = var
        return out

    @cache_field
    def _e_adders(self):
        out = OrderedDict()
        for name, var in self.cache.all_vars.items():
            if var.e_inplace is True:
                continue
            if var.e_str is None:
                continue
            if var.e_setter is True:
                continue
            out[name] = var
        return out

    @cache_field
    def _e_setters(self):
        out = OrderedDict()
        for name, var in self.cache.all_vars.items():
            if var.e_inplace is True:
                continue
            if var.e_str is None:
                continue
            if var.e_setter is False:
                continue
            out[name] = var
        return out

    @cache_field
    def _input_vars(self):
        return [n for n, v in self.cache.all_vars.items() if v.is_input]

    @cache_field
    def _output_vars(self):
        return [n for n, v in self.cache.all_vars.items() if v.is_output]

    def set_in_use(self):
        """
        Set the `in_use` attribute. Called at the end of ``System.collect_ref``.

        This function is overloaded by models with `BackRef` to disable calls when no model is referencing.
        Models with no back references will have internal variable addresses assigned but external addresses
        being empty.

        For internal equations that have external variables, the row indices will be non-zeros, while the col
        indices will be empty, which causes an error when updating Jacobians.

        Setting `self.in_use` to False when `len(back_ref_instance.v) == 0` avoids this error. See COI.
        """
        self.in_use = True

    def list2array(self):
        """
        Convert all the value attributes ``v`` to NumPy arrays.

        Value attribute arrays should remain in the same address afterwards.
        Namely, all assignments to value array should be operated in place (e.g., with [:]).
        """

        for instance in self.num_params.values():
            instance.to_array()

        for instance in self.cache.services_and_ext.values():
            instance.assign_memory(self.n)

        for instance in self.discrete.values():
            instance.list2array(self.n)

    def a_reset(self):
        """
        Reset addresses to empty and reset flags.address to ``False``.
        """
        for var in self.cache.all_vars.values():
            var.reset()
        self.flags.address = False
        self.flags.initialized = False

    def snapshot_init(self):
        """
        Save model-level mutable state at t=0 for :meth:`restore_init`.

        Captures:

        - ``_uv_t0``: tuple of ``(u.v, ue.v)`` copies — device on/off status
        - Each ``ConstService._v_t0``: service value at t=0
        - Each ``NumParam._v_t0``: parameter value at t=0 (post-pu)

        Called by ``TDS.init()`` after initialization is complete.
        """
        self._uv_t0 = (self.u.v.copy(), self.ue.v.copy())

        for s in self.services.values():
            s.snapshot_init()
        for s in self.services_post.values():
            s.snapshot_init()
        for p in self.num_params.values():
            p.snapshot_init()

    def restore_init(self):
        """
        Restore model-level mutable state from :meth:`snapshot_init`.

        Restores ``u.v``, ``ue.v``, all ConstService values, and all
        NumParam values to their t=0 baseline.

        Called by ``TDS.reinit()`` before re-deriving dependent state.
        """
        if hasattr(self, '_uv_t0'):
            uv, uev = self._uv_t0
            self.u.v[:] = uv
            self.ue.v[:] = uev

        for s in self.services.values():
            s.restore_init()
        for s in self.services_post.values():
            s.restore_init()
        for p in self.num_params.values():
            p.restore_init()

    def e_clear(self):
        return self.evaluator.e_clear()

    def v_numeric(self, **kwargs):
        """
        Custom variable initialization function.
        """
        pass

    def g_numeric(self, **kwargs):
        """
        Custom gcall functions. Modify equations directly.
        """
        pass

    def f_numeric(self, **kwargs):
        """
        Custom fcall functions. Modify equations directly.
        """
        pass

    def s_numeric(self, **kwargs):
        """
        Custom service value functions. Modify ``Service.v`` directly.
        """
        pass

    def s_numeric_var(self, **kwargs):
        """
        Custom variable service value functions. Modify ``VarService.v`` directly.

        This custom numerical function is evaluated at each step/iteration before equation update.
        """
        pass

    def j_setup(self, **kwargs):
        """
        One-time Jacobian sparsity pattern and constant value setup.

        Called once by ``store_sparse_pattern`` during system setup.
        Use ``triplets.append_ijv`` with the ``'c'`` suffix (e.g., ``'gyc'``)
        for constant Jacobians that are baked into ``dae.tpl``, or without
        the suffix (e.g., ``'gy'``) for variable entries whose values will
        be updated per iteration by ``j_numeric``.

        Requires ``flags.j_setup = True``.
        """
        pass

    def j_numeric(self, **kwargs):
        """
        Per-iteration numerical Jacobian update.

        Called every Newton iteration by ``j_update``, parallel to
        ``g_numeric`` / ``f_numeric``.  Update variable Jacobian triplet
        values **in-place** (the mutable arrays registered by ``j_setup``).

        Requires ``flags.j_num = True``.
        """
        pass

    def doc(self, max_width=78, export='plain'):
        """
        Retrieve model documentation as a string.
        """
        return self.docum.get(max_width=max_width, export=export)

    def prepare(self, quick=False, pycode_path=None, yapf_pycode=False):
        """
        Symbolic processing and code generation.
        """

        logger.debug("Generating code for %s", self.class_name)

        self.calls.md5 = self.get_md5()

        self.syms.generate_symbols()
        self.syms.generate_subs_expr()
        self.syms.generate_observables()
        self.syms.generate_equations()
        self.syms.generate_services()
        self.syms.generate_jacobians()
        self.syms.generate_init()

        self.syms.generate_pycode(pycode_path=pycode_path,
                                  yapf_pycode=yapf_pycode,
                                  )
        if quick is False:
            self.syms.generate_pretty_print()

    def get_md5(self):
        """
        Return the md5 hash of concatenated equation strings.
        """
        import hashlib
        md5 = hashlib.md5()

        for name in self.cache.all_params.keys():
            md5.update(str(name).encode())

        for name in self.config.as_dict().keys():
            md5.update(str(name).encode())

        for name, item in self.cache.all_vars.items():
            md5.update(str(name).encode())

            if item.v_str is not None:
                md5.update(str(item.v_str).encode())
            if item.v_iter is not None:
                md5.update(str(item.v_iter).encode())
            if item.e_str is not None:
                md5.update(str(item.e_str).encode())
            if item.diag_eps is not None:
                md5.update(str(item.diag_eps).encode())

        for name, item in self.observables.items():
            md5.update(str(name).encode())
            if item.e_str is not None:
                md5.update(str(item.e_str).encode())

        for name, item in self.services.items():
            md5.update(str(name).encode())

            if item.v_str is not None:
                md5.update(str(item.v_str).encode())

            md5.update(str(int(item.sequential)).encode())
            if isinstance(item, VarService):
                md5.update(str(int(item.init_previous)).encode())

        for name, item in self.discrete.items():
            md5.update(str(name).encode())
            md5.update(str(','.join(item.export_flags)).encode())

        return md5.hexdigest()

    def post_init_check(self):
        """
        Post init checking. Warns if values of `InitChecker` are not True.
        """
        self.get_inputs(refresh=True)

        if self.system.config.warn_abnormal:
            for item in self.services_icheck.values():
                item.check()

    def numba_jitify(self, parallel=False, cache=True, nopython=True):
        """
        Convert equation residual calls, Jacobian calls, and variable service
        calls into JIT compiled functions.

        This function can be enabled by setting ``System.runtime.numba = 1``.
        """

        if self.system.runtime.numba != 1:
            return

        if self.flags.jited is True:
            return

        kwargs = {'parallel': parallel,
                  'cache': cache,
                  'nopython': nopython,
                  }

        self.calls.f = to_jit(self.calls.f, **kwargs)
        self.calls.g = to_jit(self.calls.g, **kwargs)
        self.calls.sns = to_jit(self.calls.sns, **kwargs)

        for jname in self.calls.j:
            self.calls.j[jname] = to_jit(self.calls.j[jname], **kwargs)

        for name, instance in self.services_var_seq.items():
            if instance.v_str is not None:
                self.calls.s[name] = to_jit(self.calls.s[name], **kwargs)

        self.flags.jited = True

    def precompile(self):
        """
        Trigger numba compilation for this model.

        This function requires the system to be setup, i.e.,
        memory allocated for storage.
        """

        self.get_inputs()
        if self.n == 0:
            self.mock_refresh_inputs()
        self.refresh_inputs_arg()

        if callable(self.calls.f):
            self.calls.f(*self.f_args)

        if callable(self.calls.g):
            self.calls.g(*self.g_args)

        if callable(self.calls.sns):
            self.calls.sns(*self.sns_args)

        for jname, jfunc in self.calls.j.items():
            jfunc(*self.j_args[jname])

        for name, instance in self.services_var_seq.items():
            if instance.v_str is not None:
                self.calls.s[name](*self.s_args[name])

    def __repr__(self):
        dev_text = 'device' if self.n == 1 else 'devices'

        return f'{self.class_name} ({self.n} {dev_text}) at {hex(id(self))}'

    def init(self, routine):
        """
        Numerical initialization of a model.

        Uses a two-pass strategy:

        - **Pass 1** (unconstrained): compute ``v_str`` assignments and
          iterative solves with all discrete flags at their defaults
          (zi=1 = unconstrained).  This gives limiters correct input values.
        - **Pass 2** (constrained): replay the same sequence but evaluate
          discrete components first, so limiter flags are set from pass-1
          values before recomputing.
        """

        # evaluate `ConstService` and `VarService`
        self.s_update()
        self.s_update_var()

        # find out if variables need to be initialized for `routine`
        flag_name = routine + '_init'

        if not hasattr(self.flags, flag_name) or getattr(self.flags, flag_name) is None:
            do_init = getattr(self.flags, routine)
        else:
            do_init = getattr(self.flags, flag_name)

        sys_debug = self.system.options.get("init")

        logger.debug('========== %s has <%s> = %s ==========',
                     self.class_name, flag_name, do_init)

        if do_init:
            kwargs = self.get_inputs(refresh=True)

            logger.debug('Initialization sequence:')
            seq_str = ' -> '.join([str(i) for i in self.calls.init_seq])
            logger.debug('\n'.join(wrap(seq_str, 70)))

            # ---- Pass 1: Unconstrained (no discrete evaluation) ----
            logger.debug("%s: Pass 1 — unconstrained", self.class_name)
            self._run_init_pass(kwargs, sys_debug, eval_discrete=False)

            # Save unconstrained values so limiters can report what was clamped
            for d in self.discrete.values():
                d.save_unconstrained()

            InitPass.seed_flags(self)

            # ---- Pass 2: Constrained (with discrete evaluation) ----
            logger.debug("%s: Pass 2 — with discrete evaluation", self.class_name)
            self._run_init_pass(kwargs, sys_debug, eval_discrete=True)

            # call custom variable initializer after generated init
            kwargs = self.get_inputs(refresh=True)
            self.v_numeric(**kwargs)

        # call post initialization checking
        self.post_init_check()

        self.flags.initialized = True

    def _run_init_pass(self, kwargs, sys_debug, eval_discrete=False):
        """
        Execute one pass of the initialization sequence.

        Parameters
        ----------
        kwargs : dict
            Model inputs from ``get_inputs()``.
        sys_debug : bool
            System-level debug flag (``--init`` CLI option).
        eval_discrete : bool
            If True, evaluate discrete components before each variable's
            computation.  Pass 1 uses False (defaults drive), pass 2 uses True.
        """

        plan = InitPass(self, constrained=eval_discrete)
        for name in self.calls.init_seq:
            # --- Single variable ---
            if isinstance(name, str):
                instance = self.__dict__[name]
                debug_flag = sys_debug or (name in self.debug_equations)

                plan.before(name, self.calls.ia_args.get(name, ()))

                # Observable: compute from e_str assignment
                if name in self.observables:
                    plan.attached(name)
                    if name in self.calls.ia:
                        instance.v[:] = self.calls.ia[name](*self.ia_args[name])
                        _log_init_debug(debug_flag,
                                        "%s: Observable %s = %s",
                                        self.class_name, name, instance.v)
                    plan.after(name)
                    continue

                # v_str assignment
                if instance.v_str is not None and name in self.calls.ia:
                    arg_print = OrderedDict()
                    if debug_flag:
                        for a, b in zip(self.calls.ia_args[name], self.ia_args[name]):
                            arg_print[a] = b

                    if not instance.v_str_add:
                        _log_init_debug(debug_flag, "%s: assign (=)", name)
                        instance.v[:] = self.calls.ia[name](*self.ia_args[name])
                    else:
                        _log_init_debug(debug_flag, "%s: reset-and-add (+=)", name)
                        instance.v[:] = 0
                        instance.v[:] += self.calls.ia[name](*self.ia_args[name])

                    arg_print[name] = instance.v

                    if debug_flag:
                        for key, val in arg_print.items():
                            if isinstance(val, (int, float, np.floating, np.integer)) or \
                                    isinstance(val, np.ndarray) and val.ndim == 0:
                                arg_print[key] = val * np.ones_like(instance.v)
                            if isinstance(val, np.ndarray) and val.dtype == complex:
                                arg_print[key] = [str(i) for i in val]

                        tab = Tab(title="v_str of %s is '%s'" % (name, instance.v_str),
                                  header=["idx", *self.calls.ia_args[name], name],
                                  data=list(zip(self.idx.v, *arg_print.values())),
                                  )
                        _log_init_debug(debug_flag, tab.draw())

                # Iterative solve
                if name in self.calls.ii:
                    plan.before(name, self.calls.ii_args.get(name, ()), allowed=(name,))
                    _log_init_debug(debug_flag,
                                    "\n%s: entering <%s> iterative init",
                                    self.class_name, pprint.pformat(name))

                    self.solve_iter(name, kwargs)

                    _log_init_debug(debug_flag,
                                    "%s new values are %s", name, self.__dict__[name].v)

                plan.after(name)

            # --- Multi-variable iterative group ---
            else:
                debug_flag = sys_debug or (name in self.debug_equations)

                for vv in name:
                    instance = self.__dict__[vv]

                    plan.before(vv, self.calls.ia_args.get(vv, ()), allowed=name)

                    if instance.v_str is not None and vv in self.calls.ia:
                        _log_init_debug(debug_flag, "%s: v_str = %s", vv, instance.v_str)

                        if debug_flag:
                            arg_print = OrderedDict()
                            for a, b in zip(self.calls.ia_args[vv], self.ia_args[vv]):
                                arg_print[a] = b
                            _log_init_debug(debug_flag, pprint.pformat(arg_print))

                        instance.v[:] = self.calls.ia[vv](*self.ia_args[vv])

                plan.before('_'.join(name), self.calls.ii_args.get('_'.join(name), ()),
                            allowed=name)
                _log_init_debug(debug_flag,
                                "\n%s: entering <%s> iterative init",
                                self.class_name, pprint.pformat(name))
                self.solve_iter(name, kwargs)

                for vv in name:
                    plan.after(vv)

                for vv in name:
                    _log_init_debug(debug_flag,
                                    "%s new values are %s", vv, self.__dict__[vv].v)

    def solve_iter(self, name, kwargs):
        """
        Solve iterative initialization.
        """
        for pos in range(self.n):
            logger.debug("%s: iterative init for %s, device pos = %s",
                         self.class_name, name, pos)

            self.solve_iter_single(name, kwargs, pos)

    def solve_iter_single(self, name, inputs, pos):
        """
        Solve iterative initialization for one given device.
        """

        if isinstance(name, str):
            x0 = inputs[name][pos]
            name_concat = name
        else:
            x0 = np.ravel([inputs[item][pos] for item in name])
            name_concat = '_'.join(name)

        rhs = self.calls.ii[name_concat]
        jac = self.calls.ij[name_concat]
        ii_args = self.ii_args[name_concat]
        ij_args = self.ij_args[name_concat]

        # iteration setup
        maxiter = self.system.TDS.config.max_iter
        eps = self.system.TDS.config.tol
        niter = 0
        solved = False

        while niter < maxiter:
            logger.debug("iteration %s:", niter)

            i_args = [item[pos] for item in ii_args]  # all variables of one device at a time
            j_args = [item[pos] for item in ij_args]

            b = np.ravel(rhs(*i_args))
            A = jac(*j_args)

            logger.debug("A:\n%s", A)
            logger.debug("b:\n%s", b)

            mis = np.max(np.abs(b))
            if mis <= eps:
                solved = True
                break

            inc = - sp.linalg.lu_solve(sp.linalg.lu_factor(A), b)
            if np.isnan(inc).any():
                if self.u.v[pos] != 0:
                    logger.debug("%s: nan ignored in iterations for offline device pos = %s",
                                 self.class_name, pos)
                else:
                    logger.error("%s: nan error detected in iterations for device pos = %s",
                                 self.class_name, pos)
                break

            x0 += inc
            logger.debug("solved x0:\n%s", x0)

            for idx, item in enumerate(name):
                inputs[item][pos] = x0[idx]

            niter += 1

        if solved:
            for idx, item in enumerate(name):
                inputs[item][pos] = x0[idx]
        else:
            logger.warning(f"{self.class_name}: iterative initialization failed for {self.idx.v[pos]}.")

    def externalize(self):
        """
        Externalize internal data as a snapshot.
        """
        pass

    def internalize(self):
        """
        Internalize snapshot data.
        """
        pass

    def register_debug_equation(self, var_name):
        """
        Helper function to register a variable for debugging the initialization.

        This function needs to be called before calling ``TDS.init()``, and
        logging level needs to be set to ``DEBUG``.
        """

        self.debug_equations.append(var_name)


def _eval_discrete(instance, allow_adjust=True,
                   adjust_lower=False, adjust_upper=False):
    """
    Evaluate discrete components associated with a variable instance.
    Calls ``check_var()`` on the discrete components.

    For variables associated with limiters, limiters need to be evaluated
    before variable initialization.
    However, if any limit is hit, initialization is likely to fail.

    Parameters
    ----------
    instance : BaseVar
        instance of a variable
    allow_adjust : bool, optional
        True to enable overall adjustment
    adjust_lower : bool, optional
        True to adjust lower limits to the input values
    adjust_upper : bool, optional
        True to adjust upper limits to the input values

    """

    if not isinstance(instance.discrete, (list, tuple, set)):
        dlist = (instance.discrete,)
    else:
        dlist = instance.discrete
    for d in dlist:
        d.check_var(allow_adjust=allow_adjust,
                    adjust_lower=adjust_lower,
                    adjust_upper=adjust_upper,
                    is_init=True,
                    )
        d.check_eq(allow_adjust=allow_adjust,
                   adjust_lower=adjust_lower,
                   adjust_upper=adjust_upper,
                   is_init=True,
                   )


def to_jit(func: Union[Callable, None],
           parallel: bool = False,
           cache: bool = False,
           nopython: bool = True,
           ):
    """
    Helper function for converting a function to a numba jit-compiled function.

    Note that this function will be compiled just-in-time when first called,
    based on the argument types.
    """

    if func is not None:
        return numba.jit(func,
                         parallel=parallel,
                         cache=cache,
                         nopython=nopython,
                         )

    return func


def _log_init_debug(debug_flag, *args):
    """
    Helper function to log initialization debug message.
    """

    if debug_flag is True:
        logger.debug(*args)
