# Parameters

Parameters are a type of building atom for DAE models. Most parameters are read
directly from an input file and passed to equations, though some can be calculated
from existing parameters.

## Background

The base class for parameters in ANDES is `BaseParam`, which defines interfaces
for adding values and checking the number of values. `BaseParam` stores values
in a plain list via the member attribute `v`. Subclasses such as `NumParam`
store values using a NumPy ndarray for efficient numerical computation.

All parameters are **v-providers**: they have a `v` attribute containing values
that can be used in equation strings. This shared interface enables parameters
and services to be used interchangeably in equations. See {doc}`../concepts/atoms`
for details on the v-provider concept.

## Parameter Types

```{eval-rst}
.. currentmodule:: andes.core.param
.. autosummary::
   :recursive:
   :toctree: _generated

   BaseParam
   NumParam
   IdxParam
   ExtParam
   DataParam
   TimerParam
```

## NumParam

The most common parameter type for numerical values that participate in equations.

```python
from andes.core.param import NumParam

class MyModel(Model):
    def __init__(self):
        # Basic parameter
        self.R = NumParam(default=0.05,
                          info='Droop coefficient',
                          tex_name='R')

        # Parameter with constraints
        self.H = NumParam(default=3.0,
                          info='Inertia constant',
                          non_zero=True,
                          non_negative=True)

        # Parameter with units
        self.Vn = NumParam(default=20.0,
                           info='Rated voltage',
                           unit='kV')
```

`NumParam` values are stored in a NumPy array accessible via `self.R.v`. When
used in equation strings like `e_str='1/R'`, the parameter name is automatically
substituted with its values during evaluation.

```{eval-rst}
.. autoclass:: andes.core.param.NumParam
   :members:
   :noindex:
```

## IdxParam

References to devices in other models. `IdxParam` creates the connection graph
between models, enabling external parameters and variables to look up values
from referenced devices.

```python
from andes.core.param import IdxParam

class PQ(Model):
    def __init__(self):
        # Reference to Bus model
        self.bus = IdxParam(model='Bus',
                            mandatory=True,
                            info='Connected bus idx')
```

The connection graph enables model relationships:

```
GENROU.bus → Bus.idx
GENROU.gen → StaticGen.idx
ESST1A.syn → GENROU.idx
```

Set ``status_parent=True`` to declare that the referenced device is a status
parent. When a parent device is taken offline via ``set_status``, the effective
status (``ue``) of the child and its descendants is automatically propagated:

```python
self.syn = IdxParam(model='SynGen', mandatory=True, status_parent=True)
```

```{eval-rst}
.. autoclass:: andes.core.param.IdxParam
   :members:
   :noindex:
```

## ExtParam

Retrieves parameter values from external models. Uses an `IdxParam` as indexer
to look up values from the referenced model.

```python
from andes.core.param import ExtParam

class GENROU(Model):
    def __init__(self):
        # Get bus voltage from connected bus
        self.Vn = ExtParam(src='Vn',
                           model='Bus',
                           indexer=self.bus)

        # Get input active power from the static generator
        self.p0 = ExtParam(src='p0',
                           model='StaticGen',
                           indexer=self.gen)
```

The source `NumParam` determines the per-unit conversion. For example, a line
with `x=0.1` on a 50 MVA base has `x=0.2` on a 100 MVA system base when the
voltage bases match. A controller can retrieve the converted reactance with
`ExtParam(model='ACLine', src='x', indexer=self.line)`. After `setup()`, the
link has `v=0.2`, `vin=0.1`, and `pu_coeff=2` for that line, regardless of
the controller's rating.

This rule applies to model and group references and to chains of external
parameters. Put conversion flags such as `z=True` on the source.

ANDES links models in registration order and parameters in declaration
order. If an `ExtParam` uses another `ExtParam` as its source or indexer,
declare the dependency first. For links across models, register the model
providing that external parameter first.

Linked values are local copies, so later edits to the source do not automatically
update the link. `System.calc_pu_coeff()` refreshes bound parameter links before
conversion so each model sees current device ratings. It then recalculates
per-unit values from `vin` and refreshes the links again to copy the converted
values. It returns `False` if a refresh fails. After correcting an invalid
reference, call `System.link_ext_param()` to resolve it. Per-unit conversion
leaves the device's effective status `ue` under the control of status
propagation (see {doc}`variables`).

Set device ratings before `setup()` when possible. Recalculation updates
linked arrays in place when their shape and dtype match. It does not
recompute cached service values such as the inertia weights in `COI`.

```{eval-rst}
.. autoclass:: andes.core.param.ExtParam
   :members:
   :noindex:
```

## DataParam

For non-numeric data such as names or string identifiers that should not
participate in numerical calculations.

```python
from andes.core.param import DataParam

class Bus(Model):
    def __init__(self):
        self.name = DataParam(info='Bus name')
```

```{eval-rst}
.. autoclass:: andes.core.param.DataParam
   :members:
   :noindex:
```

## TimerParam

For time-based events. `TimerParam` stores callback functions that are triggered
when simulation time reaches the parameter value. This parameter type enables the
timed event mechanism used by `Fault`, `Toggle`, and `Alter` models.

```python
from andes.core.param import TimerParam

class Fault(Model):
    def __init__(self):
        self.tf = TimerParam(info='Fault start time',
                             callback=self.apply_fault)
        self.tc = TimerParam(info='Fault clear time',
                             callback=self.clear_fault)
```

The callback function receives a boolean array indicating which devices have
reached their trigger time. See {doc}`../concepts/system-architecture` for
details on how the timed event mechanism works internally.

```{eval-rst}
.. autoclass:: andes.core.param.TimerParam
   :members:
   :noindex:
```

## BaseParam

The abstract base class defining the parameter interface. All parameter types
inherit from `BaseParam`.

```{eval-rst}
.. autoclass:: andes.core.param.BaseParam
   :members:
   :noindex:
```

## Parameters in Equations

Parameters can be used directly in equation strings by name. The symbolic
framework substitutes parameter names with their `v` arrays during evaluation:

```python
self.R = NumParam(default=0.05)
self.D = NumParam(default=2.0)

# Use parameters in service calculation
self.gain = ConstService(v_str='1/R')

# Use parameters in differential equation
self.omega = State(e_str='Tm - Pe - D*(omega-1)')
```

## Mandatory vs Optional

- **Mandatory**: Must be provided in input data; simulation fails without it
- **Optional**: Uses default value if not provided

```python
self.bus = IdxParam(mandatory=True)   # Required
self.D = NumParam(default=0.0)        # Optional, defaults to 0
```

## Input Validation

ANDES validates parameters after loading:

- `NaN` values raise `ValueError`
- `inf` values are replaced with `1e8`
- Constraint violations (e.g., `non_zero`) use defaults with a warning

## See Also

- {doc}`../concepts/atoms` - v-provider and e-provider concepts
- {doc}`variables` - Variable types that use parameters in equations
- {doc}`services` - Service calculations using parameters
