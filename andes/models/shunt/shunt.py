"""
Phasor-domain shunt compensator model.
"""

from andes.core import ModelData, IdxParam, NumParam, Model, ExtAlgeb
from andes.shared import spmatrix


class ShuntData(ModelData):

    def __init__(self, system=None, name=None):
        super().__init__(system, name)

        self.bus = IdxParam(model='ACNode', info="idx of connected bus", mandatory=True,
                            status_parent=True)

        # `None` is resolved to the system base in `System._fill_missing_sn`
        self.Sn = NumParam(default=None, info="Power rating; system base if not given",
                           non_zero=True, tex_name='S_n')
        self.Vn = NumParam(default=110.0, info="AC voltage rating", non_zero=True, tex_name='V_n')
        self.g = NumParam(default=0.0, info="shunt conductance (real part)", y=True, tex_name='g')
        self.b = NumParam(default=0.0, info="shunt susceptance (positive as capacitive)", y=True, tex_name='b')
        self.fn = NumParam(default=60.0, info="rated frequency", tex_name='f_n')


class ShuntModel(Model):
    """
    Shunt equations.
    """

    def __init__(self, system=None, config=None):
        Model.__init__(self, system, config)
        self.group = 'StaticShunt'
        self.flags.pflow = True
        self.flags.tds = True
        self.flags.ybus = True

        self.a = ExtAlgeb(model='Bus', src='a', indexer=self.bus, tex_name=r'\theta',
                          ename='P',
                          tex_ename='P',
                          )
        self.v = ExtAlgeb(model='Bus', src='v', indexer=self.bus, tex_name='V',
                          ename='Q',
                          tex_ename='Q',
                          )

        self.a.e_str = 'ue * v**2 * g'
        self.v.e_str = '-ue * v**2 * b'

    def build_ybus(self):
        """Return shunt admittance contribution to Y-bus as a sparse matrix."""
        nb = self.system.Bus.n
        y = self.u.v * (self.g.v + 1j * self.b.v)
        return spmatrix(y, self.a.a, self.a.a, (nb, nb), 'z')


class Shunt(ShuntData, ShuntModel):
    """
    Phasor-domain shunt compensator Model.
    """

    def __init__(self, system=None, config=None):
        ShuntData.__init__(self)
        ShuntModel.__init__(self, system, config)
