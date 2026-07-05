# -*- coding: UTF-8 -*-
from agents.base import SequentialFineTune
from agents.er import ExperienceReplay
from agents.ewc import EWC
from agents.lwf import LwF
from agents.mas import MAS
from agents.si import SI
from agents.dt2w import DT2W
from agents.aser import ASER
from agents.herding import Herding
from agents.inversion import Inversion
from agents.clops import CLOPS
from agents.der import DarkExperienceReplay
from agents.gr import GenerativeReplay
from agents.er_sub import ER_on_Subject
from agents.fast_icarl import FastICARL
from agents.ts_acl import TSACL
from agents.ts_acl_spec import TSACL_SPEC


# --- TS-ACL variants: one class, distinct ensemble sizes per agent string ---
class TSACL_Single(TSACL):           # plain TS-ACL: n=1
    def __init__(self, model, args=None, **kw):
        kw.setdefault('tsacl_ensemble_n', 1)
        super().__init__(model, args, **kw)


class TSACL_Ensemble(TSACL):         # TS-ACL-E: n=5
    def __init__(self, model, args=None, **kw):
        kw.setdefault('tsacl_ensemble_n', 5)
        super().__init__(model, args, **kw)


class TSACL_SPEC_E(TSACL_SPEC):      # SPEC on the ensemble backbone: n=5
    def __init__(self, model, args=None, **kw):
        kw.setdefault('tsacl_ensemble_n', 5)
        super().__init__(model, args, **kw)


agents = {'SFT': SequentialFineTune,
          'ER': ExperienceReplay,
          'ER_Sub': ER_on_Subject,
          'EWC': EWC,
          'LwF': LwF,
          'SI': SI,
          'MAS': MAS,
          'DT2W': DT2W,
          'ASER': ASER,
          'Herding': Herding,
          'Mnemonics': Herding,
          'Inversion': Inversion,
          'CLOPS': CLOPS,
          'DER': DarkExperienceReplay,
          'GR': GenerativeReplay,
          'FastICARL': FastICARL,
          'TS_ACL': TSACL_Single,
          'TS_ACL_E': TSACL_Ensemble,
          'TS_ACL_SPEC': TSACL_SPEC_E,
          }
agents_replay = ['ER', 'DER', 'Herding', 'Mnemonics', 'ASER', 'Inversion', 'CLOPS', 'GR', 'ER_Sub', 'FastICARL']