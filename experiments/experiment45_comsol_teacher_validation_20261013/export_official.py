from pathlib import Path
import mph
from inspect_model import ROOT

source=Path('F:/comsol/COMSOL64/Multiphysics/applications/ACDC_Module/Devices,_Inductive/axisymmetric_approximation_of_inductor_3d.mph')
client=mph.start(cores=2,version='6.4'); model=client.load(source)
model.save(ROOT/'official_rlc_export.java',format='Java')
print('Official model Java export saved',flush=True)
