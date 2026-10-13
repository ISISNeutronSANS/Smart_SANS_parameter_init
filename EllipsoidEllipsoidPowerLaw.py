
from sasmodels.core import load_model_info
from sasmodels.sasview_model import make_model_from_info

model_info = load_model_info('ellipsoid+ellipsoid+power_law')
model_info.name = 'EllipsoidEllipsoidPowerLaw'
model_info.description = 'Ellipsoid Ellipsoid plus power law model'
Model = make_model_from_info(model_info)
