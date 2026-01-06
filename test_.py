import xarray as xr
import os
import numpy as np
import matplotlib.pyplot as plt
from utils import *
from get_config import get_config

config = get_config(2007, 2008)

import pandas as pd

df = pd.read_csv('/home/haima/code/mass_model/data/output/lapse_rate/RGI60-15.11693 2019to2020.csv')
x = np.arange(-40000, 40000, 100)
for i in range(df.shape[0]):
    a = df.iloc[i, 1]
    b = df.iloc[i, 2]
    c = df.iloc[i, 3]
    y = a*(x^2) + b*x + c

    plt.plot(x, y)
    plt.show()
# import pandas as pd

# obs_prcp = {
#     'path': '/home/haima/code/pdd_local/data/precip/AWS4600_2019_2024_PrecipCorr_hourly (1).csv',
#     'location': (96.957, 29.319, 4600),
#     'altitude': 4600
# }
# dfobsprcp = pd.read_csv(obs_prcp['path'], parse_dates=['time'])

# dfobsprcp = dfobsprcp.loc[:, ['time', 'Pr_corrected']]
# dfobsprcp = dfobsprcp.dropna()
# dfobsprcp['time'] = dfobsprcp['time'] - pd.Timedelta(hours=8)
# dfobsprcp2020 = dfobsprcp[(dfobsprcp['time']>='2022-01-01') & (dfobsprcp['time']<'2023-01-01')]
# print(np.sum(dfobsprcp2020['Pr_corrected']))
# plt.plot(dfobsprcp2020.time, np.cumsum(dfobsprcp2020['Pr_corrected']))
# plt.show()