# -*- coding: utf-8 -*-
import numpy as np


def get_config(startyear, endyear):

    config = {
        # Time control
    'output_path':'/home/haima/code/mass_model/data/output/',
    'gdirs_path' : '/home/haima/code/mass_model/OGGM_data/gdirs/RGI60-15.11693.pkl',
    'year_start': startyear,
    'year_end': endyear,
    'start_time': np.datetime64(f'{startyear}-10-01T00:00'),
    'end_time': np.datetime64(f'{endyear}-09-30T23:00'),
    'dem_path': '',
    'raw_era5_path': '/mnt/e/era/data',
    'raw_TPMFD_path': '/mnt/f/GeoData/TPMFD/',
    'rgi_ids': ['RGI60-15.11693'],
    'R2S' : 1,
    'tmp_path' : '/home/haima/code/mass_model/data/output/tmp'
    }

    return config