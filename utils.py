import pandas as pd 
import numpy  as np
import xarray as xr
from datetime import datetime
import oggm
oggm.__version__
from rasterio.transform import from_origin
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import os
import geopandas as gpd
from oggm import cfg, utils, workflow
from oggm.utils import gettempdir
from pathlib import Path
import pandas as pd
import logging
from datetime import datetime, timedelta
import pickle

def process_csv(path_stake_csv):
    try:
        df = pd.read_csv(path_stake_csv)
    except UnicodeDecodeError:
        df = pd.read_excel(path_stake_csv)

    df = df.iloc[22:]
    df['FROM_DATE'] = pd.to_datetime(df['FROM_DATE'],
                                                    format='%Y%m%d')
    df['TO_DATE'] = pd.to_datetime(df['TO_DATE'],
                                                    format='%Y%m%d')
    df['interval'] = (df['TO_DATE'] - df['FROM_DATE']).dt.days


    df = df[df['interval'] > 300]
    df_shortcollect = df[df['interval'] < 300]
    return df, df_shortcollect


def get_stake_Climate(df, gdir):
        # Retrieve gridded data
    with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
        gridded_ds = ds.load()
    # Retrieve climate data
    with xr.open_dataset(gdir.get_filepath('climate_historical')) as ds:
        climate_ds = ds.load()

    df['FROM_DATE'] = pd.to_datetime(df['FROM_DATE'],
                                                    format='%Y-%m-%d')
    df['TO_DATE'] = pd.to_datetime(df['TO_DATE'],
                                                    format='%Y-%m-%d')
    
    df = df[df['TO_DATE']< '2020-1-1']
    grid_time_data = climate_ds.time.data
    grid_temp_data = climate_ds.temp.data
    grid_prcp_data = climate_ds.prcp.data
    dict_grid_data = {'time': grid_time_data, 'temp': grid_temp_data, 'prcp': grid_prcp_data}
  
    start = df['FROM_DATE']
    stake_altitude = df['POINT_ELEVATION']
    end = df['TO_DATE']
    climate_grid_altitude = climate_ds.ref_hgt
    # 使用 while 循环遍历月份
    temp_to_stakedf = []
    prcp_to_stakedf = []
    for i in range(df.shape[0]):
            # 初始化结果列表
        ss, ee = start[i], end[i]
        timestart = ss.strftime("%Y/%-m")
        timeend = ee.strftime("%Y/%-m")
        stake_grid_temp = climate_ds.temp.sel(time=slice(timestart, timeend))
        stake_grid_prec = climate_ds.prcp.sel(time=slice(timestart, timeend))
        
        stake_tair = stake_grid_temp - (-0.0065)*(climate_grid_altitude - stake_altitude[i])
        stake_prec = stake_grid_prec[stake_tair < 1]
        stake_tair = stake_tair[stake_tair > 0]
        temp_to_stakedf.append(stake_tair.sum().data)
        prcp_to_stakedf.append(stake_prec.sum().data)
        
    df['GRID_PDD'] = temp_to_stakedf
    df['GRID_prcp'] = prcp_to_stakedf

    return df

        


def load_gdirs(rgi_ids, getFromOGGM = False):
        # 从网络下载gdir
    if getFromOGGM:
        from oggm import cfg
        cfg.initialize()
        base_dir = gettempdir('Flowlines_Docs')
        cfg.PATHS['working_dir'] = base_dir
        rgi_version = '6'
        rgi_dir = utils.get_rgi_dir(version=rgi_version)
        rgi_id = utils.get_rgi_glacier_entities(rgi_ids)
        base_url = 'https://cluster.klima.uni-bremen.de/~oggm/gdirs/oggm_v1.6/L3-L5_files/2023.1/elev_bands/W5E5_w_data/'
        gdirs = workflow.init_glacier_directories(rgi_id, from_prepro_level=3, prepro_base_url=base_url, prepro_border=10)
    else:
        parent_dir = Path().resolve()
        working_path = os.path.join(parent_dir, 'OGGM_data')
        for rgi_id in rgi_ids:
            with open(os.path.join(working_path+'/gdirs', f'{rgi_id}.pkl'), 'rb') as f:
                gdirs = pickle.load(f)

    return gdirs

def plot_raster(radiation, gdir, ax):
    lon, lat = gdir.grid.ll_coordinates
    ref_lon, ref_lat = lon[0,0], lat[0,0]
    
    # 2. 配置地理参考
    dx, dy = 33, 33  
    transform = from_origin(ref_lon, ref_lat, dx, dy)
    

    im = ax.imshow(radiation[:], extent=(ref_lon, ref_lon + radiation.shape[1] * dx,
                                              ref_lat + radiation.shape[0] * dy, ref_lat), cmap='viridis')
    # 添加 colorbar
    cbar = plt.colorbar(im, ax=ax, orientation='vertical')
    cbar.set_label('Prcp (m)')  # 设置 colorbar 标签
    
    # 设置标题和坐标轴标签
    ax.set_title(f'{gdir.rgi_id}')

def grib_to_netcdf_compressed(input_grib, output_nc, compress=True, level=4):
    """
    转换 GRIB → NetCDF 并启用压缩
    
    参数：
        input_grib (str): 输入 GRIB 文件路径
        output_nc (str): 输出 NetCDF 文件路径
        compress (bool): 是否启用压缩 (默认 True)
        level (int): 压缩级别 (1-9, 默认4)
    """
    try:
        ds = xr.open_dataset(input_grib, engine='cfgrib')
        
        if compress:
            encoding = {var: {
                "zlib": True,       # 启用 Zlib 压缩
                "complevel": level, # 压缩级别
                "shuffle": True     # 启用 shuffle 过滤器提高压缩率
            } for var in ds.data_vars}
            
            ds.to_netcdf(output_nc, encoding=encoding)
        else:
            ds.to_netcdf(output_nc)
            
        print(f"成功转换: {input_grib} → {output_nc} (压缩={compress}, level={level})")
        return True
    
    except Exception as e:
        print(f"转换失败: {e}")
        return False

def select_min_bounding_ll(ds, lon_range, lat_range):
    lon_values = ds.longitude.data
    lat_values = ds.latitude.data
    # 获取包含target的最小网格区间
    lon_a = np.where(lon_values <= lon_range[0])[0][-1]
    lon_b = np.where(lon_values >= lon_range[1])[0][0]

    lat_a = np.where(lat_values <= lat_range[0])[0][0]
    lat_b = np.where(lat_values >= lat_range[1])[0][-1]
    # 提取数据

    ds_out = ds.isel(longitude=slice(lon_a, lon_b+1, 1), latitude = slice(lat_b, lat_a+1, 1))
    return ds_out
    