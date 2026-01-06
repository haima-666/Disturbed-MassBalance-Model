from get_config import get_config
import os
import xarray as xr
from tqdm import tqdm
import numpy as np
import pickle
from rasterio.warp import Resampling
import rasterio
import matplotlib.pyplot as plt
from utils import *
config = get_config(2009, 2010)

def select_min_bounding_ll(ds, lon_range, lat_range):
    lon_values = ds.longitude.data
    lat_values = ds.latitude.data
    # 获取包含target的最小网格区间
    lon_a = np.where(lon_values <= lon_range[0])[0][-1] - 1
    lon_b = np.where(lon_values >= lon_range[1])[0][0] + 1

    lat_a = np.where(lat_values <= lat_range[0])[0][0] + 1
    lat_b = np.where(lat_values >= lat_range[1])[0][-1] - 1
    # 提取数据

    ds_out = ds.isel(longitude=slice(lon_a, lon_b+1, 1), latitude = slice(lat_b, lat_a+1, 1))
    return ds_out

class DataLoader:
    def __init__(self, data_type , timerange, gdir=None):
        """
        接受ERA5land数据,输入数据名称需有temp,prcp变量名
        """
        self.climatedata_type = data_type
        self.start_year, self.end_year = timerange[0], timerange[1]
        self.gdir = gdir

        # Step 2: 提取对应的 DEM、经度和纬度数据
        self.lon, self.lat = self.gdir.grid.ll_coordinates

        if self.climatedata_type == 'ERA5':
            pass
        else:
            self.coarse_climate, self.coarse_dem = self.load_TPMFD()

    def load_TPMFD(self, write = False):
        mainpath = config['raw_TPMFD_path']
        temp_files = []
        prcp_files = []
        for i in range(self.start_year, self.end_year+1, 1):
            # temp_path = os.path.join(mainpath, f'temp/{i}')
            # temp_files1 = [os.path.join(temp_path, x) for x in os.listdir(temp_path)]
            # temp_files = temp_files + temp_files1

            precip_path = os.path.join(mainpath, f'prcp/{i}')
            prcp_files1 = [os.path.join(precip_path, x) for x in os.listdir(precip_path)]
            prcp_files = prcp_files + prcp_files1


        ds_merge_t = []
        ds_merge_p = []

        with xr.open_dataset(prcp_files[0]) as ds_tmp:
            lon_idx = np.abs(ds_tmp.longitude.values - self.gdir.cenlon).argmin()
            lat_idx = np.abs(ds_tmp.latitude.values - self.gdir.cenlat).argmin()

        for file1 in tqdm(prcp_files):
            with xr.open_dataset(file1) as ds_tmp:
                clip_ds = ds_tmp.isel(longitude = lon_idx, latitude = lat_idx)
    
            ds_merge_p.append(clip_ds)

        ds_merge_p_ = xr.concat(ds_merge_p, dim="time")

        # ds_merged.to_netcdf(os.path.join(config['output_path'], 'downscaled_climate/coarse.nc'))

        # ds = xr.open_dataset(os.path.join(config['output_path'], 'downscaled_climate/coarse.nc'))
        ds = ds_merge_p_
        # demtif_path = os.path.join(mainpath, 'dem_1km.tif')
        # import rioxarray  # 用于DEM的栅格操作
    
        # dem = rioxarray.open_rasterio(demtif_path).squeeze()
        # # 检查NetCDF的坐标属性（通常'lat'和'lon'是WGS84）

        # # DEM强制设定CRS（如果未正确识别）
        # dem = dem.rio.write_crs("EPSG:4326")  # 假设DEM是
        # lon = ds.longitude.values
        # lat = ds.latitude.values
        # # 计算网格分辨率（假设是均匀网格）
        # lon_res = abs(lon[1] - lon[0])  # 经度分辨率
        # lat_res = abs(lat[1] - lat[0])
        # # 将DEM重采样到NetCDF的经纬度网格
        # # 定义目标网格参数
        # target_transform = rasterio.transform.from_origin(
        #     lon.min(), lat.max(), lon_res, lat_res
        # )
        # target_shape = (len(lat), len(lon))
        # # 重采样DEM
        # dem_aligned = dem.rio.reproject(
        #     "EPSG:4326",
        #     transform=target_transform,
        #     shape=target_shape,
        #     resampling=Resampling.bilinear  # 或Resampling.nearest
        # )
        dem_aligned = None
        return ds, dem_aligned



import pandas as pd

with open('/home/haima/code/pdd_local/OGGM_data/gdirs/RGI60-15.11693.pkl', 'rb') as f:
    gdirs = pickle.load(f)
# ds = xr.open_dataset('/home/haima/code/mass_model/data/output/downscaled_climate/2008to2009downscaled.nc')

data = DataLoader('TPMFD', (2009, 2010), gdirs[0])
ds = data.coarse_climate
temp_list = ds.prcp.values[:]
temp_list = np.cumsum(temp_list)
plt.plot(ds.time.values, temp_list)
plt.show()
# prcp = np.mean(ds.temp.values, axis=0)
# fig, ax = plt.subplots()
# plot_raster(prcp, gdirs[0], ax)
# plt.show()


# aws94on['time'] = pd.to_datetime(aws94on['time'])
# aws94on = aws94on.loc[:, ['time', 'WS_Avg', 'WD_Avg', 'Ta_Avg']]
# # aws94on['time'] = aws94on['time'] + pd.to_timedelta(-9, unit='h')

# # 定义有效时间段（列表存储起止时间对）
# valid_periods = [
#     ('2020-06-22', '2020-11-14'),
#     ('2020-02-12', '2020-03-16'),
#     ('2021-05-16', '2021-11-04'),
#     ('2022-04-01', '2022-10-22'),
#     ('2022-11-14', '2023-01-14'),
#     ('2023-03-27', '2023-10-16')
# ]

# # 初始化一个全为 False 的掩码
# mask = pd.Series(False, index=aws94on.index)

# # 遍历每个有效时间段，标记为 True
# for start, end in valid_periods:
#     mask |= ((aws94on['time'] >= start) & (aws94on['time'] <= end))

# # 将无效时段的 Ta_Avg 设为 NaN
# aws94on.loc[~mask, 'Ta_Avg'] = np.nan
# # 定义需要额外处理的特定时间段
# specific_periods = [
#     ('2020-02-12', '2020-03-16'),
#     ('2022-11-14', '2023-01-14')
# ]
# for start_date, end_date in specific_periods:


#     period_mask = (
#         (aws94on['time'] >= start_date) & 
#         (aws94on['time'] <= end_date)
#     )
#                 # 创建时间段掩码
#     # if start_date == '2020-02-12':
#     #     aws94on.loc[period_mask & (abs(aws94on['Ta_Avg']) < 0.5), 'Ta_Avg'] = np.nan
#     # 提取该时间段内的有效气温数据
#     Ta_in_period = aws94on.loc[period_mask, 'Ta_Avg'].dropna()
    
#     if len(Ta_in_period) > 0:  # 确保有数据可处理
#         # 计算该时间段内的IQR范围（更严格筛选高值）
#         Q1 = Ta_in_period.quantile(0.25)
#         Q3 = Ta_in_period.quantile(0.75)
#         IQR = Q3 - Q1
#         upper_bound = Q3 + 1.0 * IQR  # 乘数从1.5改为1.0，更严格过滤高值
#         lower_bound = Q1 - 1.0 * IQR
#         # 标记该时间段内超过上限的高异常值并设为NaN
#         aws94on.loc[period_mask & (aws94on['Ta_Avg'] > upper_bound), 'Ta_Avg'] = np.nan
#         aws94on.loc[period_mask & (aws94on['Ta_Avg'] < lower_bound), 'Ta_Avg'] = np.nan

# aws94on.to_csv('/mnt/e/code/ranwuT2m/94/awscorrected.csv', index=False)











import xarray as xr
import os
import glob

def process_nc_files(input_folder):
    """
    处理文件夹中的所有NetCDF文件：
    1. 按时间合并所有文件
    2. 重采样为3小时时间分辨率
    3. 将变量'temp'重命名为'tas'

    参数:
    input_folder: 输入文件夹路径
    output_file: 输出文件路径
    """
    # 获取文件夹中所有.nc文件
    file_pattern = os.path.join(input_folder, "*.nc")
    nc_files = glob.glob(file_pattern)

    if not nc_files:
        print(f"在文件夹 {input_folder} 中未找到NetCDF文件")
        return

    print(f"找到 {len(nc_files)} 个NetCDF文件")

    try:
        # 使用xarray打开所有文件，按时间维度合并
        ds = xr.open_mfdataset(nc_files, combine='by_coords', decode_times=True)

        # 检查是否存在'temp'变量
        if 'temp' in ds.variables:
            ds = ds.rename({'temp': 'tas'})
            outputname = 'tas'
        elif 'lrad' in ds.variables:
            ds = ds.rename({'lrad': 'dlwrf'})
            outputname = 'dlwrf'
        elif 'srad' in ds.variables:
            ds = ds.rename({'srad': 'dswrf'})
            outputname = 'dswrf'
        elif 'pres' in ds.variables:
            outputname = 'pres'
        elif 'wind' in ds.variables:
            outputname = 'wind'
        elif 'shum' in ds.variables:
            outputname = 'shum'
        elif 'prcp' in ds.variables:
            outputname = 'prcp'
        else:
            print('variable name error')
            return

        if not 'prcp' in ds.variables:

            # 重采样为3小时分辨率，使用平均值
            # 假设时间维度名为'time'，根据实际情况调整
            ds_resampled = ds.resample(time='3H').mean()
        else:
            ds_resampled = ds.resample(time='3H').sum()

        output_file = f'/public/home/ywktz/SSIB3/data_3hourly/{outputname}_3hourly_01D_.nc'
        # 保存到新的NetCDF文件
        ds_resampled.to_netcdf(output_file)
        print(f"处理完成，结果已保存到: {output_file}")

        # 关闭数据集
        ds.close()
        ds_resampled.close()

    except Exception as e:
        print(f"处理过程中出现错误: {str(e)}")

if __name__ == "__main__":
    # 设置输入文件夹和输出文件路径
    varis = ['lrad','prcp','pres','shum','srad','temp','wind']
    inputfolders = [f"/public/home/ywktz/data/TPMFD/TPMFD/{x}/hourly/2019" for x in varis]
    for iii in inputfolders:
         # 执行处理
        process_nc_files(iii)
