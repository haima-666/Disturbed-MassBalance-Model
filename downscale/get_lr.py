
import os
import xarray as xr
from tqdm import tqdm
import numpy as np

import pandas as pd

import rasterio
import matplotlib.pyplot as plt
import geopandas as gpd
from rasterio.features import geometry_mask
from shapely.geometry import mapping
from shapely.geometry import Point
import rioxarray  # 用于DEM的栅格操作
from sklearn.linear_model import LinearRegression
from oggm import cfg
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取父目录并添加到sys.path
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from get_config import get_config
from utils import load_gdirs

config = get_config(2020, 2021)

def select_min_bounding_ll(ds, lon_range, lat_range):
    try:
        lon_values = ds.longitude.data
        lat_values = ds.latitude.data
    except:
        lon_values = ds.x.data
        lat_values = ds.y.data
    # 获取包含target的最小网格区间
    lon_a = np.where(lon_values <= lon_range[0])[0][-1] - 1
    lon_b = np.where(lon_values >= lon_range[1])[0][0] + 1

    lat_a = np.where(lat_values <= lat_range[0])[0][0] + 1
    lat_b = np.where(lat_values >= lat_range[1])[0][-1] - 1
    # 提取数据
    try:
        ds_out = ds.isel(longitude=slice(lon_a, lon_b+1, 1), latitude = slice(lat_b, lat_a+1, 1))
    except:
        ds_out = ds.isel(x=slice(lon_a, lon_b+1, 1), y = slice(lat_b, lat_a+1, 1))
    return ds_out

class DataLoader:
    def __init__(self, data_type , timerange, gdir=None):
        """
        接受ERA5land数据,输入数据名称需有temp,prcp变量名
        """
        self.climatedata_type = data_type
        self.start_year, self.end_year = timerange[0], timerange[1]
        self.gdir = gdir
        self.clip_basin()

        # Step 2: 提取对应的 DEM、经度和纬度数据
        self.lon, self.lat = self.gdir.grid.ll_coordinates

        if self.climatedata_type == 'ERA5':
            pass
        else:
            # self.coarse_climate, self.coarse_dem = self.load_TPMFD()
            self.load_TPMFD(['temp', 'prcp', 'pres', 'shum'])
            # self.load_TPMFD(['prcp'])
            self.prcplr = self.get_lr(Tdew=True)

    def clip_basin(self):


        # 加载 shapefile
        gdf = gpd.read_file("/mnt/f/GeoData/basin/hybas_as_lev08_v1c.shp")  # 替换为你的shp路径

        # 定义目标坐标点 (lon, lat)
        point = Point(self.gdir.cenlon, self.gdir.cenlat)  # 例如 Point(116.4, 39.9)

        # 查找点所属的面要素
        target_polygon = None
        for idx, row in gdf.iterrows():
            if row['geometry'].contains(point):  # 检查点是否在面内
                target_polygon = row['geometry']
                break

        if target_polygon is None:
            raise ValueError("坐标不在任何面要素内！")

        return target_polygon

    
    def load_TPMFD(self, vari_names):
        mainpath = config['raw_TPMFD_path']
        shp_clip = self.clip_basin()
        # 3. 获取经纬度范围（最小/最大经度和纬度）
        min_lon, min_lat, max_lon, max_lat = shp_clip.bounds  # 直接获取边界框
        def read_vari(vari_name):
            temp_files = []

            for i in range(self.start_year, self.end_year+1, 1):
                temp_path = os.path.join(mainpath, f'{vari_name}/{i}')
                temp_files1 = [os.path.join(temp_path, x) for x in os.listdir(temp_path)]
                temp_files = temp_files + temp_files1


            ds_merge_t = []

            def mask_polygon_to_nan(ds, polygon_gdf):
                """
                将多边形外的格点设为NaN
                :param ds: xarray Dataset/DataArray (需包含lon/lat坐标)
                :param polygon_gdf: GeoDataFrame (单个多边形)
                :return: 掩膜后的Dataset
                """
                # 1. 获取网格的经纬度坐标矩阵
                lon = ds['longitude'].values
                lat = ds['latitude'].values
                
                # 2. 生成多边形的几何掩膜（True表示多边形外）
                transform = rasterio.transform.from_origin(
                    west=lon.min(), north=lat.max(),
                    xsize=abs(lon[1] - lon[0]), ysize=abs(lat[1] - lat[0])
                )
                mask = geometry_mask(
                    geometries=[polygon_gdf],
                    out_shape=(len(lat), len(lon)),
                    transform=transform,
                    invert=True  # True表示多边形内保留
                )

                ds[vari_name] = ds[vari_name].where(mask)

                
                return ds
            

            for file1 in tqdm(temp_files):
                with xr.open_dataset(file1) as ds_tmp:
                    clip_ds = select_min_bounding_ll(ds_tmp,(min_lon, max_lon), (min_lat, max_lat))
                    clip_ds = mask_polygon_to_nan(clip_ds, shp_clip)

                ds_merge_t.append(clip_ds)

            ds_merge_t_ = xr.concat(ds_merge_t, dim="time")
            return ds_merge_t_
        ds_varis = []
        for n in vari_names:
            ds_varis.append(read_vari(n))
        self.ds = xr.merge(ds_varis)
        demtif_path = '/mnt/f/GeoData/TPMFD/elevation_tpmfd.tif'

    
        dem = rioxarray.open_rasterio(demtif_path).squeeze()
        # 检查NetCDF的坐标属性（通常'lat'和'lon'是WGS84）
        # 用边界框裁剪 DEM（必须是 lat/lon 坐标系）
        dem_clipped = select_min_bounding_ll(dem,(min_lon, max_lon), (min_lat, max_lat))

        self.coarse_dem = dem_clipped

    def get_Tdew(self):
            # Step 1: 计算水汽压e (Pa)
        shumdaily = self.ds.shum.resample(time='1D').mean()
        presdaily = self.ds.pres.resample(time='1D').mean()

        e = (shumdaily * presdaily) / (0.622 + 0.378 * shumdaily)
        
        # Step 2: 用ITS-90公式计算露点温度
        a = 17.62      # ITS-90常数
        b = 243.12     # ITS-90常数
        alpha = np.log(e / 6.112)    # 6.112为0℃时的饱和水汽压(hPa)
        Tdewdaily = (b * alpha) / (a - alpha)
        return Tdewdaily
     
    def get_lr(self, Tdew=False):
        def regression(x_flat, y_flat, Square=False):
            valid = ~np.isnan(x_flat) & ~np.isnan(y_flat)
            X = x_flat[valid].reshape(-1, 1)
            Y = y_flat[valid].reshape(-1, 1)
            if Square:
                    # Step 2: 过滤 Y=0 的数据点 ✅
                nonzero_mask = (Y != 0).flatten()  # 变成 1D 布尔数组
                X_nonzero = X[nonzero_mask]
                Y_nonzero = Y[nonzero_mask]
                if len(Y_nonzero) >= 7:

                    a,b,c = np.polyfit(X_nonzero.ravel(), Y_nonzero.ravel(), 2)
                else:
                    a,b,c = 0,0,0
                return (a,b,c)
            else:
                # 拟合模型
                model1 = LinearRegression().fit(X, Y)
                return model1.coef_[0][0]

        prcpdaily = self.ds.prcp.resample(time='1D').sum()
        tairdaily = self.ds.temp.resample(time='1D').mean()
        dem_flat = self.coarse_dem.data.flatten()
        prcplr_list = []
        prcplra_list = []
        prcplrb_list = []
        prcplrc_list = []
        tlr_list = []
        if Tdew:
            Tdewdaily = self.get_Tdew()
            tdewlr_list = []
            for t in range(len(prcpdaily.time.values)):
                prcp_t = prcpdaily.values[t, :]
                tair_t = tairdaily.values[t, :]
                tdew_t = Tdewdaily.values[t, :]
                
                tlr_list.append(regression(dem_flat, tair_t.flatten()))
                prcplr_list.append(regression(dem_flat, prcp_t.flatten()))
                # a, b, c = regression(dem_flat, prcp_t.flatten())
                # prcplra_list.append(a)
                # prcplrb_list.append(b)
                # prcplrc_list.append(c)

                tdewlr_list.append(regression(dem_flat, tdew_t.flatten()))

            lr_csv = pd.DataFrame(
            {'time': prcpdaily.time.values,
            'prcp_lr': prcplr_list,
            #  'prcp_a':prcplra_list,
            #  'prcp_b':prcplrb_list,
            #  'prcp_c':prcplrc_list,
             't_lr':tlr_list,
             'tdew_lr': tdewlr_list
            }
            )

        else:
            for t in range(len(prcpdaily.time.values)):
                prcp_t = prcpdaily.values[t, :]
                tair_t = tairdaily.values[t, :]


                tlr_list.append(regression(dem_flat, tair_t.flatten()))
                a,b,c = regression(dem_flat, prcp_t.flatten(),Square=True)
                prcplra_list.append(a)
                prcplrb_list.append(b)
                prcplrc_list.append(c)

            lr_csv = pd.DataFrame(
                {'time': prcpdaily.time.values,
                'prcp_a':prcplra_list,
                'prcp_b':prcplrb_list,
                'prcp_c':prcplrc_list,
                't_lr':tlr_list,
                }
                )

        return lr_csv
    

# with open('/home/haima/code/pdd_local/OGGM_data/gdirs/RGI60-13.28570.pkl', 'rb') as f:
#     gdirs = pickle.load(f)


gdirs = load_gdirs(['RGI60-15.11693'], getFromOGGM=False)
output_path = './data/output/lapse_rate'
if not os.path.exists(output_path):  # 判断文件夹是否存在
    os.makedirs(output_path)         # 递归创建文件夹（包括父目录）
    print(f"文件夹 '{output_path}' 已创建")
else:
    print(f"文件夹 '{output_path}' 已存在")
for yearr in range(2019,2020):
    gl_dataloader = DataLoader('TPMFD',  (yearr, yearr+1), gdir=gdirs[0])


    gl_dataloader.prcplr.to_csv(os.path.join(output_path, f'./{gdirs[0].rgi_id} {yearr}to{yearr+1}.csv'), index=False)

