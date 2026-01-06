import numpy as np
import netCDF4
import sys, os
import pickle
import xarray as xr
from tqdm import tqdm
import pandas as pd
from scipy.interpolate import interp1d
from oggm import cfg
from functools import partial

# 获取当前文件的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取父目录并添加到sys.path
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
from utils import *
from get_config import get_config

config = get_config(2015, 2020)

obs_t2 = {
    'path': '/mnt/e/code/ranwuT2m/94/awscorrected.csv',
    'location':  (96.975 ,29.388, 5218),
    'altitude': 5218
}

obs_prcp = {
    'path': '/home/haima/code/pdd_local/data/precip/AWS4600_2019_2024_PrecipCorr_hourly (1).csv',
    'location': (96.957, 29.319, 4600),
    'altitude': 4600
}


class downscale_new():
    def __init__(self, timerange, dsroi_range, obsprcp, obstemp, gdir=None):
        self.gdir = gdir 
        with xr.open_dataset(self.gdir.get_filepath('gridded_data')) as dss:
            gridded_ds = dss.load()
            self.gridded_gdir = gridded_ds.astype('float32')
        self.start_year = timerange[0]
        self.end_year = timerange[1]
        self.lon, self.lat = self.gdir.grid.ll_coordinates

        with xr.open_dataset(self.gdir.get_filepath('gridded_data')) as dss:
            gridded_ds = dss.load()
            self.gridded_ds = gridded_ds.astype('float32')
        
 
        self.obs_prcp_location, self.obs_prcp_altitude = obsprcp['location'], obsprcp['altitude']
        self.obs_temp_location, self.obs_temp_altitude = obstemp['location'], obstemp['altitude']
        dfobstemp = pd.read_csv(obstemp['path'], parse_dates=['time'])
        dfobstemp = dfobstemp.loc[:, ['time', 'Ta_Avg']]
        self.dfobstemp = dfobstemp.dropna()
        self.dfobstemp['time'] = self.dfobstemp['time'] - pd.Timedelta(hours=8)
        dfobsprcp = pd.read_csv(obsprcp['path'], parse_dates=['time'])
        dfobsprcp = dfobsprcp.loc[:, ['time', 'Pr_corrected']]
        self.dfobsprcp = dfobsprcp.dropna()
        self.dfobsprcp['time'] = self.dfobsprcp['time'] - pd.Timedelta(hours=8)
        self.dsroi_range = dsroi_range

    def read_TPMFD(self):
        def preprocess(ds):
            # 裁剪目标区域
            ds = ds.sel(
                longitude=slice(self.dsroi_range[0], self.dsroi_range[1]),
                latitude=slice(self.dsroi_range[3], self.dsroi_range[2])
            )
            # 转换数据类型
            return ds.astype('float32')
        def preprocess_point(ds, point):
            # 选择最近格点（不插值）    
            ds_point = ds.sel(
                longitude=point[0],
                latitude=point[1],
                method="nearest"  # 选择最近的网格点
            )
            # # 移除空间维度（可选）
            # ds_point = ds_point.drop_vars(['longitude', 'latitude'])
            return ds_point.astype('float32')
        def read_hydroyear_paths(var):
            ##读取目标年份数据
            mainpath = config['raw_TPMFD_path']
            temp_files = []

            for i in range(self.start_year, self.end_year+1, 1):
                temp_path = os.path.join(mainpath, f'{var}/{i}')
                if i == self.start_year:
                    startdate, enddate = f'{i}1001', f'{i}1231'
                elif i == self.end_year:
                        startdate, enddate = f'{i}0101', f'{i}0930'
                else:
                    raise ValueError("year range only can be two year")
                startdate = datetime.strptime(startdate, "%Y%m%d")
                enddate = datetime.strptime(enddate, "%Y%m%d")

                for filename in os.listdir(temp_path):

                    date_part = filename.split('_')[3]  # 提取日期部分
                    file_date = datetime.strptime(date_part, "%Y%m%d")

                    if startdate <= file_date <= enddate:
                        temp_files.append(os.path.join(temp_path, filename))
                    else:
                        continue

            return temp_files
        
        def read_obstimerange_paths(df, var):
            print('Start finding obs station reference reanalysis data!')
            mainpath = config['raw_TPMFD_path']
            timename = 'time'
            
            unique_dates = pd.to_datetime(df[timename]).dt.date.unique()
            file_paths = []
    
            for date in sorted(unique_dates):
                # 格式化为 YYYYMMDD 格式
                date_str = date.strftime("%Y%m%d")
                
                # 构建文件名 (如: tpmfd_prcp_h_20080105_00_23.nc)
                filename = f"tpmfd_{var}_h_{date_str}_00_23.nc"
                
                # 根据日期确定年份路径
                year_dir = os.path.join(mainpath, var, str(date.year))
                
                # 构建完整路径
                file_path = os.path.join(year_dir, filename)
                
                # 检查文件是否存在
                if os.path.exists(file_path):
                    file_paths.append(file_path)
                else:
                    print(f"Warning! file not exists {file_path}")
            print('end')
            return file_paths

        mainpath = config['raw_TPMFD_path']
        temp_files = read_hydroyear_paths('temp')
        prcp_files = read_hydroyear_paths('prcp')

        pre_obsprcp = partial(preprocess_point, point = self.obs_prcp_location)
        pre_obst2 = partial(preprocess_point, point = self.obs_temp_location)
        # 使用Dask并行读取和预处理（温度数据）
        ds_temp_point = xr.open_mfdataset(
            temp_files,
            combine='by_coords',  # 自动按坐标组合
            parallel=True,        # 启用并行读取
            chunks={'time': 100}, # 内存友好的分块
            preprocess=pre_obst2,
            engine='h5netcdf',    # 推荐的高性能引擎
            decode_cf=True       # 禁用自动解码加速
        )

        #使用Dask并行读取和预处理（温度数据）
        ds_prcp_point = xr.open_mfdataset(
            prcp_files,
            combine='by_coords',  # 自动按坐标组合
            parallel=True,        # 启用并行读取
            chunks={'time': 100}, # 内存友好的分块
            preprocess=pre_obsprcp,
            engine='h5netcdf',    # 推荐的高性能引擎
            decode_cf=True       # 禁用自动解码加速
        )


        self.pointtemp, self.pointprcp = ds_temp_point - 273.15, ds_prcp_point

        obst2_refgridpaths = read_obstimerange_paths(self.dfobstemp, 'temp')
        obsprcp_refgridpaths = read_obstimerange_paths(self.dfobsprcp, 'prcp')
        
        ds_aws_reft2 = xr.open_mfdataset(
            obst2_refgridpaths,
            combine='by_coords',  # 自动按坐标组合
            parallel=True,        # 启用并行读取
            chunks={'time': 100}, # 内存友好的分块
            preprocess=pre_obst2,
            engine='h5netcdf',    # 推荐的高性能引擎
            decode_cf=True       # 禁用自动解码加速
        )

        ds_aws_refprcp = xr.open_mfdataset(
            obsprcp_refgridpaths,
            combine='by_coords',  # 自动按坐标组合
            parallel=True,        # 启用并行读取
            chunks={'time': 100}, # 内存友好的分块
            preprocess=pre_obsprcp,
            engine='h5netcdf',    # 推荐的高性能引擎
            decode_cf=True       # 禁用自动解码加速
        )

        self.awsreft2, self.awsrefprcp = ds_aws_reft2-273.15, ds_aws_refprcp
        # time_show = self.pointtemp['time'] + pd.Timedelta(hours=8)
        # plt.plot(time_show, self.pointtemp['temp']-273.15, c='b')

        # df = pd.read_csv('/mnt/e/code/ranwuT2m/94/awscorrected.csv', parse_dates=['time'])
        # plt.plot(df['time'], df['Ta_Avg'], c='r')
        # plt.show()
        # demtif_path = os.path.join(mainpath, 'dem_1km.tif')
  
        # import rioxarray  # 用于DEM的栅格操作
        
        # dem = rioxarray.open_rasterio(demtif_path).squeeze()

        # # DEM强制设定CRS（如果未正确识别）
        # dem = dem.rio.write_crs("EPSG:4326")  # 假设DEM是
        # lon = self.ds_clip.longitude.values
        # lat = self.ds_clip.latitude.values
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

        # self.ref_dem = dem_aligned

        # self.glcen_elevation = dem_aligned.interp(
        #         x= self.gdir.cenlon,
        #         y= self.gdir.cenlat,
        #         method="nearest"  # 或 "nearest"
        #         )
        # self.obsprcp_elevation = dem_aligned.interp(
        #         x= self.obs_prcp_location[0],
        #         y= self.obs_prcp_location[1],
        #         method="nearest"  # 或 "nearest"
        #         )
        # self.obst2_elevation = dem_aligned.interp(
        #         x= self.gdir.cenlon,
        #         y= self.gdir.cenlat,
        #         method="nearest"  # 或 "nearest"
        #         )
        
    def qdm_correction(self, precip_threshold=0.1):
        """
        QDM校正函数（时间序列版本）
        
        参数:
        obs_ts (pd.Series): 气象站观测降水时间序列
        model_hist_ts (pd.Series): 再分析资料历史模拟降水时间序列
        model_future_ts (pd.Series): 待修正的再分析资料时间序列
        precip_threshold (float): 降水阈值(mm)，默认0.1mm
        
        返回:
        pd.Series: 修正后的时间序列
        """
        

        # 处理零值和小降水量问题

        dfsimprcp = pd.DataFrame({
            "time" : self.awsrefprcp.time.values, 
            "prcp_sim" : self.awsrefprcp.prcp.values
        })
        dfsimprcp = dfsimprcp.dropna()
        dfsimprcp['time'] = pd.to_datetime(dfsimprcp['time'])
        dfmerge = pd.merge(self.dfobsprcp, dfsimprcp, on='time', how='inner')

        obs_ts = dfmerge['Pr_corrected']
        model_hist_ts = dfmerge['prcp_sim']
        model_future_ts = self.pointprcp.prcp.values

        obs_nonzero = obs_ts[obs_ts > precip_threshold]
        model_hist_nonzero = model_hist_ts[model_hist_ts > precip_threshold]
        model_future_nonzero = model_future_ts[model_future_ts > precip_threshold]
        
        # 计算历史时期的分位数
        obs_quantiles = np.percentile(obs_nonzero, np.linspace(0, 100, 101))
        model_hist_quantiles = np.percentile(model_hist_nonzero, np.linspace(0, 100, 101))
        
        # 创建插值函数用于CDF-ICDF转换
        obs_cdf_interp = interp1d(model_hist_quantiles, np.linspace(0, 1, 101), 
                                bounds_error=False, fill_value=(0, 1))
        obs_icdf_interp = interp1d(np.linspace(0, 1, 101), obs_quantiles, 
                                bounds_error=False, fill_value=(obs_nonzero.min(), obs_nonzero.max()))
        
        # 对每个未来值进行校正
        corrected = []
        for val in model_future_ts:  # 直接遍历 numpy 数组的值
            if val <= precip_threshold:
                corrected.append(0)
                continue
                
            # 计算相对增量因子
            p = obs_cdf_interp(val)  # 观测CDF中的位置
            model_hist_val = model_hist_quantiles[min(int(p * 100), 99)]
            model_hist_val = max(model_hist_val, precip_threshold)
            delta = val / model_hist_val
            corrected_val = obs_icdf_interp(p) * delta
            corrected.append(max(corrected_val, 0))
        
        self.pointprcp_corrected = self.pointprcp.copy()
        self.pointprcp_corrected.prcp.values = corrected

        # plt.plot(dfmerge['time'], dfmerge['Pr_corrected'], c='green')
        # plt.plot(dfmerge['time'], dfmerge['prcp_sim'], c='red')
        # plt.show()

    def loci_correction(self, precip_threshold=0.1, correction=True):
        if correction:
            """
            LOCI降水校正方法
            步骤:
            1. 计算湿日频率修正系数
            2. 计算降水量缩放系数（仅湿日）
            """
            # 提取校准期数据
            dfsimprcp = pd.DataFrame({
                "time" : self.awsrefprcp.time.values, 
                "prcp_sim" : self.awsrefprcp.prcp.values
            })
            dfsimprcp = dfsimprcp.dropna()
            dfsimprcp['time'] = pd.to_datetime(dfsimprcp['time'])
            dfmerge = pd.merge(self.dfobsprcp, dfsimprcp, on='time', how='inner')
            obs = dfmerge['Pr_corrected']
            sim = dfmerge['prcp_sim']
            
            # 计算湿日频率修正参数
            obs_wet_freq = np.mean(obs > precip_threshold)
            sim_wet_freq = np.mean(sim > precip_threshold)
            freq_adjust = obs_wet_freq / max(sim_wet_freq, 0.01)  # 避免除零
            
            # 计算湿日强度修正参数
            obs_wet_mean = np.mean(obs[obs > precip_threshold])
            sim_wet_mean = np.mean(sim[sim > precip_threshold])
            inten_adjust = obs_wet_mean / max(sim_wet_mean, 0.1)
            
            # 应用校正到目标期
            future_sim = self.pointprcp.prcp.values
            corrected = np.zeros_like(future_sim)
            
            # 生成满足频率调整的湿日序列
            np.random.seed(42)  # 确保可重现
            adjusted_wet_days = (future_sim > precip_threshold) & (np.random.rand(len(future_sim)) < freq_adjust)
            
            # 仅调整湿日强度
            corrected[adjusted_wet_days] = future_sim[adjusted_wet_days] * inten_adjust
            
            # 设置最低阈值（保留真实零值）
            # corrected[corrected < precip_threshold] = 0
            
            self.pointprcp_corrected = self.pointprcp.copy()

            self.pointprcp_corrected.prcp.values = corrected

        else:
            self.pointprcp_corrected = self.pointprcp.copy()


    def linear_correct(self, correction = True):
        if correction:
            from sklearn.linear_model import LinearRegression

            dfsimtemp = pd.DataFrame(
                {
                    'time': self.awsreft2.time.values,
                    'temp_sim': self.awsreft2.temp.values,
                }
            )
            dfsimtemp = dfsimtemp.dropna()
            dfsimtemp['time'] = pd.to_datetime(dfsimtemp['time'])

            df_correct = pd.merge(dfsimtemp, self.dfobstemp, on='time', how='inner')
            model = LinearRegression()
            model.fit(df_correct['temp_sim'].values.reshape(-1, 1), df_correct['Ta_Avg'])
            a, b = model.coef_[0], model.intercept_

            self.pointtemp_corrected = self.pointtemp
            self.pointtemp_corrected.temp.values = a * self.pointtemp.temp.values + b
        else:
            self.pointtemp_corrected = self.pointtemp.copy()


    def downscale(self, temp=True, prcp=True):
        if temp and prcp:
            #处理垂直变化率
            dflr = pd.read_csv(f'/home/haima/code/mass_model/lr_P94 {yearr}to{yearr+1}.csv', parse_dates=['time'])

            # 确保 'time' 列是 DatetimeIndex
            df = dflr.set_index('time')  # 必须设置索引才能使用 resample
            # 按小时重采样，填充所有小时使用当天日值
            df_hourly = df.resample('H').ffill() 

            # 2. 检查并手动补全最后一天
            if df_hourly.index[-1].hour < 23:  # 如果最后一行不是 23:00
                last_day = df_hourly.index[-1].date()
                for hour in range(df_hourly.index[-1].hour + 1, 24):  # 补全 01:00~23:00
                    df_hourly.loc[f"{last_day} {hour}:00:00"] = df_hourly.iloc[-1]  
            df_hourly = df_hourly.reset_index()
            df_hourly['time'] = pd.to_datetime(df_hourly['time'])
            df_hourly = df_hourly[(df_hourly['time'] >= f'{self.start_year}-10-01') &
                                (df_hourly['time'] < f'{self.end_year}-10-01')]
            if df_hourly.shape[0] != self.pointprcp_corrected.time.values.shape[0]:
                raise ValueError
            else:
                pass
            
            self.Tgradient = df_hourly['t_lr']
            self.TPgradient = df_hourly['prcp_lr'] / 24
            self.Tgradient = self.Tgradient.reset_index(drop=True)
            self.TPgradient = self.TPgradient.reset_index(drop=True)
            target_dem = self.gridded_ds.topo.data  # 高分辨率 DEM
            #从dsclip中提取冰川单点数据
            temp_point = self.pointtemp_corrected.temp.values
            prcp_point = self.pointprcp_corrected.prcp.values


            downscaled_T = np.zeros((df_hourly.shape[0], *target_dem.shape))  # 降尺度气温
            downscaled_tp = np.zeros((df_hourly.shape[0], *target_dem.shape))  # 降尺度降水

            for t in tqdm(range(df_hourly.shape[0])):

                # 计算气温和降水
                downscaled_T[t] = temp_point[t] + self.Tgradient[t] * (target_dem - self.obs_temp_altitude)
                downscaled_tp[t] = prcp_point[t] + self.TPgradient[t] * (target_dem - self.obs_prcp_altitude)



            # 结果存储
            ds_out = xr.Dataset(
                {
                    "temp": (("time", "lat", "lon"), downscaled_T),
                    "prcp": (("time", "lat", "lon"), downscaled_tp),
                    "dem": (("lat", "lon"), target_dem),  # 高分辨率 DEM

                },
                coords={
                    "time": df_hourly['time'],  # 时间维度（与粗分辨率一致）
                    "lat": self.lat[:, 0],
                    "lon": self.lon[0, :],
                    # 高分辨率经度
                },

            )

    

            # 设置变量属性
            ds_out["temp"].attrs = {"units": "oC", "long_name": "2m air temperature"}
            ds_out["prcp"].attrs = {"units": "mm", "long_name": "Total precipitation"}
            ds_out["dem"].attrs = {"units": "m", "long_name": "Topographic elevation"}
    
            return ds_out
    
if __name__ == "__main__":
    '''
    注意输出时间分辨率！！！！！！
    '''
    ##对于单条冰川 多年的修正系数应改为只算一次

    # with open('/home/haima/code/pdd_local/OGGM_data/gdirs/RGI60-15.11693.pkl', 'rb') as f:
    #     gdirs = pickle.load(f)
    gdirs = load_gdirs(['RGI60-15.11693'], getFromOGGM=True)
    for gdir in gdirs:
        
        for yearr in range(2018, 2020):
            downscale = downscale_new((yearr, yearr+1), (96.45, 97.05, 29.15, 29.45),
                                    obs_prcp, obs_t2,  gdir)

            downscale.read_TPMFD()
            downscale.linear_correct(correction=False)
            # downscale.qdm_correction()
            downscale.loci_correction(correction=False)
            ds_downed = downscale.downscale()
            temp_6h = ds_downed["temp"].resample(time="1H").mean().astype("float32")
            prcp_6h = ds_downed["prcp"].resample(time="1H").sum().astype("float32")

            prcp_sim = np.cumsum(downscale.pointprcp.prcp.values[:])
            prcp_sim_corrected = np.cumsum(downscale.pointprcp_corrected.prcp.values[:])
            # tt = downscale.pointprcp.time.values
            # plt.plot(tt, prcp_sim, c='green')
            # plt.plot(tt, prcp_sim_corrected, c='red')
            # plt.show()
            # temp_6h = ds_down["temp"].astype("float32")
            # prcp_6h = ds_down["prcp"].astype("float32")
            ds_6h =  xr.Dataset(
                {
                    "temp": (("time", "lat", "lon"), temp_6h.values),
                    "prcp": (("time", "lat", "lon"), prcp_6h.values),
                    "dem": (("lat", "lon"), ds_downed.dem.values),  # 高分辨率 DEM

                },
                coords={
                    "time": temp_6h.time.values,  # 时间维度（与粗分辨率一致）
                    "lat": ds_downed.lat,
                    "lon": ds_downed.lon,
                    # 高分辨率经度
                },

            )

                    # 设置编码参数（减小体积）
            encoding = {
                var: {
                    'dtype': 'float32',  # 强制转为float32减少体积
                    'zlib': True,        # 启用压缩
                    'complevel': 4,      # 压缩级别（1-9，平衡速度/压缩率）
                    '_FillValue': None   # 不显式指定填充值（自动处理）
                } for var in ds_6h.variables
            }
            xr.Dataset.to_netcdf(ds_6h, os.path.join(config['output_path'],
                                                        f'downscaled_climate/{gdir.rgi_id}_{yearr}to{yearr+1}downscaled.nc'),
                                                        encoding=encoding)

