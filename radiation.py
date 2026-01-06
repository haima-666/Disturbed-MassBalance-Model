import numpy as np
import netCDF4 as nc
from datetime import datetime, timedelta
import xarray as xr
from tqdm import tqdm
import math
import astral
from astral import LocationInfo
from astral.sun import sun, azimuth
import xarray as xr
from rasterio.transform import from_origin
import os
from numpy.lib.stride_tricks import sliding_window_view
from pathlib import Path
from oggm import cfg, utils, workflow
import logging
from utils import *
from get_config import get_config


cfg.initialize(logging_level='WARNING')
cfg.PARAMS['border'] = 10
cfg.PARAMS['use_multiprocessing'] = True

log = logging.getLogger('.'.join(__name__.split('.')[:-1]))

parent_dir = Path().resolve()
working_path = os.path.join(parent_dir, 'OGGM_data')

if not os.path.exists(working_path):
    os.makedirs(working_path)
    
cfg.PATHS['working_dir'] = working_path
P0 = 101325.0  # 标准大气压 (Pa)
SOLAR_CONSTANT = 1368.0  # 太阳常数 (W/m²)

class ShadingCalculator:
    def __init__(self, elev_nc, lat, lon, start_time, end_time,rgi_id):
        # 读取高程数据
        self.ds = elev_nc
        self.elev = self.ds.topo.data[:]
        self.nrows, self.ncols = self.elev.shape
        x_values = self.ds.coords['x'].values  # 获取 x 坐标值
        dx = abs(x_values[1] - x_values[0])
        y_values = self.ds.coords['y'].values  # 获取 x 坐标值
        dy = abs(y_values[1] - y_values[0])
        if dx != dy:
            raise ValueError("The grid should be square.")
        else:
            self.cellsize = dx  # 假设单位为米
  
        self.rgi_id = rgi_id
        
        # 地理位置参数
        self.lat = lat
        self.lon = lon
        
        # 时间参数
        self.start_time = start_time
        self.end_time = end_time
        self.timestep = 1.0  # 时间步长，单位为小时

        self.times = self.generate_hourly_timestamps() 
        self.jds = [self.datetime_to_jd(dt) for dt in self.times]

    def compute_slope_aspect_new(self):
        """使用NumPy计算坡度和坡向"""
        # 边缘填充，处理边界情况
        dem = self.elev
        res = self.cellsize
        padded_dem = np.pad(dem, pad_width=2, mode='edge')
        
        # 生成5x5滑动窗口视图
        windows = sliding_window_view(padded_dem, (5, 5))
        rows, cols = dem.shape
        windows_flat = windows.reshape(rows, cols, 25)  # 展平每个窗口为25个元素
        
        # 计算p分量
        term1_p = 44 * (windows_flat[...,3] + windows_flat[...,23] 
                        - windows_flat[...,1] - windows_flat[...,21])
        term2_p = 31 * (windows_flat[...,0] + windows_flat[...,20] 
                        - windows_flat[...,4] - windows_flat[...,24] 
                        + 2*(windows_flat[...,8] + windows_flat[...,18] 
                            - windows_flat[...,6] - windows_flat[...,16]))
        term3_p = 17 * (windows_flat[...,14] - windows_flat[...,10] 
                        + 4*(windows_flat[...,13] - windows_flat[...,11]))
        term4_p = 5 * (windows_flat[...,9] + windows_flat[...,19] 
                        - windows_flat[...,5] - windows_flat[...,15])
        p = (term1_p + term2_p + term3_p + term4_p) / (420.0 * res)
        
        # 计算q分量
        term1_q = 44 * (windows_flat[...,5] + windows_flat[...,9] 
                        - windows_flat[...,15] - windows_flat[...,19])
        term2_q = 31 * (windows_flat[...,20] + windows_flat[...,24] 
                        - windows_flat[...,0] - windows_flat[...,4] 
                        + 2*(windows_flat[...,6] + windows_flat[...,8] 
                            - windows_flat[...,16] - windows_flat[...,18]))
        term3_q = 17 * (windows_flat[...,2] - windows_flat[...,22] 
                        + 4*(windows_flat[...,7] - windows_flat[...,17]))
        term4_q = 5 * (windows_flat[...,1] + windows_flat[...,3] 
                        - windows_flat[...,21] - windows_flat[...,23])
        q = (term1_q + term2_q + term3_q + term4_q) / (420.0 * res)
        
        # 计算坡度（tan值）
        tan_slope = np.sqrt(p**2 + q**2)
        tan_slope = np.maximum(tan_slope, 0.00017)  # 最小坡度限制
        
        # 计算坡向（弧度）
        aspect = np.zeros_like(p)
        p_nonzero = p != 0
        aspect[p_nonzero] = (np.pi - np.arctan(q[p_nonzero]/p[p_nonzero]) 
                            + (np.pi/2) * (p[p_nonzero]/np.abs(p[p_nonzero])))
        aspect[~p_nonzero] = np.pi  # 处理p=0的情况
        
        return tan_slope, aspect
    def generate_hourly_timestamps(self):
        """
        生成两个 datetime 对象之间的逐小时时间列表。
        """
        # 初始化结果列表
        hourly_timestamps = []
        
        # 当前时间初始化为起始时间
        current_dt = self.start_time
        
        # 循环生成逐小时时间
        while current_dt <= self.end_time:
            hourly_timestamps.append(current_dt)
            current_dt += timedelta(hours=self.timestep)  # 每次增加1小时
        
        return hourly_timestamps
    
    def datetime_to_jd(self, dt):
        """
        将 datetime 对象转换为儒略日（Julian Day）
        """
        # 参考日期：2000年1月1日 12:00:00 UTC 对应 JD 2451545.0
        ref_date = datetime(2000, 1, 1, 12, 0, 0)
        ref_jd = 2451545.0  # 参考儒略日

        # 计算时间差
        delta = dt - ref_date
        delta_days = delta.total_seconds() / (24 * 3600)  # 将时间差转换为天数

        # 计算儒略日
        jd = ref_jd + delta_days
        return jd   

    def _jd_to_datetime(self, jd, hour=False):
        """将儒略日转换为datetime对象"""
        ref_date = datetime(2000, 1, 1, 12, 0)  # JD 2451545.0对应2000-01-01 12:00
        delta = timedelta(days=jd - 2451545.0)
        return ref_date + delta
    


    def calculate_solar_angles(self, timee ,timezone_str='UTC'):
        # 创建坐标对象

        '''
        写到这 处理date
        '''
   
        location = LocationInfo(
            region="CN",
            timezone=timezone_str,
            latitude=self.lat,
            longitude= self.lon
        )
        # 创建带时区的日期时间对象
        # local_tz = pytz.timezone(timezone_str)
        # base_date = datetime.strptime(date_str, "%Y-%m-%d")
        # target_time = local_tz.localize(base_date + timedelta(hours=hour))
        target_time = timee
        # 计算太阳高度角/天顶角
        sun_elevation = astral.sun.elevation(location.observer, target_time)
        zenith_angle = 90 - sun_elevation  # 天顶角 = 90 - 高度角
        
        # 计算太阳方位角（正北为0度，顺时针增加）
        sun_azimuth = azimuth(location.observer, target_time)
        sun_alt = round(sun_elevation, 2)
        zenith_angle = round(zenith_angle, 2)
        sun_azimuth = round(sun_azimuth, 2)
        return sun_azimuth, sun_alt, zenith_angle
   
    def hillshade(self, azimuth, sun_altitude):
        if sun_altitude < 0:
            self.shade =  np.zeros_like(self.elev)
        else:
            dem = self.elev
            rows, cols = dem.shape
                    # 计算方位角和高度角的弧度
            azimuth_rad = math.radians(azimuth - 90)
            altitude_rad = math.radians(sun_altitude)
            sin_theta = math.sin(altitude_rad)
            cos_theta = math.cos(altitude_rad)
            slope_rad = self.compute_slope_aspect_new()[0]
            aspect_rad = self.compute_slope_aspect_new()[1]
            # 计算山体阴影
            # shaded = (sin_theta * np.cos(slope_rad) + 
            #         cos_theta * np.sin(slope_rad) * 
            #         np.cos(azimuth_rad - aspect_rad))
            shaded = (sin_theta * np.cos(slope_rad) - 
            cos_theta * np.sin(slope_rad) * 
            np.sin(azimuth_rad - aspect_rad))
            
            self.shade = np.where(shaded<0, 0, shaded)


    def _compute_direct_radiation(self, sun_altitude):
        """计算地形校正后的直接辐射（单位：W/m²）"""
        # 日地距离修正
        # zenith = np.radians(zenith)  # 将天顶角转换为弧度

        
        # # 空气压强计算（高程修正）
        # p = np.exp(-0.0001184 * self.elev) * P0  # P0=101325 Pa
        
        # # 大气透过率计算（避免除零错误）
        # cos_zenith_safe = np.where(np.cos(zenith) < 1e-6, 1e-6, np.cos(zenith))
        # trans = np.power(0.75, p / (P0 * cos_zenith_safe))
        # 将太阳高度角从度转换为弧度
        alt_rad = np.radians(sun_altitude)
        # 太阳天顶角辐射计算（瞬时值，单位：W/m²）
        direct_horizontal = SOLAR_CONSTANT * np.sin(alt_rad)
        if direct_horizontal < 0:
            direct_horizontal = 0
        else:
            pass
        direct_rad = direct_horizontal * self.shade
        
        self.direct_rad = direct_rad

    def compute_shading(self, split=None):
        """主计算循环，添加split参数和时间积分逻辑"""
        self.direct_rads = []
        self.shade_total = []
        self.zeds = []
        for tt in tqdm(self.times, desc="计算太阳辐射"):
            # 初始化累加变量

            self.direct_rad = np.zeros_like(self.elev)


            az, al, ze = self.calculate_solar_angles(tt)
            # 阴影追踪与地形校正
            self.hillshade(az, al)
            # self.compute_rad2(al, az)
            # 计算瞬时直接辐射（单位：W/m²）
            self._compute_direct_radiation(al)
            
        #     # 保存小时结果
            self.direct_rads.append(self.direct_rad.copy())

        self._save_results(self.rgi_id)

    def _save_results(self,name):
        ds_out = xr.Dataset(
        data_vars={
            'direct_rad': (('time','y', 'x'), self.direct_rads),

        },
        coords={'time':self.times, 'x': self.ds.x, 'y': self.ds.y}
    )


        ds_out.to_netcdf('./data/solar/solar365.nc')




def rad_main(config):
    rgiids = config['rgi_ids']
    gdirs = load_gdirs(rgiids,getFromOGGM=False)

    gdir = gdirs[0]
    with xr.open_dataset(gdir.get_filepath('gridded_data')) as dss:
        ds = dss.load()
    ds = ds.astype(np.float32)

    lon, lat = gdir.grid.ll_coordinates
    ref_lon, ref_lat = lon.min(), lat.max()

    start_year = config['year_start']
    end_year = config['year_end']

    calculator = ShadingCalculator(
        elev_nc=ds,
        lat=ref_lat,   # 纬度
        lon=ref_lon,   # 经度
        start_time = datetime(start_year,10,1,0,0,0),  
        end_time =datetime(end_year,9,30,23, 0,0),
        rgi_id= gdir.rgi_id
    )

    calculator.compute_shading()


