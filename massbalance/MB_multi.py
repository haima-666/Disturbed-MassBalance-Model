import numpy as np
import pandas as pd
import os
import pickle
import xarray as xr
from numba import njit, prange
from tqdm import tqdm
import sys
import numba
from numba.typed import Dict
from numba import types
# 获取当前文件的目录
current_dir = os.path.dirname(os.path.abspath(__file__))

# 获取父目录并添加到sys.path
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from get_config import get_config

R2S = 1

def max_superimposed_ice(year, P_array, T_array, time_data, Pmean):
    # Constants:
    c = 2097        # Specific heat capacity of ice (J kg^-1 K^-1) (Cuffey & Patterson)
    L = 333500     # Latent heat of fusion (J kg^-1) (Cuffey & Patterson)
    d = 2 # Thickness of thermal active layer (2 m) (Janssens & Huybrechts, 2000)
             
# =============================================================================
#     Mean temperature for hydrologic year
# =============================================================================
    #定义目标时间范围
    start_time = np.datetime64(f'{year}-10-01T00:00')
    end_time = np.datetime64(f'{year+1}-09-30T23:00')
    # 创建时间掩膜
    time_mask = (time_data >= start_time) & (time_data <= end_time)
    T = T_array[time_mask]
    Tmean = np.nanmean(T,axis=0)
    Tmean[np.where(Tmean>0)] = 0 # Set all positive temperatures to 0
    
    # =============================================================================
    # Total precipiation forremaining part of hydrologic year
    # =============================================================================

    P = P_array[time_mask]
    Ptotal = np.sum(P,axis=0)
    
# =============================================================================
#     Calculate the maximum amount of superimposed ice that can form
# =============================================================================
    Pr = (c/L)*np.abs(Tmean)*(d/Pmean) 
    Pr[np.where(Pr > 1)] = 1 # Set upper limit of 1 on Pr
    
    SImax = Pr*Ptotal
    
    return SImax

def max_superimposed_ice_finalyear(year, P_array, T_array, time_data, Pmean):

    # Constants:
    c = 2097        # Specific heat capacity of ice (J kg^-1 K^-1) (Cuffey & Patterson)
    L = 333500     # Latent heat of fusion (J kg^-1) (Cuffey & Patterson)
    d = 2 # Thickness of thermal active layer (2 m) (Janssens & Huybrechts, 2000)
     #定义目标时间范围
    start_time = np.datetime64(f'{year}-10-01T00:00')
    end_time = np.datetime64(f'{year}-12-31T23:00')
    # 创建时间掩膜
    time_mask = (time_data >= start_time) & (time_data <= end_time)
    T = T_array[time_mask]
    Tmean = np.nanmean(T,axis=0)
    Tmean[np.where(Tmean>0)] = 0 # Set all positive temperatures to 0
    
    # =============================================================================
    # Total precipiation forremaining part of hydrologic year
    # =============================================================================

    P = P_array[time_mask]
    Ptotal = np.sum(P,axis=0)
    
    # =============================================================================
    # Calculate the maximum amount of superimposed ice that can form
    # =============================================================================
    Pr = (c/L)*np.abs(Tmean)*(d/Pmean) 
    Pr[np.where(Pr > 1)] = 1 # Set upper limit of 1 on Pr
    
    SImax = Pr*Ptotal
    
    return SImax

# 预先编译的Numba函数
@njit(nogil=True, parallel=True, fastmath=True, cache=True)
def process_timestep_numba(
    T_t, S_t, P_t, snowfall_t, SImax, is_october_first_t,
    potential_si_t, snowpack_t, current_si_t,
    MF, asnow, aice, R2S, glacier_mask,
    refrozen_rain_t, refrozen_melt_t, snow_melt_t, ice_melt_t, mb_t,
    potential_si_next, snowpack_next, current_si_next, year
):
    rows, cols = T_t.shape
    for i in prange(rows):
        for j in prange(cols):
            # ========== 潜在叠加冰更新 ==========
            if is_october_first_t:
                potential_si_t[i,j] += SImax[year][i, j]
            
            # ========== 积雪更新 ==========
            snowpack_t[i,j] += snowfall_t[i,j]
            
            # ========== 物质平衡计算 ==========
            T_ij = T_t[i,j]
            I_ij = S_t[i,j]
            SP_in = snowpack_t[i,j]
            SI_in = potential_si_t[i,j]
            Sfc = glacier_mask[i,j]
            Curr_si = current_si_t[i,j]
            
            # 积雪融化计算
            if T_ij <= 0 or SP_in <= 0:
                Msnow = 0.0
            else:
                Msnow = min((MF + asnow*I_ij) * T_ij, SP_in)
            
            # 再冻结量计算
            Refrozen_melt = min(Msnow, SI_in)
            
            # 更新积雪和潜在叠加冰
            SP_out = max(SP_in - Msnow, 0.0)
            SI_out = SI_in - Refrozen_melt
            
            # 计算剩余度日数
            if T_ij > 0 and (MF + asnow*I_ij) != 0:
                DD_used = Msnow / (MF + asnow*I_ij)
            else:
                DD_used = 0.0
            
            # 冰川融化计算
            Mice = max((MF + aice*I_ij) * (T_ij - DD_used), 0.0)
            if SP_out > 0:
                Mice = 0.0
            
            # 非冰川区处理
            Mice = min(Mice, Curr_si) if Sfc == 0 else Mice
            
            # ========== 降雨再冻结计算 ==========
            Rain = P_t[i,j] if T_ij > R2S else 0.0
            Refrozen_rain = min(Rain, SI_out) if SP_out > 0 else 0.0
            
            # ========== 物质平衡计算 ==========
            mb = snowfall_t[i,j] + Refrozen_rain - (Msnow - Refrozen_melt + Mice)
            
            # ========== 更新跟踪器 ==========
            # 更新下一时间步状态
            snowpack_next[i,j] = SP_out
            potential_si_next[i,j] = SI_out - Refrozen_rain
            new_si = Curr_si + (Refrozen_rain + Refrozen_melt) - Mice
            current_si_next[i,j] = max(new_si, 0.0)
            
            # ========== 存储中间结果 ==========
            refrozen_rain_t[i,j] = Refrozen_rain
            refrozen_melt_t[i,j] = Refrozen_melt
            snow_melt_t[i,j] = Msnow
            ice_melt_t[i,j] = Mice
            mb_t[i,j] = mb


def compute_Pmean():
    config = get_config(2007, 2008)
    path = config['output_path']
    path = os.path.join(path, 'downscaled_climate')
    files = os.listdir(path)

    Prcp_years = []
    for f in files:
        with xr.open_dataset(os.path.join(path, 
                                          f)) as ds:
            Prcpin = ds.prcp.values/1000
            Prcpin_year = np.sum(Prcpin, axis=0)
            Prcp_years.append(Prcpin_year)
    return np.mean(Prcp_years, axis=0)

class load_MB_data():
    def __init__(self, startyear, endyear):

        self.config = get_config(startyear, endyear)
        config = self.config
        self.years = np.arange(startyear, endyear, 1)
        self.years_radiation = np.arange(startyear, endyear+1, 1)
        #加载年平均降水
        self.Pmean = compute_Pmean()
        self.SImax = []
        self.Prcpin_years = []
        self.Tin_years = []
        self.time_years = []
        for year in self.years:
            with xr.open_dataset(os.path.join(config['output_path'], 
                                            f'downscaled_climate/{year}to{year+1}downscaled.nc')) as ds:

                Prcpin = ds.prcp.values/1000

                Tin = ds.temp.values 
                Prcpin = Prcpin.astype(np.float32)
                Tin = Tin.astype(np.float32)

                timee = ds.time.values
                

                self.SImax.append(max_superimposed_ice(year, Prcpin, Tin, timee, self.Pmean))

                
                self.Prcpin_years.append(Prcpin)
                self.Tin_years.append(Tin)
                self.time_years.append(timee)
                ds.close()

        # 合并为连续时间序列（按时间轴拼接）
        self.SImax = np.array(self.SImax).astype('float32') 
           
        self.Prcpin_years = np.concatenate(self.Prcpin_years, axis=0)    # shape: (total_time, ...)
        self.Tin_years = np.concatenate(self.Tin_years, axis=0)
        self.time_years = np.concatenate(self.time_years, axis=0)       # 温度
        # 加载冰川数据
        with open(config['gdirs_path'], 'rb') as f:
            gdirs = pickle.load(f)
        self.gdir = gdirs[0]
        self.lon, self.lat = self.gdir.grid.ll_coordinates
        # 加载网格数据
        with xr.open_dataset(self.gdir.get_filepath('gridded_data')) as dsgdir:
            self.glacier_mask = dsgdir.glacier_mask.values
            self.hs_dem = dsgdir.topo.data
        # #定义目标时间范围
        # start_time = config['start_time']
        # end_time = config['end_time']
        # # 创建时间掩膜
        # time_mask = (self.time >= start_time) & (self.time <= end_time)
        # self.time = self.time[time_mask]
        # self.Tin = self.Tin[time_mask]
        # self.Prcpin = self.Prcpin[time_mask]  


        self.SolarR = self.get_solar()


        self.oct1_mask = np.zeros(len(self.time_years), dtype=bool)
        for i, t in enumerate(pd.to_datetime(self.time_years)):
            if t.month == 10 and t.day == 1:
                self.oct1_mask[i] = True
        
    def get_solar(self):
        solar_data = []
        with xr.open_dataset('/home/haima/code/pdd_local/data/solar/solar366.nc') as ds:
            Solar366 = ds.direct_rad.copy()
            Solar366 = Solar366.resample(time='6H').mean().values

        with xr.open_dataset('/home/haima/code/pdd_local/data/solar/solar365.nc') as ds:
            # Solar365 = ds.direct_rad.copy().values
            Solar365 = ds.direct_rad.copy()
            Solar365 = Solar365.resample(time='6H').mean().values

        # 遍历所有年份
        for year in self.years:
            if ((year+1) % 4 == 0 and (year+1) % 100 != 0) or ((year+1) % 400 == 0):
                # 闰年，使用366天数据
                solar_data.append(Solar366)
            else:
                # 非闰年，使用365天数据
                solar_data.append(Solar365)
        
        # 拼接所有年份的数据
        solar_combined = np.concatenate(solar_data, axis=0)  # (总天数, y, x)

        return solar_combined.astype(np.float32)



class Massbalance_model:
    def __init__(self, preloaded, aice = None, asnow= None, MF=None):
        
        if aice != None:
            self.aice, self.asnow, self.MF = aice, asnow, MF
        else:
            raise ValueError

        # 直接从预加载对象获取数据
        self.Tin = preloaded.Tin_years
        self.Prcpin = preloaded.Prcpin_years
        # aa = np.sum(self.Prcpin, axis = 0)

        self.SolarR = preloaded.SolarR
        self.glacier_mask = preloaded.glacier_mask
        self.lat = preloaded.lat
        self.lon = preloaded.lon
        self.time = preloaded.time_years
        self.SImax_list = preloaded.SImax
        self.years = preloaded.years
        self.SImax = Dict.empty(key_type=types.int32, value_type=types.Array(types.float32, 2, 'C'))
        for i, year in enumerate(self.years):
            self.SImax[year] = self.SImax_list[i]

        self.oct1_mask = preloaded.oct1_mask
        self.configg = preloaded.config



    def _init_trackers(self):
        
        shape = self.glacier_mask.shape
        # 当前状态
        self.Snowpack_tracker = [
            np.zeros(shape, dtype=np.float32),
            np.zeros(shape, dtype=np.float32)
        ]
        self.PotentialSI_tracker = [
            np.zeros(shape, dtype=np.float32),
            np.zeros(shape, dtype=np.float32)
        ]
        self.CurrentSI_tracker = [
            np.zeros(shape, dtype=np.float32),
            np.zeros(shape, dtype=np.float32)
        ]


    def _init_MBdata(self):
        """预计算年度相关数据"""

        self.RefrozenRain = np.zeros_like(self.Tin)
        self.RefrozenMelt = np.zeros_like(self.RefrozenRain)
        self.SnowMelt = np.zeros_like(self.RefrozenRain)
        self.IceMelt = np.zeros_like(self.RefrozenRain)
        self.mb = np.zeros_like(self.RefrozenRain)

        # 预计算降雪矩阵
        self.snowfall = self.Prcpin.copy()
        self.snowfall[self.Tin > R2S] = 0

    def _time_step(self):
        """优化后的并行时间步处理"""
        # 确保所有跟踪器数组已经预分配
        for t in range(len(self.time)):
                    # 确定缓冲区索引
            curr = t % 2
            next_idx = (t + 1) % 2
            year = np.int32(pd.to_datetime(self.time[t]).year)  # 修改这里
            process_timestep_numba(
                # 当前时间步输入数据
                self.Tin[t], self.SolarR[t], self.Prcpin[t], self.snowfall[t],
                self.SImax, self.oct1_mask[t],
                self.PotentialSI_tracker[curr],
                self.Snowpack_tracker[curr],
                self.CurrentSI_tracker[curr],
                
                # 模型参数
                self.MF, self.asnow, self.aice,
                R2S,  # 假设R2S是预定义的常数
                self.glacier_mask,
                
                # 当前时间步输出存储
                self.RefrozenRain[t],
                self.RefrozenMelt[t],
                self.SnowMelt[t],
                self.IceMelt[t],
                self.mb[t],
                
                # 下一时间步状态存储
                self.PotentialSI_tracker[next_idx],
                self.Snowpack_tracker[next_idx],
                self.CurrentSI_tracker[next_idx],
                year
            )

    def save_outputs(self):
        """优化输出存储"""
        # 创建xarray数据集
        ds_out = xr.Dataset(
            {
                "MassBalance": (["time", "lat", "lon"], self.mb),

            },
            coords={
                "time": self.time,
                "lat": self.lat[:, 0],
                "lon": self.lon[0, :],
            }
        )

        # 提取时间范围
        start_date = ds_out.time.min().values  # 2007-10-01
        end_date = ds_out.time.max().values    # 2010-09-30
        # 生成水文年范围（每年10月1日到次年9月30日）
        years = np.arange(
            pd.to_datetime(start_date).year,
            pd.to_datetime(end_date).year + 1
        )
        for i in range(len(years) - 1):
            year1 = years[i]      # 起始年（如2007）
            year2 = years[i + 1]  # 结束年（如2008）
            
            # 定义时间范围
            start_time = f"{year1}-10-01"
            end_time = f"{year2}-09-30"
            
            # 筛选对应时间段的数据
            ds_year = ds_out.sel(time=slice(start_time, end_time))
            
            # 检查数据是否为空（例如2010-10-01后无数据）
            if len(ds_year.time) == 0:
                continue

        
            
            # # 确保目录存在
            # os.makedirs(os.path.dirname(output_path), exist_ok=True)
            # 使用高效压缩存储
            ds_year.to_netcdf(
                path=os.path.join(
                    self.configg['output_path'], f"massbalance/MB_{year1}to{year2}.nc"
            ),
                engine="h5netcdf",
                encoding={
                    "MassBalance": {"zlib": True, "complevel": 3}
                }
            )

        
    def save_outputs_return(self):
        """优化输出存储"""
        # 创建xarray数据集
        ds_out = xr.Dataset(
            {
                "MassBalance": (["time", "lat", "lon"], self.mb)
            },
            coords={
                "time": self.time,
                "lat": self.lat[:, 0],
                "lon": self.lon[0, :],
            }
        )


        return ds_out
        
    def run(self, write=False):
        # print(f"Start computing MassBalance from {self.startyear} to {self.endyear}")
        self._init_trackers()
        self._init_MBdata()
        self._time_step()



if __name__ == "__main__":

        preload = load_MB_data(2015, 2020)

        # mb_model = Massbalance_model(preloaded=preload, aice=1.2103581619338106e-05, asnow=1.232016186873293e-06,
        #                             MF=0.0001843425328763665, prcp_lr=0.00012584262523055516)
        mb_model = Massbalance_model(preloaded=preload, aice=6.623699000391477e-06, asnow= 4.855563209655871e-06,
                            MF=0.0006385778519966759)
        mb_model.run()
        mb_model.save_outputs()

# ##利用预先优化参数表格计算
#     dfparams = pd.read_csv('/home/haima/code/pdd_local/testerror2.csv')
#     # stakes_df = pd.read_excel('/home/haima/code/pdd_local/data/stakes/ParlungNo94_05to23.xlsx')
#     # stakes_df['FROM_YEAR'] = stakes_df['FROM_DATE'].astype(str).str[:4].astype(int)
#     # stakes_df['TO_YEAR'] = stakes_df['TO_DATE'].astype(str).str[:4].astype(int)
#     # # 创建快速查询字典
#     # stake_years = stakes_df[['FROM_YEAR', 'TO_YEAR']].drop_duplicates()
#     # global year_pair_dict
#     # year_pair_dict = {
#     #     (row.FROM_YEAR, row.TO_YEAR): stakes_df[
#     #         (stakes_df.FROM_YEAR == row.FROM_YEAR) & 
#     #         (stakes_df.TO_YEAR == row.TO_YEAR)
#     #     ]
#     #     for _, row in stake_years.iterrows()}
    
#     # errors = []
#     # stake_height = []
#     # yearss = []
#     for year in range(2007,2021,1):
#         iidx = year - 2007
#         parts = dfparams.iloc[iidx, 1].split(",")
#         params = {}
#         for part in parts:
#             if "aice" in part:
#                 params["aice"] = float(part.replace("aice", "").strip())
#             elif "asnow" in part:
#                 params["asnow"] = float(part.replace("asnow", "").strip())
#             elif "mf" in part:
#                 params["mf"] = float(part.replace("mf", "").strip())  # 假设 "mf" 是单参数，没有后面的数字
#             elif "prcplr" in part:
#                 params["prcplr"] = float(part.replace("prcplr", "").strip())

#         preload = load_MB_data(year, year+1)

#         mb_model = Massbalance_model(preloaded=preload, aice=params['aice'], asnow=params['asnow'],
#                                     MF=params['mf'], prcp_lr=params['prcplr'])
#         mb_model.run()
#         mb_model.save_outputs()


##计算每个杆处的误差
        # ref_stakes = year_pair_dict.get((int(year), int(year+1)))

    #             # 向量化计算误差

    #     for _, row in ref_stakes.iterrows():
    #         nearest = ds_mb.MassBalance.sel(
    #             lat=row.POINT_LAT,
    #             lon=row.POINT_LON,
    #             method="nearest"
    #         )
    #         mb_sum = np.nansum(nearest.values) * 1000
    #         error = (mb_sum - row['POINT_BALANCE'])**2
    #         errors.append(error)
    #         stake_height.append(row['POINT_ELEVATION'])
    #         yearss.append(str(f'{year}to{year+1}'))
    # df_save = pd.DataFrame(
    #     {
    #         "year": yearss,
    #         "stake_al":stake_height,
    #         "error": errors,

    #     }
    # )
    # df_save.to_csv('./ss.csv', index=False)