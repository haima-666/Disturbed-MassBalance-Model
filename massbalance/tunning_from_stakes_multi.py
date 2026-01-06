import numpy as np
import xarray as xr
import pandas as pd
import pickle
import sys
import os
from scipy.stats import truncnorm
from MB_multi import load_MB_data, Massbalance_model
# from downscale.downscale_daily import get_climate
import optuna
from optuna.samplers import TPESampler
from scipy.stats import truncnorm
from get_config import get_config
from utils import *
# 获取当前文件的目录
current_dir = os.path.dirname(os.path.abspath(__file__))

# 获取父目录并添加到sys.path
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
from radiation import rad_main

stakes_df = pd.read_excel('/home/haima/code/mass_model/data/stakes/ParlungNo94_05to23.xlsx')
stakes_df['FROM_YEAR'] = stakes_df['FROM_DATE'].astype(str).str[:4].astype(int)
stakes_df['TO_YEAR'] = stakes_df['TO_DATE'].astype(str).str[:4].astype(int)
# 创建快速查询字典
stake_years = stakes_df[['FROM_YEAR', 'TO_YEAR']].drop_duplicates()
global year_pair_dict
year_pair_dict = {
    (row.FROM_YEAR, row.TO_YEAR): stakes_df[
        (stakes_df.FROM_YEAR == row.FROM_YEAR) & 
        (stakes_df.TO_YEAR == row.TO_YEAR)
    ]
    for _, row in stake_years.iterrows()}
config = get_config(2020, 2021)
gdir = load_gdirs(config['rgi_ids'])[0]
with xr.open_dataset(gdir.get_filepath('gridded_data')) as dss:
    # ds = dss.load()
    obs_target_grid = dss.hugonnet_dhdt.values
    gl_mask = dss.glacier_mask.values
obs_target_grid[gl_mask==0] = np.nan
ref_mb_area = np.nanmean(obs_target_grid)



def nsga(start, end):
    from scipy.stats import truncnorm
    from optuna.samplers import NSGAIISampler
    from optuna.visualization import plot_pareto_front
    # 数据预加载部分保持不变...
    # [原有数据加载和预处理代码]
     # 预加载所有年份数据

    # get_climate(start, end)

    # 物理先验约束配置
    prior_config = {
        'aice': (0.000003396*2, 0.00000438),
        'asnow': (0.000001546*2, 0.00000085),
        'mf': (0.0002707*2, 0.0001632),

    }
    #    物理先验约束配置

    preloaded = load_MB_data(start, end)
    def run_model_all_years(params):
        """多年度联合运行模型"""
        total_error = []
        param_history = []
        wholearea_error=[]
  
        model = Massbalance_model(
            preloaded,
            aice=params[0],
            asnow=params[1],
            MF=params[2],
        )
        model.run()
        ds = model.save_outputs_return().MassBalance
        ##计算整个冰川平均mb，与大地卫星做对比
        ds = ds.where(gl_mask==1, np.nan)

        del model
        for i in range(preloaded.config['year_start'], preloaded.config['year_end']):

            start, end = i, i+1
            start_time = np.datetime64(f'{start}-10-01T00:00')
            end_time = np.datetime64(f'{end}-09-30T23:50')
            
            # 筛选对应时间段的数据
            ds_year = ds.sel(time=slice(start_time, end_time))
            df_ref = year_pair_dict.get((start, end))

            year_error = []
            for _, row in df_ref.iterrows():
                nearest = ds_year.sel(
                    
                    lat=row.POINT_LAT,
                    lon=row.POINT_LON,
                    method="nearest"
                )
                nearest = nearest.sel(time = slice(start_time, end_time))
                mb_sum = np.nansum(nearest.values) * 1000
                year_error.append((mb_sum - row['POINT_BALANCE'])**2)
            total_error.append(np.mean(year_error))

            mb_area_mod = np.nanmean(np.sum(ds_year.values, axis=0))
            wholearea_error.append(mb_area_mod)
        modeled_wholeerror = np.mean(wholearea_error)
        del ds
        param_history.append(params)
        target1 = np.mean(total_error)
        target2 = ((abs(modeled_wholeerror - ref_mb_area)*1000))

        return target1, target2**2
        # return abs(mb_area_mod - ref_mb_area)*1000
    
    def objective(trial):
        """多目标优化函数"""
        def generate_parameter(trial, name, mean, std):

            """生成符合截断正态分布的参数"""

            a = (0 - mean) / std  # 左截断点标准化
            b = np.inf            # 右截断点
            
            # 生成建议值（使用逆变换采样）
            uniform_sample = trial.suggest_float(f"{name}_uniform", 0, 1)
            trunc_sample = truncnorm.ppf(uniform_sample, a, b, loc=mean, scale=std)
                # 增加物理约束检查

            return max(trunc_sample, 0)
        # 参数生成逻辑保持不变...
        params = [
            generate_parameter(trial, name, *prior_config[name]) 
            for name in ['aice', 'asnow', 'mf']
        ]

            
        if params[1] >= params[0]:
            # 返回极大误差值惩罚违反约束的情况
            return float('inf')  
        else:
            # 运行模型并获取目标值
            error1, error2 = run_model_all_years(params)
            
            return error1, error2

        

        # 配置多目标优化器
    sampler = NSGAIISampler(
        population_size=50,  # 种群大小（通常建议50-100）
        crossover_prob=0.9,  # 交叉概率
        mutation_prob=0.1,   # 变异概率
        swapping_prob=0.5)   # 基因交换概率


    study = optuna.create_study(
        directions=["minimize", "minimize"],
        sampler=sampler,
        pruner=optuna.pruners.HyperbandPruner()
    )

    # 执行优化（典型贝叶斯优化迭代次数为200-500次）
    study.optimize(objective, n_trials=2000, show_progress_bar=True, n_jobs=8)


    # 添加参数反向转换函数
    def uniform_to_physical(uniform_val, mean, std):
        a = (0 - mean) / std
        b = np.inf
        return truncnorm.ppf(uniform_val, a, b, loc=mean, scale=std)


    pareto_front = study.best_trials
    # 2. 打印Pareto前沿解
    def select_compromise_solution(pareto_trials):
        """选择距离原点最近的解作为折衷解"""
        # 计算两个目标的最小值（用于归一化）
        min_target1 = min(trial.values[0] for trial in pareto_trials)
        min_target2 = min(trial.values[1] for trial in pareto_trials)
        max_target1 = max(trial.values[0] for trial in pareto_trials)
        max_target2 = max(trial.values[1] for trial in pareto_trials)

        best_trial = None
        min_distance = float("inf")

        for trial in pareto_trials:
            # 归一化目标值（使其在 [0, 1] 范围内）
            norm_target1 = (trial.values[0] - min_target1) / (max_target1 - min_target1)
            norm_target2 = (trial.values[1] - min_target2) / (max_target2 - min_target2)
            
            # 计算到理想点 (0, 0) 的欧式距离（越小越好）
            distance = np.sqrt(norm_target1 ** 2 + norm_target2 ** 2)

            if distance < min_distance:
                min_distance = distance
                best_trial = trial

        return best_trial

    def select_weight_trail(pareto_trials, obs_error_weight=0.7):
        """选择加权最小距离解（观测误差权重更高）"""
        # 1. 计算目标范围（用于归一化）
        target1_range = max(t.values[0] for t in pareto_trials) - min(t.values[0] for t in pareto_trials)
        target2_range = max(t.values[1] for t in pareto_trials) - min(t.values[1] for t in pareto_trials)
        
        # 2. 防止除以零（当所有解相同时）
        if target1_range == 0: target1_range = 1
        if target2_range == 0: target2_range = 1

        best_trial = None
        min_distance = float("inf")

        for trial in pareto_trials:
            # 3. 归一化目标值 + 加权（权重和需为1）
            norm_target1 = (trial.values[0] - min(t.values[0] for t in pareto_trials)) / target1_range * obs_error_weight
            norm_target2 = (trial.values[1] - min(t.values[1] for t in pareto_trials)) / target2_range * (1 - obs_error_weight)
            
            # 4. 计算加权距离（观测误差占比更高）
            distance = np.sqrt(norm_target1**2 + norm_target2**2)

            if distance < min_distance:
                min_distance = distance
                best_trial = trial

        return best_trial

    # 1. 获取 Pareto 前沿解
    pareto_front = study.best_trials  # 获取所有非支配解
    # 2. 选择折衷解（如最小距离法）
    best_compromise = select_weight_trail(pareto_front)
    # 3. 提取参数
    best_params = best_compromise.params
    best_aice = uniform_to_physical(best_params['aice_uniform'], prior_config['aice'][0], prior_config['aice'][1])
    best_asnow = uniform_to_physical(best_params['asnow_uniform'], prior_config['asnow'][0], prior_config['asnow'][1])
    best_mf = uniform_to_physical(best_params['mf_uniform'], prior_config['mf'][0], prior_config['mf'][1])

    # 输出结果
    print(f"最优折衷解（最小距离）: Trial {best_compromise.number}")
    print(f"  Target1 (观测误差): {best_compromise.values[0]:.4f}")
    print(f"  Target2 (全局偏差): {best_compromise.values[1]:.4f}")
    print(f"  aice: {best_aice}")
    print(f"  asnow: {best_asnow}")
    print(f"  mf: {best_mf}")

    
    return best_compromise.values[0], best_compromise.values[1], best_aice, best_asnow, best_mf
    
def single_year_error():
    params  = []
    time = []
    best_obs = []
    best_remote = []

    start, end = 2015, 2019
    a,b, aice, asnow, mf = nsga(start, end)
    pastr = f"aice{aice},asnow{asnow},mf{mf}"



    # dfdict = {
    #     "year":time,
    #     "param":params,
    #     'error_obs':best_obs,
    #     'error_remote':best_remote
    #         }
    # df = pd.DataFrame(dfdict)
    # df.to_csv('./testerror2.csv', index=False)

single_year_error()
    

