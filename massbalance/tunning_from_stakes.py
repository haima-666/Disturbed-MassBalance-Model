import numpy as np
import xarray as xr
import pandas as pd
import pickle
import sys
import os
from scipy.stats import truncnorm
from MassBalance_final import load_MB_data, Massbalance_model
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

stakes_df = pd.read_excel('/home/haima/code/pdd_local/data/stakes/ParlungNo94_05to23.xlsx')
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


def bys2(start, end):
    from scipy.stats import truncnorm
    # 数据预加载部分保持不变...
    # [原有数据加载和预处理代码]
     # 预加载所有年份数据

    # get_climate(start, end)

    # 物理先验约束配置
    prior_config = {
        'aice': (0.000003396*2, 0.00000438*2),
        'asnow': (0.000001546*2, 0.00000085*2),
        'mf': (0.0002707*2, 0.0001632*2),
        'tp_lr': (0.0, 0.001),
    }
    #    物理先验约束配置

    preloaded = load_MB_data(start, end)
    def run_model_all_years(params):
        """多年度联合运行模型"""
        total_error = []
        param_history = []
        
  
        model = Massbalance_model(
            preloaded,
            aice=params[0],
            asnow=params[1],
            MF=params[2],
            prcp_lr=params[3],
        )
        model.run()
        ds = model.save_outputs_return().MassBalance
        ##计算整个冰川平均mb，与大地卫星做对比
        ds = ds.where(gl_mask==1, np.nan)
        mb_area_mod = np.nanmean(np.sum(ds.values, axis=0))
        del model
        for i in range(preloaded.config['year_start'], preloaded.config['year_end']):

            start, end = i, i+1
            start_time = np.datetime64(f'{start}-10-01T00:00')
            end_time = np.datetime64(f'{end}-09-30T23:50')
            df_ref = year_pair_dict.get((start, end))

            year_error = []
            for _, row in df_ref.iterrows():
                nearest = ds.sel(
                    
                    lat=row.POINT_LAT,
                    lon=row.POINT_LON,
                    method="nearest"
                )
                nearest = nearest.sel(time = slice(start_time, end_time))
                mb_sum = np.nansum(nearest.values) * 1000
                year_error.append((mb_sum - row['POINT_BALANCE'])**2)
            total_error.append(np.mean(year_error))
        del ds
        param_history.append(params)
        target1 = np.mean(total_error)
        target2 = ((abs(mb_area_mod - ref_mb_area)*1000))

        return target1*target2
        # return abs(mb_area_mod - ref_mb_area)*1000
    
    def objective(trial):
        """多目标优化函数"""
        def generate_parameter(trial, name, mean, std):

            """生成符合截断正态分布的参数"""
            # 计算截断正态分布的a/b参数
            if name == 't_lr':
                lower = -1.0  # 左截断点标准化
                upper = 0.5        # 右截断点
                
                        # 标准化截断点
                a = (lower - mean) / std      # = -3.5
                b = (upper - mean) / std      # = 8.5
                # 优化采样（更稳健）
                uniform_sample = trial.suggest_float(f"{name}_uniform", 0, 1)
                trunc_sample = truncnorm.ppf(uniform_sample, a, b, loc=mean, scale=std)

                return trunc_sample 
            else:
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
            for name in ['aice', 'asnow', 'mf', 'tp_lr']
        ]

            
        if params[1] >= params[0]:
            # 返回极大误差值惩罚违反约束的情况
            return float('inf')  
        else:
            # 运行模型并获取目标值
            avg_error = run_model_all_years(params)
            
            return avg_error
    def objective2(gdir):
            with xr.open_dataset(gdir.get_filepath('gridded_data')) as ds:
                glacier_mask = ds.glacier_mask.values
                hugonet = ds.hugonet_dhdt.values
                hugonet = np.where(glacier_mask==1, hugonet, np.nan) 
                hugonet_mean = np.nanmean(hugonet)
                model_mean = np.nansum(ds.values)
                # 初始化贝叶斯优化器
    sampler = TPESampler(
        consider_prior=True,
        prior_weight=1.0,
        multivariate=True
    )

    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        pruner=optuna.pruners.HyperbandPruner()
    )

    # 执行优化（典型贝叶斯优化迭代次数为200-500次）
    study.optimize(objective, n_trials=700, show_progress_bar=True, n_jobs=1)

    # 获取最佳参数
    best_params = study.best_params
    # 添加参数反向转换函数
    def uniform_to_physical(uniform_val, mean, std):
        a = (0 - mean) / std
        b = np.inf
        return truncnorm.ppf(uniform_val, a, b, loc=mean, scale=std)


    best_aice = uniform_to_physical(best_params['aice_uniform'], prior_config['aice'][0], prior_config['aice'][1])
    best_asnow = uniform_to_physical(best_params['asnow_uniform'], prior_config['asnow'][0], prior_config['asnow'][1])
    best_mf = uniform_to_physical(best_params['mf_uniform'], prior_config['mf'][0], prior_config['mf'][1])
    best_prcp_lr = uniform_to_physical(best_params['tp_lr_uniform'], prior_config['tp_lr'][0], prior_config['tp_lr'][1])
    best_value = study.best_value

    print(best_aice)
    print(best_asnow)
    print(best_mf)
    print(best_prcp_lr)
    print(best_value)

    

    return best_aice, best_asnow, best_mf, best_prcp_lr,best_value



def nsga4(start, end):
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
        'tp_lr': (0.005, 0.002),

    }
    #    物理先验约束配置

    preloaded = load_MB_data(start, end)
    def run_model_all_years(params):
        """多年度联合运行模型"""
        total_error = []
        param_history = []
        
  
        model = Massbalance_model(
            preloaded,
            aice=params[0],
            asnow=params[1],
            MF=params[2],
            prcp_lr=params[3],
        )
        model.run()
        ds = model.save_outputs_return().MassBalance
        ##计算整个冰川平均mb，与大地卫星做对比
        ds = ds.where(gl_mask==1, np.nan)
        mb_area_mod = np.nanmean(np.sum(ds.values, axis=0))
        del model
        for i in range(preloaded.config['year_start'], preloaded.config['year_end']):

            start, end = i, i+1
            start_time = np.datetime64(f'{start}-10-01T00:00')
            end_time = np.datetime64(f'{end}-09-30T23:50')
            df_ref = year_pair_dict.get((start, end))

            year_error = []
            for _, row in df_ref.iterrows():
                nearest = ds.sel(
                    
                    lat=row.POINT_LAT,
                    lon=row.POINT_LON,
                    method="nearest"
                )
                nearest = nearest.sel(time = slice(start_time, end_time))
                mb_sum = np.nansum(nearest.values) * 1000
                year_error.append((mb_sum - row['POINT_BALANCE'])**2)
            total_error.append(np.mean(year_error))
        del ds
        param_history.append(params)
        target1 = np.mean(total_error)
        target2 = ((abs(mb_area_mod - ref_mb_area)*1000))

        return target1, target2**2
        # return abs(mb_area_mod - ref_mb_area)*1000
    
    def objective(trial):
        """多目标优化函数"""
        def generate_parameter(trial, name, mean, std):

            """生成符合截断正态分布的参数"""
            # 计算截断正态分布的a/b参数
            if name == 't_lr':
                lower = -1.0  # 左截断点标准化
                upper = 0.5        # 右截断点
                
                        # 标准化截断点
                a = (lower - mean) / std      # = -3.5
                b = (upper - mean) / std      # = 8.5
                # 优化采样（更稳健）
                uniform_sample = trial.suggest_float(f"{name}_uniform", 0, 1)
                trunc_sample = truncnorm.ppf(uniform_sample, a, b, loc=mean, scale=std)

                return trunc_sample 
            else:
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
            for name in ['aice', 'asnow', 'mf', 'tp_lr']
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
    study.optimize(objective, n_trials=3000, show_progress_bar=True, n_jobs=8)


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
    best_prcp_lr = uniform_to_physical(best_params['tp_lr_uniform'], prior_config['tp_lr'][0], prior_config['tp_lr'][1])
    # 输出结果
    print(f"最优折衷解（最小距离）: Trial {best_compromise.number}")
    print(f"  Target1 (观测误差): {best_compromise.values[0]:.4f}")
    print(f"  Target2 (全局偏差): {best_compromise.values[1]:.4f}")
    print(f"  aice: {best_aice}")
    print(f"  asnow: {best_asnow}")
    print(f"  mf: {best_mf}")
    print(f"  prcp_lr: {best_prcp_lr}")
    
    return best_compromise.values[0], best_compromise.values[1], best_aice, best_asnow, best_mf, best_prcp_lr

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
        mb_area_mod = np.nanmean(np.sum(ds.values, axis=0))
        del model
        for i in range(preloaded.config['year_start'], preloaded.config['year_end']):

            start, end = i, i+1
            start_time = np.datetime64(f'{start}-10-01T00:00')
            end_time = np.datetime64(f'{end}-09-30T23:50')
            df_ref = year_pair_dict.get((start, end))

            year_error = []
            for _, row in df_ref.iterrows():
                nearest = ds.sel(
                    
                    lat=row.POINT_LAT,
                    lon=row.POINT_LON,
                    method="nearest"
                )
                nearest = nearest.sel(time = slice(start_time, end_time))
                mb_sum = np.nansum(nearest.values) * 1000
                year_error.append((mb_sum - row['POINT_BALANCE'])**2)
            total_error.append(np.mean(year_error))
        del ds
        param_history.append(params)
        target1 = np.mean(total_error)
        target2 = ((abs(mb_area_mod - ref_mb_area)*1000))

        return target1, target2**2
        # return abs(mb_area_mod - ref_mb_area)*1000
    
    def objective(trial):
        """多目标优化函数"""
        def generate_parameter(trial, name, mean, std):

            """生成符合截断正态分布的参数"""
            # 计算截断正态分布的a/b参数
            if name == 't_lr':
                lower = -1.0  # 左截断点标准化
                upper = 0.5        # 右截断点
                
                        # 标准化截断点
                a = (lower - mean) / std      # = -3.5
                b = (upper - mean) / std      # = 8.5
                # 优化采样（更稳健）
                uniform_sample = trial.suggest_float(f"{name}_uniform", 0, 1)
                trunc_sample = truncnorm.ppf(uniform_sample, a, b, loc=mean, scale=std)

                return trunc_sample 
            else:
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
    study.optimize(objective, n_trials=3000, show_progress_bar=True, n_jobs=8)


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
    i=2020
    start, end = i, i+1
    a,b, aice, asnow, mf = nsga(start, end)
    pastr = f"aice{aice},asnow{asnow},mf{mf},prcplr{prcplr}"
    params.append(pastr)
    time.append(f"{i}to{i+1}")
    best_obs.append(a)
    best_remote.append(b)


    # dfdict = {
    #     "year":time,
    #     "param":params,
    #     'error_obs':best_obs,
    #     'error_remote':best_remote
    #         }
    # df = pd.DataFrame(dfdict)
    # df.to_csv('./testerror2.csv', index=False)

single_year_error()
    
# def nsga2():
#     import numpy as np
#     from scipy.stats import truncnorm
#     stakes_df = pd.read_excel('/home/haima/code/pdd_local/data/stakes/ParlungNo94_05to23.xlsx')
#     stakes_df['FROM_YEAR'] = stakes_df['FROM_DATE'].astype(str).str[:4].astype(int)
#     stakes_df['TO_YEAR'] = stakes_df['TO_DATE'].astype(str).str[:4].astype(int)
#     # 创建快速查询字典
#     stake_years = stakes_df[['FROM_YEAR', 'TO_YEAR']].drop_duplicates()
#     global year_pair_dict
#     year_pair_dict = {
#         (row.FROM_YEAR, row.TO_YEAR): stakes_df[
#             (stakes_df.FROM_YEAR == row.FROM_YEAR) & 
#             (stakes_df.TO_YEAR == row.TO_YEAR)
#         ]
#         for _, row in stake_years.iterrows()}
    
#     # years = [(2007, 2008), (2009, 2010), (2015, 2016), (2020,2021), (2021, 2022)]
#     # preloaded_dict = {year: load_MB_data(year[0], year[1]) for year in years}

#     # 物理先验约束配置
#     # prior_config = {
#     #     'aice': (0.000003396, 0.00000438),
#     #     'asnow': (0.000001546, 0.00000085),
#     #     'mf': (0.0002707, 0.0001632),
#     #     'tp_lr': (0.0, 0.001),
#     # }
#        # 物理先验约束配置
#     prior_config = {
#         'aice': (0.000003396*2, 0.00001),
#         'asnow': (0.000001546*2, 0.000001),
#         'mf': (0.0002707*2, 0.001),
#         'tp_lr': (0.0, 0.001),
#     }
    
#     preloaded = load_MB_data(2011, 2012)

#     def run_model_all_years(params, prior_means):
#         """多年度联合运行模型，返回平均误差和参数稳定性指标"""
#         total_error = []
        
#         # 创建并运行模型
#         model = Massbalance_model(
#             preloaded,
#             aice=params[0],
#             asnow=params[1],
#             MF=params[2],
#             prcp_lr=params[3]
#         )
#         model.run()
#         ds = model.save_outputs_return().MassBalance
        
#         # 计算各年度误差
#         for i in range(preloaded.config['year_start'], preloaded.config['year_end']):
#             start, end = i, i+1
#             start_time = np.datetime64(f'{start}-10-01T00:00')
#             end_time = np.datetime64(f'{end}-09-30T23:50')
#             df_ref = year_pair_dict.get((start, end))

#             year_error = []
#             for _, row in df_ref.iterrows():
#                 nearest = ds.sel(
#                     lat=row.POINT_LAT,
#                     lon=row.POINT_LON,
#                     method="nearest"
#                 ).sel(time=slice(start_time, end_time))
                
#                 mb_sum = np.nansum(nearest.values) * 1000
#                 year_error.append((mb_sum - row['POINT_BALANCE'])**2)
            
#             total_error.append(np.mean(year_error))
        
#         # 计算参数稳定性（与先验均值的平方差）
#         param_variation = np.sum((np.array(params) - np.array(prior_means)))**2
        
#         return np.mean(total_error), param_variation

#     def generate_parameter(trial, name, mean, std, upper=None):
#         """生成符合截断正态分布的参数（支持上限约束）"""
#         lower = 0  # 默认下限为0
        
#         # 特殊处理温度递减率参数
#         if name == 't_lr':
#             lower = -1.0
#             upper = 0.5
#         else:
#             upper = upper if upper is not None else np.inf
        
#         # 计算截断范围
#         a = (lower - mean) / std
#         b = (upper - mean) / std
        
#         # 使用均匀采样进行逆变换
#         uniform_sample = trial.suggest_float(f"{name}_uniform", 0, 1)
#         trunc_sample = truncnorm.ppf(uniform_sample, a, b, loc=mean, scale=std)
        
#         # 确保在物理约束范围内
#         return np.clip(trunc_sample, lower, upper)

#     def objective(trial):
#         """多目标优化函数"""
#         # 获取先验分布参数
#         prior_config = {
#             'aice': (0.5, 0.1),
#             'asnow': (0.3, 0.1),
#             'mf': (0.01, 0.005),
#             't_lr': (-0.6, 0.2)
#         }
        
#         # 生成参数（确保参数顺序和约束）
#         aice = generate_parameter(trial, 'aice', *prior_config['aice'])
#         asnow = generate_parameter(trial, 'asnow', *prior_config['asnow'], upper=aice)
#         mf = generate_parameter(trial, 'mf', *prior_config['mf'])
#         t_lr = generate_parameter(trial, 't_lr', *prior_config['t_lr'])
        
#         params = [aice, asnow, mf, t_lr]
        
#         # 运行模型并获取目标值
#         prior_means = [v[0] for v in prior_config.values()]
#         avg_error, param_variation = run_model_all_years(params, prior_means)
        
#         return avg_error, param_variation

#     # 创建多目标优化study
#     study = optuna.create_study(
#         directions=["minimize", "minimize"],
#         sampler=optuna.samplers.NSGAIISampler(),
#         study_name="multi_obj_optimization"
#     )

#     # 运行优化（根据计算资源调整试验次数）
#     study.optimize(objective, n_trials=1000)

#     # 提取Pareto前沿解集
#     pareto_front = study.best_trials

#     # 获取前50个最佳参数组合
#     top_params = []
#     for trial in pareto_front:
#         params = [
#             trial.params['aice_uniform'],
#             trial.params['asnow_uniform'],
#             trial.params['mf_uniform'],
#             trial.params['t_lr_uniform']
#         ]
#         top_params.append(params)
#         if len(top_params) >= 50:
#             break

#     # 保存结果
#     import pandas as pd
#     results = []
#     for trial in pareto_front:
#         results.append({
#             'params': trial.params,
#             'values': trial.values
#         })
#     pd.DataFrame(results).to_csv('pareto_front_results.csv', index=False)
# nsga2()

# def nsga():
#         # 使用NSGA-II算法
#         study = optuna.create_study(
#             directions=["minimize", "minimize", "minimize"],
#             sampler=optuna.samplers.NSGAIISampler(
#                 population_size=50,
#                 crossover_prob=0.9,
#                 mutation_prob=0.1
#             )
#         )

#         # 优化执行
#         study.optimize(objective, n_trials=10000, show_progress_bar=True, n_jobs=12)

#         # 帕累托前沿提取
#         pareto_front = study.best_trials
#         # 后处理阶段生成参数集合
#         def save_pareto_front_to_csv(study, filename="pareto_front.csv"):
#             """Save Pareto front trials to CSV file"""
#             pareto_trials = study.best_trials
            
#             # Prepare data
#             data = []
#             for trial in pareto_trials:
#                 row = {
#                     'trial_number': trial.number,
#                     'values': trial.values,
#                     'avg_error': trial.values[0],
#                     'param_variation': trial.values[1],
#                     'constraint_violation': trial.values[2],
#                     **trial.params
#                 }
#                 data.append(row)
            
#             # Create DataFrame and save
#             df = pd.DataFrame(data)
#             df.to_csv(filename, index=False)
#             print(f"Saved Pareto front with {len(df)} solutions to {filename}")
#             return df

#         # After your optimization:
#         pareto_df = save_pareto_front_to_csv(study, "./mb_optimization_pareto_front.csv")
