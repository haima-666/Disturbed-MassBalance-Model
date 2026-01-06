import matplotlib.pyplot as plt
import xarray as xr 
import numpy as np
import os
import sys



# 获取父目录并添加到sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
from utils import *



class MB_figure():
    def __init__(self):
        
        self.mb_path = '/home/haima/code/mass_model/data/output/massbalance'
        self.gdir = load_gdirs(['RGI60-15.11693'])[0]
        with xr.open_dataset(self.gdir.get_filepath('gridded_data')) as ds:
            self.glacier_mask = ds.glacier_mask.values

    def get_mb(self, year):


        filename = f"MB_{year}to{year+1}.nc"
        mb = xr.open_dataset(os.path.join(self.mb_path, filename))

        mb_area_grid = mb.MassBalance.values
        time_info = mb.time
        mb_onglacier = mb_area_grid.copy()
        mb_onglacier = np.where(self.glacier_mask==1, mb_area_grid, np.nan) 
        mb_areamean = np.nanmean(mb_onglacier, axis=(1,2))
            # 找到 2月28日、29日 的索引
        if (((year+1) % 4)==0 and (year+1) % 100 != 0) or ((year+1) % 400 == 0):
            feb28_mask = (time_info.dt.month == 2) & (time_info.dt.day == 28)
            feb29_mask = (time_info.dt.month == 2) & (time_info.dt.day == 29)
            idx_feb28 = np.where(feb28_mask)[0]  # 例如 150
            idx_feb29 = np.where(feb29_mask)[0]  # 例如 151
            # 计算 2月28和29日的平均值
            mb_feb28_29_avg = (mb_areamean[idx_feb28] + mb_areamean[idx_feb29])
        
            # 覆盖 2月28日 为平均值
            mb_areamean[idx_feb28] = mb_feb28_29_avg
            
            # 删除 2月29日（第366天）
            mb_areamean = np.delete(mb_areamean, idx_feb29, axis=0)
            time_info = time_info.where(~feb29_mask, drop=True)  # 删除 Feb29
        else:
            pass
        return mb_areamean, time_info


    def get_multimean_mb(self, start, end):
        mb_eachyear = []
        for year in range(start, end):
            mb, _ = self.get_mb(year)
            mb_cumsum = np.cumsum(mb)
            mb_eachyear.append(mb_cumsum)
        mb_mean = np.mean(np.array(mb_eachyear), axis=0)
        mb_std = np.std(np.array(mb_eachyear), axis=0)

        return mb_mean, mb_std
    


    def cumsum_plot(self, year):
        mb_year, time_info = self.get_mb(year)
        time_info = pd.to_datetime(time_info)
        # multi_mbmean, multi_mbstd = self.get_multimean_mb(2007, 2016)

        # # 创建带有科研级美学的图形
        # plt.figure(figsize=(10, 6), dpi=150)  # 高分辨率大图
        # plt.style.use('seaborn-v0_8')
        # # 1. 绘制均值线（虚线） - 更精细的线条设置
        # plt.plot(time_info, multi_mbmean, 
        #         color='#333333',  # 深灰色
        #         linestyle='--', 
        #         linewidth=1.0,
        #         dashes=(5, 2),  # 自定义虚线样式
        #         label='2006-2016 Mean')
        # # 2. 绘制标准差区域 - 更科学的透明度设置
        # # 2σ区域
        # plt.fill_between(time_info, 
        #                 multi_mbmean - 2*multi_mbstd, 
        #                 multi_mbmean + 2*multi_mbstd,
        #                 color='#1f77b4',  # matplotlib标准蓝色
        #                 alpha=0.15, 
        #                 label='±2sigma')
        # # 1σ区域（叠加在2σ之上）
        # plt.fill_between(time_info,
        #                 multi_mbmean - multi_mbstd, 
        #                 multi_mbmean + multi_mbstd,
        #                 color='#1f77b4',
        #                 alpha=0.3,
        #                 label='±1 sigma')
        # for year in range(2013,2016):
        #     mb_year, _ = self.get_mb(year)
        #     mb_year = np.cumsum(mb_year)
        #     plt.plot(time_info, mb_year, 
        #             linewidth=1.0,
        #             linestyle= '-',  # 添加数据点标记
        #             label=f'{year}-{year+1}')

        mb_year = np.cumsum(mb_year)
        # plt.plot(time_info, mb_year, 
        #         linewidth=1.0,
        #         linestyle= '-',  # 添加数据点标记
        #         label=f'{year}-{year+1}')  
        # # 4. 添加完整标签和标题
        # plt.xlabel('Date', fontsize=12, labelpad=10)
        # plt.ylabel('MassBalance (m w.e.)', fontsize=12, labelpad=10)
        # plt.title('Parlung No.94',
        #         fontsize=14, pad=20, fontweight='bold')
        # # 5. 专业图例设置
        # legend = plt.legend(fontsize=10, 
        #                 frameon=True,
        #                 framealpha=0.8,
        #                 edgecolor='black',
        #                 bbox_to_anchor=(1.05, 1),  # 外部右侧图例
        #                 loc='upper left')
        # # 6. 网格和边框设置
        # plt.grid(True, linestyle=':', alpha=0.7)
        # plt.box(True)
        # # 7. 调整坐标轴范围（自动扩展5%留白）
        # x_pad = (time_info[-1] - time_info[0]) * 0.05
        # plt.xlim(time_info[0] - x_pad, time_info[-1] + x_pad)
        # y_min = -2
        # y_max = 0.7
        # y_pad = (y_max - y_min) * 0.1
        # plt.ylim(y_min - y_pad, y_max + y_pad)
        # # 8. 保存高分辨率图片
        # plt.tight_layout()  # 自动调整边距

        return mb_year, time_info
        # plt.savefig('./plot/figure_plot/cumsum_MB_P94.jpg', dpi=150)
        # plt.show()

    def monthly_plot(self):
        mb_mean, mb_std, _ = self.get_mb(2006, 2016)
        mb_2021, _, time_info = self.get_mb(2020, 2021)


    def yearly_bar(self, start, end):
        
        mb_annual = []
        mb_winter = []
        mb_summer = []

        def read_monly_mb(start, end):
            for i in range(start, end):
                filename = f"MB_{i}to{i+1}.nc"
                mb = xr.open_dataset(os.path.join(self.mb_path, filename))
                mb_monthly = mb.MassBalance.resample(time='1ME').sum()

                mb_masked = mb_monthly.copy()
                mb_masked = xr.where(self.glacier_mask==1, mb_masked, np.nan) 
                summer_data = mb_masked.sel(
                    time=slice(np.datetime64(f"{i+1}-06-01T00:00") , np.datetime64(f"{i+1}-09-30T23:00"))
                    )
                winter_data = mb_masked.sel(
                    time=slice(np.datetime64(f"{i}-10-01T00:00") , np.datetime64(f"{i+1}-05-31T23:00"))
                    )
                mb_annual.append(np.nanmean(np.nansum(mb_masked.values, axis=0)))
                mb_summer.append(np.nanmean(np.nansum(summer_data.values, axis=0)))
                mb_winter.append(np.nanmean(np.nansum(winter_data.values, axis=0)))
        read_monly_mb(start, end)
        time = np.arange(start, end)
        fig, ax = plt.subplots(figsize=(10, 6))  # 定义画布
        # 绘制堆叠柱状图（bottom 控制堆叠）

        ax.bar(
            time,
            mb_summer,
            label="SUMMER",
            color="#e74c3c",   # 红色
            edgecolor="white",
            linewidth=0.7
        )    

        ax.bar(
            time,
            mb_winter,
            label="WINTER",
            color="#3498db",   # blue
            edgecolor="white",
            linewidth=0.7
        )  

        ax.bar(
            time, 
            mb_annual, 
            label="ANNUAL", 
            color= 'grey',  # 蓝色
            edgecolor="white",  # 边框颜色
            linewidth=0.7      # 边框线宽
        )

        # 美化图表
        ax.set_title("Parlung No.94 2006-2020", fontsize=14, pad=20)  # 标题
        ax.set_xlabel("YEAR", fontsize=12)  # X轴标签
        ax.set_ylabel("MassBalance", fontsize=12)  # Y轴标签
        ax.legend(loc="upper left")  # 图例
        ax.grid(axis="y", linestyle="--", alpha=0.4)  # 水平虚线网格线
        plt.tight_layout()  # 防止标签重叠
        plt.savefig('./plot/figure_plot/annual_MB_P94.jpg', dpi=150)
        plt.show()

    def disturb_mb(self, year):
        filename = f"MB_{year}to{year+1}.nc"
        mb = xr.open_dataset(os.path.join(self.mb_path, filename))
        year_MBsum = np.nansum(mb.MassBalance.values, axis=0)
        year_MBsum = np.where(self.glacier_mask == 1, year_MBsum, np.nan)
        lon, lat = self.gdir.grid.ll_coordinates
        ref_lon, ref_lat = lon[0,0], lat[0,0]
        
        # 2. 配置地理参考
        dx, dy = 33, 33  
        
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.colors import BoundaryNorm

        # 定义颜色节点和区间
        colors = [
            "#1A237E",  # 深蓝
            "#0D47A1",  # 暗蓝
            "#1976D2",  # 蓝
            "#42A5F5",  # 浅蓝
            "#90CAF9",  # 更浅的蓝
            "#E3F2FD",  # 淡蓝（接近白）
            "#B0C4DE",    # 白
            "#FFF3E0",  # 淡橘黄
            "#FFA000",  # 橘黄
            "#FB8A00F2",  # 深橘黄
            "#E53935",  # 红
            "#B71C1C",  # 深红
            "#212121"   # 接近黑
        ][::-1]
        # 找到 year_MBsum 的最大和最小值
        min_val = np.nanmin(year_MBsum)
        max_val = np.nanmax(year_MBsum)
        bounds = np.linspace(min_val, max_val, len(colors) - 1)  # 生成均匀的分段区间
        # 创建颜色映射和归一化
        cmap = LinearSegmentedColormap.from_list("custom_cmap", colors, N=len(colors) - 1)
        norm = BoundaryNorm(bounds, cmap.N)
        # 假设空间参考（可根据实际数据调整）
        ref_lon, ref_lat = 0, 0  # 起始经纬度
        dx, dy = 0.1, 0.1        # 每个像素代表的经度和纬度跨度
        # 绘制图像
        plt.figure(figsize=(8, 6))
        im = plt.imshow(
            year_MBsum, 
            extent=(ref_lon, ref_lon + year_MBsum.shape[1] * dx,
                                              ref_lat + year_MBsum.shape[0] * dy, ref_lat),
            cmap=cmap, 
            norm=norm,
            aspect='auto'  # 保持长宽比
        )
        # 添加颜色条（colorbar）
        cbar = plt.colorbar(
            im, 
            ticks=bounds, 
            label="Surface Mass Balance (m w.e.)",  
            pad=0.02,  # 调整间距
            shrink=0.5  # 调整长度
        )
        cbar.ax.set_yticklabels([f"{val:.1f}" for val in bounds])  # 设置颜色条刻度标签
        # 添加标题和坐标轴标签
        plt.title("Glacier Surface Mass Balance Visualization")  
        plt.xlabel("Longitude (°E)")
        plt.ylabel("Latitude (°N)")
        plt.tight_layout()  # 自动调整布局
        # plt.savefig('./plot/figure_plot/dsiturb2021_MB_P94.jpg', dpi=150)
        plt.show()

    def altitude_mb(self, start, end):

        with xr.open_dataset(self.gdir.get_filepath('gridded_data')) as dss:
            gridded_ds = dss.load()
            gridded_ds = gridded_ds.astype('float32')
            ref_dem = gridded_ds.topo.data  # 高分辨率 DEM
            ref_dem = np.where(self.glacier_mask == 1, ref_dem, np.nan)

        mb_years = {}
        for i in range(start, end):
            filename = f"MB_{i}to{i+1}.nc"
            mb = xr.open_dataset(os.path.join(self.mb_path, filename))
            year_MBsum = np.nansum(mb.MassBalance.values, axis=0)
            year_MBsum = np.where(self.glacier_mask == 1, year_MBsum, np.nan)
            mb_years[f"{i}"] = (year_MBsum)
        
        def calculate_elevation_bins(ref_dem, mb_data, bins=50):
            """计算海拔区间内的平均物质平衡和平均海拔."""
            # 提取有效海拔值
            valid_elev = ref_dem[~np.isnan(ref_dem)]
            min_elev, max_elev = np.nanmin(valid_elev), np.nanmax(valid_elev)
            
            # 生成海拔区间
            elevation_bins = np.linspace(min_elev, max_elev, bins + 1)
            bin_centers = (elevation_bins[:-1] + elevation_bins[1:]) / 2  # 区间中点作为平均海拔
            
            # 初始化输出
            mean_mb_per_bin = np.zeros(bins)
            mean_elev_per_bin = np.zeros(bins)
            
            for i in range(bins):
                # 提取当前海拔区间内的DEM和MB数据
                mask = (ref_dem >= elevation_bins[i]) & (ref_dem < elevation_bins[i + 1])
                mb_in_bin = mb_data[mask]
                
                # 计算平均值（忽略NaN）
                mean_mb_per_bin[i] = np.nanmean(mb_in_bin)
                mean_elev_per_bin[i] = np.nanmean(ref_dem[mask])
            
            return mean_elev_per_bin, mean_mb_per_bin
       
        for year in mb_years.keys():
            mean_al, mean_mb = calculate_elevation_bins(ref_dem, mb_years[year])
            plt.plot(mean_mb, mean_al, label = year)
            plt.legend()
                # 添加标题和坐标轴标签
        plt.title("Glacier Surface Mass Balance Visualization")  
        plt.savefig('./plot/figure_plot/AL_MB_P94.jpg', dpi=150)
        plt.show()


ff = MB_figure()
mb2005, _ = ff.cumsum_plot(2015)
mb2006, _ = ff.cumsum_plot(2016)
mb2007, _ = ff.cumsum_plot(2017)
mb2008, timee = ff.cumsum_plot(2018)
mb2009, _ = ff.cumsum_plot(2019)
plt.plot(timee, mb2005, label='2015-2016')
plt.plot(timee, mb2006, label='2016-2017')
plt.plot(timee, mb2007, label='2017-2018')
plt.plot(timee, mb2008, label='2018-2019')
plt.plot(timee, mb2009, label='2019-2020')
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend()
plt.show()