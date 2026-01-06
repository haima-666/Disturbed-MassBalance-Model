import geopandas as gpd
import shapely
import rasterio
import numpy as np
from rasterio.mask import mask

shp_path = gpd.read_file('/home/haima/code/WRF1/glac_boundary/p94.shp')

raster_path = '/mnt/f/GeoData/hugonet/05to10/dhdt/N29E096_2005-01-01_2010-01-01_dhdt.tif'

with rasterio.open(raster_path) as src:
    raster_data = src.read(1)  # 获取第一个波段
    raster_crs = src.crs  # 获取栅格 CRS（EPSG:32647）
    raster_transform = src.transform  # 获取仿射变换


gdf = gpd.read_file(shp_path)  
# 3. 投影转换（shp → 栅格CRS）
gdf = gdf.to_crs(raster_crs)  # 转为 EPSG:32647 以匹配栅格
# 4. 提取面要素内的栅格格点
masked_data, masked_transform = mask(
    dataset=src,
    shapes=gdf.geometry,
    crop=True,   # 裁剪到面范围
    all_touched=True,  # 包含所有接触到的像元
    filled=True,  # 填充无效值
    nodata=np.nan  # 设置无效值为 NaN
)
# 5. 计算有效栅格值的平均值
valid_values = masked_data[~np.isnan(masked_data)]  # 去除 NaN 值
mean_value = np.nanmean(masked_data)  # 或直接计算均值
print("Mean value within polygons:", mean_value)