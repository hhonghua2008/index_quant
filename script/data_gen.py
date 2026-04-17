import numpy as np
import os

def create_random_array(m, n, k, save_path, filename='random_array.npy'):
    # 创建一个随机数组
    random_array = np.random.rand(m, n, k).astype(np.float32)
    
    # 确保目录存在
    os.makedirs(save_path, exist_ok=True)
    
    # 构建完整的文件路径
    file_path = os.path.join(save_path, filename)
    
    # 保存数组
    np.save(file_path, random_array)
    
    return random_array

# 使用示例
m, n, k = 800, 200, 50
save_directory = '/Users/hehonghua/workshop/end2end/stock_data/features/intra10m_infuture_fea_goa/'  # 指定保存目录
filename = 'features.npy'
array = create_random_array(m, n, k, save_directory, filename)
print(f"数组形状: {array.shape}")
print(f"已保存到: {save_directory}/{filename}")
