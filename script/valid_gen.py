import numpy as np
import os

def create_binary_array(m, n, save_path):
    # 生成 m×n×k 维的随机 0/1 数组
    binary_array = np.random.randint(1, 2, size=(m, n)).astype(bool)
    
    # 确保保存目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 保存数组到文件
    np.save(save_path, binary_array)
    
    return binary_array

# 使用示例
m, n  = 401, 5427
#save_path = '/Users/hehonghua/workshop/end2end/stock_data/features/intra10m_infuture_spec_labels/valid.npy'  # 指定保存目录
save_path = '/Users/hehonghua/workshop/end2end/stock_data/numpy_data_inc_v2/valid.npy'  # 指定保存目录
array = create_binary_array(m, n, save_path)

# 打印生成的数组
print("生成的数组形状:", array.shape)
print("数组内容:\n", array)

# 验证保存的文件
loaded_array = np.load(save_path)
print("\n加载的数组与原数组是否相同:", np.array_equal(array, loaded_array))
