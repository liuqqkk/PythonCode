import os
import numpy
import torch
import random
from utils import Config, REG_Model
from reg_model.MLP_reg import MLP

# 设置一个随机种子以确保实验的可重复性。这意味着随机数生成器将产生相同的随机数序列。
seed = 1129
random.seed(seed)# 为Python的random模块设置种子。
numpy.random.seed(seed) # 为numpy库设置种子。
torch.manual_seed(seed) # 为torch库设置种子。
torch.cuda.manual_seed(seed) # 为CUDA设置种子，影响在GPU上进行的计算。
torch.cuda.manual_seed_all(seed) # 为所有CUDA设备设置种子。
torch.backends.cudnn.deterministic = True # 使得CUDA的卷积操作确定性。
torch.backends.cudnn.benchmark = False # 关闭自动寻找最优操作的过程，增加计算的确定性。
os.environ['PYTHONHASHSEED'] = str(seed)# 设置环境变量PYTHONHASHSEED的值为seed，影响Python哈希算法的随机性。

if __name__ == '__main__':
    config = Config(
        data_path="dataset_reg/Modified_NO_EPV.csv",  # 指定数据文件的路径。
        name="MLP",  # 模型名称。
        batch_size=32,  # 每次训练的样本数量。
        learning_rate=0.05,  # 学习率。
        epoch=200  # 训练的总轮数。
    )

    # 修改后的MLP类初始化方式
    reg = MLP(
        num_embeddings = [5, 5, 5, 4, 5],
        embedding_dims = [3, 3, 3, 2, 3],
        num_layer=4,
        layer_list = [190, 95, 19, 8],
        dropout=0.1,
        output_n=1
    )
    print(reg)  # 打印模型的结构。
    model = REG_Model(reg, config)# 使用MLP模型和配置实例化一个REG_Model对象。
    model.run()# 开始训练模型。
