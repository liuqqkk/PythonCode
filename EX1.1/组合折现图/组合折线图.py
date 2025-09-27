import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# 示例数据（用真实数据替换此部分）
data = {
    'Term': ['Very bad', 'Terrible', 'Dreadful', 'Really bad', 'Bad', 'Average', 'Good', 'Excellent', 'Perfect'],
    'Scores': [
        np.random.normal(2, 0.5, 100),
        np.random.normal(2.5, 0.5, 100),
        np.random.normal(3, 0.5, 100),
        np.random.normal(4, 0.5, 100),
        np.random.normal(5, 0.5, 100),
        np.random.normal(6, 0.5, 100),
        np.random.normal(7, 0.5, 100),
        np.random.normal(8.5, 0.5, 100),
        np.random.normal(9.5, 0.5, 100),
    ]
}

# 将数据转换为DataFrame
df = pd.DataFrame({
    'Term': np.repeat(data['Term'], 100),
    'Scores': np.concatenate(data['Scores'])
})

# 设置图形风格
sns.set(style="whitegrid")

# 创建小提琴图
plt.figure(figsize=(10, 8))
sns.violinplot(
    x="Scores",
    y="Term",
    data=df,
    scale="width",
    palette="coolwarm",
    bw=0.2
)

# 图表细节
plt.title("Score Distribution by Terms", fontsize=16)
plt.xlabel("Scores", fontsize=12)
plt.ylabel("Terms", fontsize=12)

# 显示图表
plt.show()