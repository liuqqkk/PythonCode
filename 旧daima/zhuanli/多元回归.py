import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def scatter_plot(TrueValues,PredictValues,score,prefix):
	fig, ax = plt.subplots(figsize=(7, 5))
	fig.tight_layout(pad=3)
	prefix2 = prefix.replace("_", " ")
	xxx = [0,20]
	yyy = [0,20]
	plt.xlabel('TrueValue')
	plt.ylabel('PredictValue')
	plt.plot(xxx , yyy , c='0' , linewidth=1 , linestyle=':',marker='.', alpha=0.8)#绘制虚线
	plt.scatter(TrueValues , PredictValues , s=30 , c='#20B2AA' , edgecolors='#20B2AA' , marker='o' , alpha=1)#绘制散点图，横轴是真实值，竖轴是预测值
	plt.xlim((0,20))   #设置坐标轴范围
	plt.ylim((0,20))
	ax.set_title(f"{prefix2} Regression R^2:{score:.2f}",fontweight='bold', style='italic', fontsize=14)
	ax.legend(loc="best")
	plt.savefig(prefix+'.scatter_plot.png',dpi=300)
	plt.close()

def ployline_plot(TrueValues,PredictValues,score,prefix):
	num_regress = len(PredictValues)

	fig, ax = plt.subplots(figsize=(7, 5))
	fig.tight_layout(pad=3)
	plt.xlabel('Samples')
	plt.ylabel('ReadsNumber(log2)')
	prefix = prefix.replace("_", " ")
	ax.plot(np.arange(num_regress), TrueValues[:num_regress],  color='#20B2AA', linestyle='-', marker='o', label="True value")
	ax.plot(np.arange(num_regress), PredictValues[:num_regress],  color='#e5ce81', linestyle='-', marker='o', label="Predict value")
	ax.set_title(f"{prefix} regression R^2:{score:.2f}",fontweight='bold', style='italic', fontsize=14)
	ax.legend(loc="best")
	plt.savefig(prefix+'.ployline_plot.png',dpi=300)
	plt.close()

# 绘制特征重要性柱形图
def coef_barplot(features,coef,prefix):
	import matplotlib.pyplot as plt
	import numpy as np

	importance=[]
	for i, coef in enumerate(coef):
		importance.append(coef)
	colors = ['#1E90FF' if coef < 0 else '#FF2400' for coef in importance]  # 根据原始权重列表设置颜色
	indexed_list = [(i, x) for i, x in enumerate(importance)]
	sorted_list = sorted(indexed_list, key=lambda x: x[1], reverse=True)
	sorted_indices = [x[0] for x in sorted_list]
	importance = [importance[i] for i in sorted_indices]  # 重新排列重要性列表
	features = [features[i] for i in sorted_indices]  # 重新排列特征列表
	colors = [colors[i] for i in sorted_indices]  # 重新排列颜色列表

	prefix2=prefix.replace("_"," ")
	fig, ax = plt.subplots(figsize=(8, 5))
	ax.barh(np.arange(len(features)), importance, color=colors)

	for i, v in enumerate(importance):
		ax.text(v, i, f'{v:.2f}', color='black', fontweight='bold')

	ax.set_yticks(np.arange(len(features)))
	ax.set_yticklabels(features)
	ax.set_ylabel('Features')
	ax.set_xlabel('Importance')
	ax.set_title(f'{prefix2} Regression Feature Importance',fontweight='bold', style='italic', fontsize=14)

	plt.subplots_adjust(left=0.3)
	plt.savefig(prefix + 'feature_importance.png', dpi=300)
	plt.close()

def do_LinearRegression(prefix,X,Y,col):
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    x_train,x_test,y_train,y_test = train_test_split(X,Y, test_size=0.30,random_state=3) #样本数少可以不划分训练集验证集
    reg = LinearRegression().fit(x_train,y_train)
    train_score = reg.score(x_train,y_train)
    for i, coef in enumerate(reg.coef_):
        print(col[i] + ":" + str(coef))
    coef_barplot(col,reg.coef_,prefix)
    PredictValues = reg.predict(x_test)
    TrueValues = y_test
    test_score=reg.score(x_test, TrueValues)
    print(f'training set R2={train_score}\ttest set R2={test_score}')
    ployline_plot(TrueValues,PredictValues,test_score,prefix)  # 绘制拟合折线图
    scatter_plot(TrueValues,PredictValues,test_score,prefix)  # 绘制散点图


label="ASV_1"
infile = "input.xls"
df = pd.read_table(infile)
col1 = list(df.columns[1:])
col1.pop(col1.index("reads"))
col = col1
X = df[col]
X = df[col].values
Y = df.loc[:, "reads"].values
do_LinearRegression(label, X, Y, col1)