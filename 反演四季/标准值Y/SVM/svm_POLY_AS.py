import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
from joblib import dump

# 加载数据
data = pd.read_excel(r'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\ASY\POLY_AS_Y.xlsx')

# 分离特征和目标变量
X = data.iloc[:, 1:]  # 所有行，除了第一列的数据
y = data.iloc[:, 0]  # 第一列的数据

X.columns = X.columns.astype(str)

# 标准化处理
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # 使用全部数据进行标准化

# 拟合回归模型
svr_poly = SVR(kernel="poly", C=100, gamma='auto', degree=3, epsilon=0.1, coef0=1)

# 在全部数据上训练模型
svr_poly.fit(X_scaled, y)

# 进行反演预测
y_pred_poly = svr_poly.predict(X_scaled)

# 计算评估指标
def evaluate_model(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return r2, rmse, mae

r2_poly, rmse_poly, mae_poly = evaluate_model(y, y_pred_poly)

print(f"Polynomial Kernel R^2: {r2_poly:.3f}, RMSE: {rmse_poly:.3f}, MAE: {mae_poly:.3f}")

# 保存模型和标准化对象
dump(svr_poly, 'svr_poly_AS.joblib')
dump(scaler, 'scaler_poly_AS.joblib')

print("模型和标准化对象保存成功。")

plt.tight_layout()
plt.show()

# 保存反演预测结果
inversion_results_POLY = pd.DataFrame({
    'DOH': y,
    'POLY': y_pred_poly
})

inversion_results_POLY.to_excel(R'D:\PyCharm 2023.3.4\代码\pythonProject\代码\反演四季\XY处理\ASYP\POLY_AS_YP.xlsx', index=False)
print("反演结果已保存到 ARGO_AS_XP.xlsx")
