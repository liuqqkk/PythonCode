import sys
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from sklearn import metrics
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import time
from datetime import timedelta

class Dataset(torch.utils.data.Dataset):# 定义一个Dataset类，继承自torch.utils.data.Dataset，用于数据的加载和处理。
    def __init__(self, data_df):# 类的构造函数，接收一个pandas DataFrame作为参数。
        # 创建一个标准化器
        #scaler = StandardScaler()
        #进行标准化
        #scaled_data = scaler.fit_transform(data_to_scale)
        # 对数据进行拟合和转换
        #data_df.iloc[:, 0:] = scaled_data
        #self.data = torch.tensor(data_df.values, dtype=torch.float32)
        self.label = torch.from_numpy(data_df.iloc[:, 0].values).to(torch.float32)
        self.data = torch.from_numpy(data_df.iloc[:, 1:].values).to(torch.float32)
        # 将DataFrame中的数据列（除了最后一列标签以外的所有列）转换为PyTorch张量，并指定数据类型为float32。
    # 每次迭代取出对应的data和author
    def __getitem__(self, idx):# 定义获取数据项的方法。
        batch_data = self.data[idx]
        batch_label = self.label[idx]
        return batch_data, batch_label
        # 返回给定索引idx的数据和标签。
    # 下面的几条没啥用其实，就是为__getitem__服务的
    def classes(self):
        return self.label

    def __len__(self):# 定义数据集长度的方法。
        return len(self.data) # 返回数据集的大小。

    def get_batch_label(self, idx):# 定义获取批次标签的方法。
        return np.array(self.label[idx])# 返回给定索引idx的标签。

    def get_batch_data(self, idx):# 定义获取批次数据的方法。
        return self.data[idx]# 返回给定索引idx的数据。


# 存数据，加载数据用的
class Config:# 定义一个Config类，用于存储模型配置和数据加载的配置。
    def __init__(self, data_path, name, batch_size, learning_rate, epoch):
        """
        :param data_path: string 数据文件路径
        :param name: string 模型名字
        :param batch_size: int 多少条数据组成一个batch
        :param learning_rate: float 学习率
        :param epoch: int 学几轮
        """

        self.name = name
        self.data_path = data_path
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epoch = epoch
        self.train_loader, self.dev_loader, self.test_loader = self.load_tdt()
        self.input_col, self.output_class = self.get_class()
        # 类的构造函数，接收数据路径、模型名称、批次大小、学习率和训练轮数作为参数。
    # 加载train, dev, test，把数据封装成Dataloader类
    def load_tdt(self):
        file = self.read_file()
        train_dev_test = self.cut_data(file)
        tdt_loader = [self.load_data(i) for i in train_dev_test]
        return tdt_loader[0], tdt_loader[1], tdt_loader[2]
        # 定义一个方法用于加载数据，并将数据划分为训练集、验证集和测试集，然后封装成DataLoader。
    # 读文件
    def read_file(self):
        file = pd.read_csv(self.data_path, encoding="utf-8-sig", index_col=None)
        # 保险起见，确认最后一列列名为label
        file.columns.values[-1] = "label"
        self.if_nan(file)
        return file
        # 定义一个方法用于读取数据文件，并进行一些基本处理。
    # 切7:1:2 => 训练:验证:测试
    def cut_data(self, data_df):
        try:# 尝试使用train_test_split函数，带有stratify参数。
            # stratify参数确保分割后的数据集保持原始数据集中各类的比例，这对于分类任务特别重要。
            train_df, test_dev_df = train_test_split(data_df, test_size=0.4, random_state=1129, stratify=data_df["label"])
            # 首先，数据被分成两部分：train_df (训练集) 和 test_dev_df (后续将进一步分为验证集和测试集)。
            # test_size=0.3 表示30%的数据用作测试+验证集，剩余的70%用作训练集。
            # random_state确保每次分割时都能获得相同的结果。
            dev_df, test_df = train_test_split(test_dev_df, test_size=0.5, random_state=1129, stratify=test_dev_df["label"])
            # 然后，将test_dev_df进一步分割成dev_df (验证集) 和 test_df (测试集)。
            # test_size=0.66 表示在这次分割中，大约2/3（即66%）的数据用作测试集，其余的1/3用作验证集。
        except ValueError:
            # 如果因为某些原因（如stratify参数指定的列中含有只有一个值的情况）导致上面的代码失败，就会触发这个异常。
            # 一般来说，如果数据无法根据标签进行分层（比如某个类别的样本数量太少），train_test_split会抛出ValueError。

            # 如果发生异常，就重新分割数据，但不使用stratify参数。
            train_df, test_dev_df = train_test_split(data_df, test_size=0.3, random_state=1129)
            # 再次分割数据为训练集和测试+验证集，这次没有指定stratify参数。
            dev_df, test_df = train_test_split(test_dev_df, test_size=0.66, random_state=1129)
            # 再次将测试+验证集分割为验证集和测试集，同样没有使用stratify参数。
        return [train_df, dev_df, test_df]
        # 定义一个方法用于将数据划分为训练集、验证集和测试集
    # Dataloader 封装进去
    def load_data(self, data_df):
        dataset = Dataset(data_df)
        return torch.utils.data.DataLoader(dataset, batch_size=self.batch_size)
        # 定义一个方法用于将DataFrame数据封装成DataLoader。
    # 检验输入输出是否有空值
    def if_nan(self, data):
        if data.isnull().any().any():
            empty = data.isnull().any()
            print(empty[empty].index)
            print("Empty data exists")
            sys.exit(0)
        # 定义一个方法用于检查数据中是否存在空值，并在发现空值时终止程序。
    # 后面输出混淆矩阵用的
    def get_class(self):
        file = self.read_file()
        label = file[file.columns[-1]]
        label = list(set(list(label)))
        return file.columns[:-1], label
        # 定义一个方法用于获取数据标签的类别。


# 跑reg用的，里面包含了训练，测试，评价等等的代码
class REG_Model:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        # 类的构造函数，接收一个模型实例和一个配置实例作为参数。

    def run(self):
        self.train(self.model)
        # 定义一个方法用于启动模型的训练过程。

    def train(self, model):# 定义一个方法用于训练模型。
        dev_best_loss = float('inf')
        start_time = time.time()
        # 模型为训练模式
        model.train()
        # 定义优化器
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)
        acc_list = [[], []]
        loss_list = [[], []]
        # 记录损失不下降的epoch数，到达20之后就直接退出 => 训练无效，再训练下去可能过拟合
        break_epoch = 0
        for epoch in range(self.config.epoch):
            print('Epoch [{}/{}]'.format(epoch + 1, self.config.epoch))
            for index, (trains, labels) in enumerate(self.config.train_loader):
                # 归零
                model.zero_grad()
                # 得到预测结果
                outputs = model(trains)
                # MSE计算要float的类型
                labels = labels.to(torch.float)
                # 计算MSE损失
                loss = torch.nn.MSELoss()(outputs, labels)
                # 反向传播loss
                loss.backward()
                # 优化参数
                optimizer.step()
                # 每100个迭代或者跑完一个epoch后，验证一下
                if (index % 100 == 0 and index != 0) or index == len(self.config.train_loader) - 1:
                    true = labels.data.cpu()
                    # 预测数据
                    predict = outputs.data.cpu()
                    # 计算训练准确度 R2
                    train_acc = r2_score(true, predict)
                    # 计算验证准确度 R2 和 loss
                    dev_acc, dev_loss, real_values, predicted_values = self.evaluate(model)
                    dev_mse = mean_squared_error(real_values, predicted_values)
                    # 查看验证loss是不是进步了
                    if dev_loss < dev_best_loss:
                        dev_best_loss = dev_loss
                        improve = '*'
                        break_epoch = 0
                    else:
                        improve = ''
                        break_epoch += 1
                    time_dif = self.get_time_dif(start_time)
                    # 输出阶段性结果
                    msg = 'Iter: {0:>6},  Train Loss: {1:>5.3},  Train R2: {2:>6.3},  Val Loss: {3:>5.3},  Val R2: {4:>6.3},  Val Mse: {5:>6.3},  Time: {6} {7}'
                    print(msg.format(index, loss.item(), train_acc, dev_loss, dev_acc, dev_mse, time_dif, improve))
                    # 为了画图准备的，记录每个epoch的结果
                    if index == len(self.config.train_loader) - 1:
                        acc_list[0].append(train_acc)
                        acc_list[1].append(dev_acc)
                        loss_list[0].append(loss.item())
                        loss_list[1].append(dev_loss)
                    # 验证集评估时模型编程验证模式了，现在变回训练模式
                    model.train()
            # 20个epoch损失不变，直接退出训练
            if break_epoch > 20:
                self.config.epoch = epoch+1
                break
        # 测试
        self.test(model)
        # 画图
        self.draw_curve(acc_list, loss_list, self.config.epoch)

    def test(self, model):
        start_time = time.time()
        # 只调用一次 evaluate
        test_acc, test_loss, real_values, predicted_values = self.evaluate(model, test=True)
        test_mse = mean_squared_error(real_values, predicted_values)
        msg = 'Test R2: {0:>5.3},  Test loss: {1:>6.3},  Test MSE: {2:>6.3}'
        print(msg.format(test_acc, test_loss, test_mse))
        time_dif = self.get_time_dif(start_time)
        print("Time usage:", time_dif)
        # 使用真实值和预测值绘图
        self.plot_real_vs_predicted(real_values, predicted_values, title="Test Real vs Predicted")
        print(f"Test R2: {test_acc}, Test MSE: {test_mse}")

    def evaluate(self, model, test=False):
        model.eval()  # 将模型设置为评估模式
        predict_all = np.array([], dtype=float)
        labels_all = np.array([], dtype=float)

        data_loader = self.config.test_loader if test else self.config.dev_loader
        with torch.no_grad():
            for data, labels in data_loader:
                outputs = model(data)
                loss = torch.nn.MSELoss()(outputs, labels.float())
                labels = labels.data.cpu().numpy()
                predict = outputs.data.cpu().numpy()
                labels_all = np.append(labels_all, labels)
                predict_all = np.append(predict_all, predict)

        r2 = r2_score(labels_all, predict_all)
        mse = mean_squared_error(labels_all, predict_all)
        return r2, mse, labels_all, predict_all

    # 算时间损耗
    def get_time_dif(self, start_time):# 定义一个方法用于计算时间差。
        end_time = time.time()
        time_dif = end_time - start_time
        return timedelta(seconds=int(round(time_dif)))

    # 画图
    def draw_curve(self, acc_list, loss_list, epochs):# 定义一个方法用于绘制训练过程中的损失和准确率曲线。
        x = range(0, epochs)
        y1 = loss_list[0]
        y2 = loss_list[1]
        y3 = acc_list[0]
        y4 = acc_list[1]
        plt.figure(figsize=(13, 13))
        plt.subplot(2, 1, 1)
        plt.plot(x, y1, color="blue", label="train_loss", linewidth=2)
        plt.plot(x, y2, color="orange", label="val_loss", linewidth=2)
        plt.title("Loss_curve", fontsize=20)
        plt.xlabel(xlabel="Epochs", fontsize=15)
        plt.ylabel(ylabel="Loss", fontsize=15)
        plt.legend()
        plt.subplot(2, 1, 2)
        plt.plot(x, y3, color="blue", label="train_acc", linewidth=2)
        plt.plot(x, y4, color="orange", label="val_acc", linewidth=2)
        plt.title("Acc_curve", fontsize=20)
        plt.xlabel(xlabel="Epochs", fontsize=15)
        plt.ylabel(ylabel="Accuracy", fontsize=15)
        plt.legend()
        plt.savefig("images/"+self.config.name+"_Loss&acc.png")

    def plot_real_vs_predicted(self, real, predicted, title="Real vs Predicted"):
        plt.figure(figsize=(10, 5))
        plt.plot(real, label='Real Data', color='skyblue', linewidth=2)
        plt.plot(predicted, label='Predicted Data', color='orange', linewidth=2)
        plt.title(title, fontsize=16)
        plt.xlabel('Index', fontsize=14)
        plt.ylabel('Value', fontsize=14)
        plt.legend()
        plt.grid(True)
        plt.show()

    def save_model(self, file_path):
        joblib.dump(self.model, file_path)