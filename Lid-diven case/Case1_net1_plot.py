import random

import onnx
###########u_t 不添加到 totalloss 损失函数形式与原始PINNs相同##############
###########不收敛，每次随机结果不一#############################
import os
import torch
import torch.nn as nn
import numpy as np
from numpy import genfromtxt
import time
import matplotlib.pyplot as plt
import scipy.io
from collections import OrderedDict
from pyDOE import lhs
from scipy.interpolate import griddata
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.gridspec as gridspec
from itertools import product, combinations
import pandas as pd
from torch.utils.data import Dataset, DataLoader, TensorDataset
import netron
from onnx import shape_inference
from more_itertools import flatten
from torch.utils.data import Dataset, DataLoader, TensorDataset
import matplotlib.animation as animation
from matplotlib.patches import Polygon
import scipy.stats as stats
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)

os.environ['CUDA_VISIBLE_DEVICES']='0'
SEED = 1234
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
device = torch.device('cuda')

# 自定义第一个神经网络
class Net1(nn.Module):
    def __init__(self, layers_1):
        super(Net1, self).__init__()

        self.depth = len(layers_1) - 1  # 深度是10-1为9
        self.activation = nn.Tanh

        layers_list = list()

        for i in range(self.depth - 1):
            layers_list.append(
                ('layer_%d' % i, nn.Linear(layers_1[i], layers_1[i + 1]))  # 把每一层都加到list中
            )
            # layers_list.append(
            #     ('layer_norm%d' % i, nn.LayerNorm(layers_2[i + 1]))
            # )
            layers_list.append(
                ('activation_%d' % i, self.activation())  # 每一层都加激活函数Tanh
            )

        layers_list.append(
            ('layer_%d' % (self.depth - 1), nn.Linear(layers_1[-2], layers_1[-1]))  # 最后线性输出
        )
        layerDict = OrderedDict(layers_list)  # 用有序字典

        self.layers = nn.Sequential(layerDict)  # 用Sequential容器做一个网络

    def forward(self, x0, y0, t1, t0, B):
        dt = t1 - t0
        xydtt0 = torch.cat([x0, y0, dt, t0], dim=1)
        FF_xydtt0 = input_mapping(xydtt0, B)
        delta_xy = self.layers(FF_xydtt0)
        xy = torch.add(delta_xy, torch.cat([x0, y0], dim=1))
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        return x, y, dt

class TrajectoryNSNet():
    def __init__(self, B1):
        self.layers_1 = layers_1
        self.layers_2 = layers_2
        self.B1 = B1.to(device)
        self.net_1 = Net1(layers_1).to(device)


        self.net_1.load_state_dict(torch.load("Case1_net1_816.pth"))

        self.optimizer = torch.optim.LBFGS(
            self.net_1.parameters(),
            lr=1.0,
            max_iter=500000,
            max_eval=500000,
            history_size=50,
            tolerance_grad=1e-5,
            tolerance_change=1.0 * np.finfo(float).eps,
            line_search_fn="strong_wolfe"
        )
        self.optimizer_Adam = torch.optim.Adam(self.net_1.parameters(), lr=1e-3)
        # self.lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer_Adam, gamma=0.99999996)
        self.iter = 0

    def net_x(self, x0, y0, t1, t0, B1):
        x, y, dt = self.net_1(x0, y0, t1, t0, B1)

        return x, y, dt


    def closure(self):
        self.optimizer.zero_grad()
        self.x_pred, self.y_pred, _ = self.net_x(self.x0, self.y0, self.t1, self.t0, self.B1)
        loss_x = torch.mean((self.x - self.x_pred) ** 2) + \
                 torch.mean((self.y - self.y_pred) ** 2)
        # loss_u = torch.mean((self.u - self.u_pred) ** 2) + \
        #          torch.mean((self.v - self.v_pred) ** 2)
        # loss_p = torch.mean((self.p - self.p_pred) ** 2)
        # loss_f = torch.mean((self.f_u_pred) ** 2) + \
        #          torch.mean((self.f_v_pred) ** 2)

        total_loss = loss_x
        self.iter += 1
        if self.iter % 100 == 0:
            print(
                'It: %d, total_loss: %.5e, loss_x: %.5e' %
                (
                    self.iter,
                    total_loss.item(),
                    loss_x.item(),

                )
            )


        total_loss.backward()
        return total_loss

    def train(self, traindata):
        self.net_1.train()
        for step, data in enumerate(traindata):
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)
            self.optimizer_Adam.zero_grad()
            self.x0 = inputs[:, 0:1].clone().detach().requires_grad_(True)
            self.y0 = inputs[:, 1:2].clone().detach().requires_grad_(True)
            self.t1 = inputs[:, 2:3].clone().detach().requires_grad_(True)
            self.t0 = inputs[:, 3:4].clone().detach().requires_grad_(True)
            self.t2 = self.t1.clone().detach().requires_grad_(True)
            self.x0_f_train = inputs[:, 4: 4 + multiple]
            self.y0_f_train = inputs[:, 4 + multiple:4 + 2 * multiple]
            self.t0_f_train = inputs[:, 4 + 2 * multiple:4 + 3 * multiple]
            self.t_f_train = inputs[:, 4 + 3 * multiple:4 + 4 * multiple]
            self.x0_f_train = torch.cat([self.x0, self.x0_f_train], dim=1)
            self.y0_f_train = torch.cat([self.y0, self.y0_f_train], dim=1)
            self.t1_f_train = torch.cat([self.t1, self.t_f_train], dim=1)
            self.t0_f_train = torch.cat([self.t0, self.t0_f_train], dim=1)
            self.x0_f_train = torch.flatten(self.x0_f_train.T, start_dim=0, end_dim=1)[:,
                              None].clone().detach().requires_grad_(True)
            self.y0_f_train = torch.flatten(self.y0_f_train.T, start_dim=0, end_dim=1)[:,
                              None].clone().detach().requires_grad_(True)
            self.t1_f_train = torch.flatten(self.t1_f_train.T, start_dim=0, end_dim=1)[:,
                              None].clone().detach().requires_grad_(True)
            self.t0_f_train = torch.flatten(self.t0_f_train.T, start_dim=0, end_dim=1)[:,
                              None].clone().detach().requires_grad_(True)
            self.t2_f_train = self.t1_f_train.clone().detach().requires_grad_(True)
            self.x = labels[:, 0:1].clone().detach().requires_grad_(True)
            self.y = labels[:, 1:2].clone().detach().requires_grad_(True)
            self.u = labels[:, 2:3].clone().detach().requires_grad_(True)
            self.v = labels[:, 3:4].clone().detach().requires_grad_(True)
            self.p = labels[:, 4:5].clone().detach().requires_grad_(True)

            self.optimizer.step(closure=self.closure)
        print('End')
        # torch.save(self.net_1.state_dict(), "boxnet1phydim.pth")

    def predict_x(self, x_star, y_star, t_star, t0_star, B1):
        self.x = torch.tensor(x_star, requires_grad=True).float().to(device)
        self.y = torch.tensor(y_star, requires_grad=True).float().to(device)
        self.t1 = torch.tensor(t_star, requires_grad=True).float().to(device)  # 将t分离出来
        self.t0 = torch.tensor(t0_star, requires_grad=True).float().to(device)
        self.B1 = torch.tensor(B1, requires_grad=True).float().to(device)
        self.net_1.eval()  # 设置predict模式
        x_star, y_star,_= self.net_x(self.x, self.y, self.t1, self.t0, self.B1)



        x_star = x_star.detach().cpu().numpy()
        y_star = y_star.detach().cpu().numpy()

        return x_star, y_star


def input_mapping(x, B):
    # x = x.to('cuda')

    if B is None:
        return x
    else:
        # 将 B 移动到 GPU
        # B = B.to('cuda')

        # 计算 x_proj
        x_proj = (2. * torch.pi * x) @ B.T

        # 计算 sin 和 cos
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

np.set_printoptions(precision=20)

B_gauss_1 = np.load('Case1B1.npy')
B_gauss_2 = np.load('Case1B2.npy')

layers_1 = [50 * 2, 40, 40, 40, 40, 2]
layers_2 = [50 * 2, 60, 60, 60, 60, 60, 60, 2]
# Load Data
test_data = np.load('case1_test_data.npy')
x0_test = test_data[:, 0:1]
y0_test = test_data[:, 1:2]
t0_test = test_data[:, 2:3]
x_test = test_data[:, 3:4]
y_test = test_data[:, 4:5]
t_test = test_data[:, 5:6]
u_test = test_data[:, 6:7]
v_test = test_data[:, 7:8]
p_test = test_data[:, 8:9]




L=0.998858511
U=0.969542086

delta_index = np.load('case1_test_delta_index.npy')


multiple = 3
B1 = B_gauss_1
B_gauss_1 = torch.tensor(B_gauss_1).float()
# B_gauss_2 = torch.tensor(B_gauss_2).float()
# train_data = addbatch(xyt0_train,xyuv_train, 500000)

model = TrajectoryNSNet(B_gauss_1)
#############################################


xyt0_train = np.hstack([x_test, y_test, t_test, t0_test])
xyuv_train = np.hstack([x_test, y_test, u_test, v_test, p_test])
# xyuv_test = np.hstack([x0_test,y0_test,t_test])
xyt0_train = torch.tensor(xyt0_train).float()
xyuv_train = torch.tensor(xyuv_train).float()
# xyuv_test = torch.tensor(xyuv_test).float()
x_pred, y_pred = model.predict_x(x0_test, y0_test, t_test, t0_test, B1)

error_x = np.linalg.norm(x_test - x_pred, 2) / np.linalg.norm(x_test, 2)
error_y = np.linalg.norm(y_test - y_pred, 2) / np.linalg.norm(y_test, 2)
# error_u = np.linalg.norm(u_net - u_pred, 2) / np.linalg.norm(u_net, 2)
# error_v = np.linalg.norm(v_net - v_pred, 2) / np.linalg.norm(v_net, 2)
# error_p = np.linalg.norm(p_net - p_pred, 2) / np.linalg.norm(p_net, 2)

print('Error x: %.8f' % (error_x))
print('Error y: %.8f' % (error_y))


x_test_L = x_test * L
y_test_L = y_test * L
x_pred_L = x_pred * L
y_pred_L = y_pred * L
mae_x = np.mean(np.abs(x_test_L  - x_pred_L))
mae_y = np.mean(np.abs(y_test_L - y_pred_L))

print('Mean Absolute Error x: %.8f' % (mae_x))
print('Mean Absolute Error y: %.8f' % (mae_y))
# print('Error u: %e' % (error_u))
# print('Error v: %e' % (error_v))
# print('Error p: %e' % (error_p))
x_test_pearsonr = x_test.flatten()
y_test_pearsonr = y_test.flatten()
x_pred_pearsonr = x_pred.flatten()
y_pred_pearsonr = y_pred.flatten()

coefficient_x_test ,_= stats.pearsonr(x_test_pearsonr,x_pred_pearsonr)
coefficient_y_test,_ = stats.pearsonr(y_test_pearsonr,y_pred_pearsonr)

print('coefficient x: %.8f' % (coefficient_x_test))
print('coefficient y: %.8f' % (coefficient_y_test))
############训练集############
index_plot = np.cumsum(delta_index)
index_plot = np.append(0, index_plot)
index_plot = index_plot[:-1]
#########46 67 25 #####
fig = plt.figure(figsize=(6, 6), dpi=300)
ax = fig.add_subplot(111)
plt.tick_params(direction='in')
# ini = 0
# for i in range(int(len(index_N))):
#     plt.plot(x_pred[ini:ini + delta_index[i]], y_pred[ini:ini + delta_index[i]],  color='blue', alpha=0.7,label='Predict')
#     plt.plot(x_test[ini:ini + delta_index[i]], y_test[ini:ini + delta_index[i]],
#              color='red', alpha=0.7, label='Truth', linestyle='--')
#     ini = ini + delta_index[i]
np.random.seed(2002)
plot_test_index = np.random.choice(100, 10, replace=False)
for i in range(int(len(plot_test_index))):

    j=plot_test_index[i]
    print(j)
    plt.plot(x_pred[index_plot[j]:index_plot[j]+delta_index[j]], y_pred[index_plot[j]:index_plot[j]+delta_index[j]],linewidth=3,  color='#FAAF78', alpha=1.0,label='Predict')
    plt.plot(x_test[index_plot[j]:index_plot[j]+delta_index[j]], y_test[index_plot[j]:index_plot[j]+delta_index[j]],linewidth=3,
             color='#666666', alpha=0.7, label='Truth', linestyle='--')
    plt.scatter(x0_test[index_plot[j]:index_plot[j]+delta_index[j]], y0_test[index_plot[j]:index_plot[j]+delta_index[j]], s=20, marker="o", c='red', label='Initial position',zorder=10)


# plt.annotate(46,xy=(x_test[index_plot[46]],y_test[index_plot[46]]),xytext=(x_test[index_plot[46]]+0.02,y_test[index_plot[46]]+0.04),arrowprops=dict(arrowstyle='->'))
# plt.annotate(67,xy=(x_test[index_plot[67]],y_test[index_plot[67]]),xytext=(x_test[index_plot[67]]+0.02,y_test[index_plot[67]]+0.04),arrowprops=dict(arrowstyle='->'))
# plt.annotate(25,xy=(x_test[index_plot[25]],y_test[index_plot[25]]),xytext=(x_test[index_plot[25]]+0.04,y_test[index_plot[25]]+0.02),arrowprops=dict(arrowstyle='->'))
# plt.annotate(33,xy=(x_test[index_plot[33]],y_test[index_plot[33]]),xytext=(x_test[index_plot[33]]+0.02,y_test[index_plot[33]]+0.04),arrowprops=dict(arrowstyle='->'))
# handles, labels = plt.gca().get_legend_handles_labels()
# by_label = dict(zip(labels, handles))
# plt.legend(by_label.values(), by_label.keys())

# plt.scatter(x_pred,y_pred,s =1, marker="o",c='#36b5fc')
#plt.scatter(x0_f_train,y0_f_train,s =0.2, marker="x",c='k')
# plt.legend()
ax.set_xlabel('$x$', size=15)
ax.set_ylabel('$y$', size=15)
# ax.set_title('particle test', fontsize = 20)
plt.axis('equal')

plt.xlim([0, 1])  # 设置x轴范围为0到10
plt.ylim([0, 1])
fig.savefig('1_all_particals'  + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()

##################################
NE_x_line = x_pred
NE_y_line = y_pred
NE_x = NE_x_line[index_plot[0]:index_plot[0]+delta_index[0]]
NE_y = NE_y_line[index_plot[0]:index_plot[0]+delta_index[0]]
for i in range(99):
    i = i + 1
    NE_x_i = NE_x_line[index_plot[i]:index_plot[i]+delta_index[i]]
    NE_y_i = NE_y_line[index_plot[i]:index_plot[i] + delta_index[i]]
    NE_x = np.hstack((NE_x, NE_x_i))
    NE_y = np.hstack((NE_y, NE_y_i))

NT_x_line = x_test
NT_y_line = y_test
NT_x = NT_x_line[index_plot[0]:index_plot[0]+delta_index[0]]
NT_y = NT_y_line[index_plot[0]:index_plot[0]+delta_index[0]]
for i in range(99):
    i = i + 1
    NT_x_i = NT_x_line[index_plot[i]:index_plot[i]+delta_index[i]]
    NT_y_i = NT_y_line[index_plot[i]:index_plot[i] + delta_index[i]]
    NT_x = np.hstack((NT_x, NT_x_i))
    NT_y = np.hstack((NT_y, NT_y_i))


NE_r = np.sqrt(NE_x**2 + NE_y**2)
NT_r = np.sqrt(NT_x**2 + NT_y**2)


relative_errors_x = np.linalg.norm(NE_x - NT_x, ord=2, axis=1) / np.linalg.norm(NT_x, ord=2, axis=1)
relative_errors_x = relative_errors_x[:,None]
relative_errors_y = np.linalg.norm(NE_y - NT_y, ord=2, axis=1) / np.linalg.norm(NT_y, ord=2, axis=1)
relative_errors_y = relative_errors_y[:,None]
relative_errors_r = np.linalg.norm(NE_r - NT_r, ord=2, axis=1) / np.linalg.norm(NT_r, ord=2, axis=1)
relative_errors_r = relative_errors_r[:,None]


relative_errors_xy = np.hstack([relative_errors_x,relative_errors_y,relative_errors_r])
np.savetxt('1l2trajectory.csv', relative_errors_xy, fmt='%.18f', delimiter=',', newline='\n')


pearson_r_x = np.zeros(NE_x.shape[0])
pearson_r_y = np.zeros(NE_y.shape[0])
pearson_r_r = np.zeros(NE_x.shape[0])


for i in range(NE_x.shape[0]):
    # 只取r值，忽略p值
    pearson_r_x[i], _ = stats.pearsonr(NE_x[i], NT_x[i])
    pearson_r_y[i], _ = stats.pearsonr(NE_y[i], NT_y[i])
    pearson_r_r[i], _ = stats.pearsonr(NE_r[i], NT_r[i])
# 组合并保存结果
pearson_r_xy = np.hstack([pearson_r_x[:, None], pearson_r_y[:, None],pearson_r_r[:, None]])
np.savetxt('Case1_pearson_r_values.csv', pearson_r_xy,
           fmt='%.18f', delimiter=',', newline='\n',
           comments='')




