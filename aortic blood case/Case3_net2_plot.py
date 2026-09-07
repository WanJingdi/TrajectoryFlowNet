import os
import random

###########u_t 不添加到 totalloss 损失函数形式与原始PINNs相同##############
###########不收敛，每次随机结果不一#############################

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
from more_itertools import flatten
from torch.utils.data import Dataset, DataLoader, TensorDataset
import scipy.stats as stats
import cv2
import re
import matplotlib.colors as mcolors
import h5py
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)
SEED = 1234
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
device = torch.device('cuda')

# 自定义第二个神经网络
class Net2(nn.Module):
    def __init__(self, layers_2):
        super(Net2, self).__init__()

        self.depth = len(layers_2) - 1  # 深度是10-1为9
        self.activation = nn.Tanh

        layers_list = list()

        for i in range(self.depth - 1):
            layers_list.append(
                ('layer_%d' % i, nn.Linear(layers_2[i], layers_2[i + 1]))  # 把每一层都加到list中
            )
            # layers_list.append(
            #     ('layer_norm%d' % i, nn.LayerNorm(layers_2[i + 1]))
            # )
            layers_list.append(
                ('activation_%d' % i, self.activation())  # 每一层都加激活函数Tanh
            )

        layers_list.append(
            ('layer_%d' % (self.depth - 1), nn.Linear(layers_2[-2], layers_2[-1]))  # 最后线性输出
        )
        layerDict = OrderedDict(layers_list)  # 用有序字典

        self.layers = nn.Sequential(layerDict)  # 用Sequential容器做一个网络

    def forward(self, x, y, t1, B):
        xyt = torch.cat([x, y, t1], dim=1)
        FF_xyt = input_mapping(xyt, B)
        u_v_p = self.layers(FF_xyt)
        return u_v_p

class TrajectoryNSNet():
    def __init__(self,B):
        self.layers_2 = layers_2
        self.B = B.to(device)

        self.lambda_1 = torch.tensor([0.0], requires_grad=True).to(device)
        self.lambda_1 = nn.Parameter(self.lambda_1)
        #将一个不可训练的类型Tensor转换成可以训练的类型parameter并将这个parameter绑定到这个module里面
        # (net.parameter()中就有这个绑定的parameter，所以在参数优化的时候可以进行优化的)，
        # 所以经过类型转换这个self.lambda变成了模型的一部分，成为了模型中根据训练可以改动的参数了。
        # 使用这个函数的目的也是想让某些变量在学习的过程中不断的修改其值以达到最优化。

        self.net_2 = Net2(layers_2).to(device)
        self.net_2.register_parameter('lambda_1', self.lambda_1)  # 将一个参数添加到模块中

        self.optimizer = torch.optim.LBFGS(
            self.net_2.parameters(),
            lr=1.0,
            max_iter=50000,
            max_eval=50000,
            history_size=50,
            tolerance_grad=1e-5,
            tolerance_change=1.0 * np.finfo(float).eps,
            line_search_fn="strong_wolfe"
        )
        self.optimizer_Adam = torch.optim.Adam(self.net_2.parameters(), lr=0.001)
        self.iter = 0
        self.net_2.load_state_dict(torch.load("Case3_net2.pth"))


    def net_x_psi_p(self, x, y, t1, B):
        psi_p = self.net_2(x, y, t1, B)
        psi = psi_p[:, 0:1]
        p = psi_p[:, 1:2]
        u = torch.autograd.grad(
            psi, y,
            grad_outputs=torch.ones_like(psi),
            retain_graph=True,  # 由于后面要求二阶导所以此处应设置为true
            create_graph=True
        )[0]
        v = - torch.autograd.grad(
            psi, x,
            grad_outputs=torch.ones_like(psi),
            retain_graph=True,  # 由于后面要求二阶导所以此处应设置为true
            create_graph=True
        )[0]
        # u = psi_p[:, 0:1]
        # v = psi_p[:, 1:2]
        # p = psi_p[:, 2:3]
        return u, v, p


    def net_f(self, x, y, t1, B):
        lambda_1 = self.lambda_1
        u, v, p = self.net_x_psi_p(x, y, t1, B)

        u_t = torch.autograd.grad(
            u, t1,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,  # 由于后面要求二阶导所以此处应设置为true
            create_graph=True
        )[0]
        # u对x求导
        u_x = torch.autograd.grad(
            u, x,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
        )[0]
        u_y = torch.autograd.grad(
            u, y,
            grad_outputs=torch.ones_like(u),
            retain_graph=True,
            create_graph=True
        )[0]
        # u对x求二阶导
        u_xx = torch.autograd.grad(
            u_x, x,
            grad_outputs=torch.ones_like(u_x),
            retain_graph=True,
            create_graph=True
        )[0]
        u_yy = torch.autograd.grad(
            u_y, y,
            grad_outputs=torch.ones_like(u_y),
            retain_graph=True,
            create_graph=True
        )[0]

        v_t = torch.autograd.grad(
            v, t1,
            grad_outputs=torch.ones_like(v),
            retain_graph=True,  # 由于后面要求二阶导所以此处应设置为true
            create_graph=True
        )[0]
        # u对x求导
        v_x = torch.autograd.grad(
            v, x,
            grad_outputs=torch.ones_like(v),
            retain_graph=True,
            create_graph=True
        )[0]
        v_y = torch.autograd.grad(
            v, y,
            grad_outputs=torch.ones_like(v),
            retain_graph=True,
            create_graph=True
        )[0]
        # u对x求二阶导
        v_xx = torch.autograd.grad(
            v_x, x,
            grad_outputs=torch.ones_like(v_x),
            retain_graph=True,
            create_graph=True
        )[0]
        v_yy = torch.autograd.grad(
            v_y, y,
            grad_outputs=torch.ones_like(v_y),
            retain_graph=True,
            create_graph=True
        )[0]

        p_x = torch.autograd.grad(
            p, x,
            grad_outputs=torch.ones_like(p),
            retain_graph=True,
            create_graph=True
        )[0]
        p_y = torch.autograd.grad(
            p, y,
            grad_outputs=torch.ones_like(p),
            retain_graph=True,
            create_graph=True
        )[0]

        self.RE1 = 0.0008 * torch.sigmoid(lambda_1)

        f_u = u_t + u * u_x + v * u_y + p_x - self.RE1 * (u_xx + u_yy)
        f_v = v_t + u * v_x + v * v_y + p_y - self.RE1 * (v_xx + v_yy)

        return f_u, f_v

    def closure(self):
        self.optimizer.zero_grad()
        self.u_pred, self.v_pred, self.p_pred = self.net_x_psi_p(self.x, self.y, self.t1, self.B)
        self.f_u_pred, self.f_v_pred = self.net_f(self.x_f_train, self.y_f_train, self.t1_f_train, self.B)
        # loss_x = torch.mean((self.x - self.x_pred) ** 2) + \
        #          torch.mean((self.y - self.y_pred) ** 2)
        loss_u = torch.mean((self.u - self.u_pred) ** 2) + \
                 torch.mean((self.v - self.v_pred) ** 2)
        # loss_e = torch.mean((self.E_x_pred) ** 2) + \
        #          torch.mean((self.E_y_pred) ** 2)
        loss_f = torch.mean((self.f_u_pred) ** 2) + \
                 torch.mean((self.f_v_pred) ** 2)

        total_loss = loss_u + loss_f

        self.iter += 1
        if self.iter % 10 == 0:
            print('It: %d, total_loss: %.5e, loss_u: %.5e, loss_f: %.5e, l1: %.6f' % (self.iter,
                    total_loss.item(),
                    loss_u.item(),
                    loss_f.item(),
                    self.lambda_1.item()
                    ))

        total_loss.backward()

        return total_loss
#训练过程先由Adam进行粗算，再使用LBFGS精算
    def train(self, traindata):
        self.net_2.train()
        for step, data in enumerate(traindata):
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)

            self.x = inputs[:, 0:1].clone().detach().requires_grad_(True)
            self.y = inputs[:, 1:2].clone().detach().requires_grad_(True)
            self.t1 = inputs[:, 2:3].clone().detach().requires_grad_(True)
            # self.t2 = self.t1
            self.x_f_train = inputs[:, 3: 3 + multiple]
            self.y_f_train = inputs[:, 3 + multiple:3 + 2 * multiple]
            self.t_f_train = inputs[:, 3 + 2 * multiple:3 + 3 * multiple]
            self.x_f_train = torch.cat([self.x, self.x_f_train], dim=1)
            self.y_f_train = torch.cat([self.y, self.y_f_train], dim=1)
            self.t1_f_train = torch.cat([self.t1, self.t_f_train], dim=1)
            self.x_f_train = torch.flatten(self.x_f_train.T, start_dim=0, end_dim=1)[:,
                             None].clone().detach().requires_grad_(True)
            self.y_f_train = torch.flatten(self.y_f_train.T, start_dim=0, end_dim=1)[:,
                             None].clone().detach().requires_grad_(True)
            self.t1_f_train = torch.flatten(self.t1_f_train.T, start_dim=0, end_dim=1)[:,
                              None].clone().detach().requires_grad_(True)

            self.u = labels[:, 0:1]
            self.v = labels[:, 1:2]

            print(step)
            self.optimizer.step(closure=self.closure)#通过梯度下降执行下一步参数更新
        print('End')
        # torch.save(self.net_2.state_dict(), "suanli3net2pretrain_test_FFN_forl1_batch_l1_lbfgs_0.0002_uv_sig.pth")

    def predict(self, x_star, y_star, t_star):
        self.x = torch.tensor(x_star, requires_grad=True).float().to(device)
        self.y = torch.tensor(y_star, requires_grad=True).float().to(device)
        self.t = torch.tensor(t_star, requires_grad=True).float().to(device) #将t分离出来

        self.net_2.eval() #设置predict模式
        u_star, v_star, p_star = self.net_x_psi_p(self.x, self.y, self.t, self.B)
        u_star = u_star.detach().cpu().numpy()
        v_star = v_star.detach().cpu().numpy()
        p_star = p_star.detach().cpu().numpy()

        return u_star, v_star, p_star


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


def addbatch(data_train,data_test,batchsize):
    """
    设置batch
    :param data_train: 输入
    :param data_test: 标签
    :param batchsize: 一个batch大小
    :return: 设置好batch的数据集
    """

    data = TensorDataset(data_train,data_test)
    data_loader = DataLoader(data, batch_size=batchsize, shuffle=True, pin_memory=True)#shuffle是是否打乱数据集，可自行设置

    return data_loader
        # torch.save(self.net_2.state_dict(), "suanli3net2pretrain_test_FFN.pth")


np.set_printoptions(precision=20)

train_data = np.load('case3_train_data.npy')
x0_train = train_data[:, 0:1]
y0_train = train_data[:, 1:2]
t0_train = train_data[:, 2:3]
x_net = train_data[:, 3:4]
y_net = train_data[:, 4:5]
t_net = train_data[:, 5:6]
u_net = train_data[:, 6:7]
v_net = train_data[:, 7:8]


L=0.128248
U=0.7708

uuu_plot_cor = 1.4432
vvv_plot_cor = 0.9676000000000001

# delta_index = np.load('case3_test_delta_index.npy')

#####################自动追踪粒子#############################


data_auto = np.load('BULK_wang.npz')

# 访问保存的数组
x_auto = data_auto['x']
y_auto = data_auto['y']
t_auto = data_auto['t']
u_auto = data_auto['u']
v_auto = data_auto['v']

#################################################################







# U = 1
# L = 0.01
x_train_auto = x_auto / L
y_train_auto = y_auto / L
t_train_auto = t_auto * (U / L)
u_train_auto = u_auto / U
v_train_auto = v_auto / U

x_train_plot = x_train_auto
y_train_plot = y_train_auto
t_train_plot = t_train_auto
u_train_plot = u_train_auto
v_train_plot = v_train_auto
# # p_train = p / (1 * (U ** 2))


extrater = []
for i in range(len(x_train_auto)):
    if t_train_auto[i]>0.04:
        extrater.append(i)

x_train_auto0 = np.delete(x_train_auto, extrater, axis=0)
y_train_auto0 = np.delete(y_train_auto, extrater, axis=0)
t_train_auto0 = np.delete(t_train_auto, extrater, axis=0)
u_train_auto0 = np.delete(u_train_auto, extrater, axis=0)
v_train_auto0 = np.delete(v_train_auto, extrater, axis=0)

extrater = []
for i in range(len(x_train_auto)):
    if t_train_auto[i]<0.04:
        extrater.append(i)

x_train_auto = np.delete(x_train_auto, extrater, axis=0)
y_train_auto = np.delete(y_train_auto, extrater, axis=0)
t_train_auto = np.delete(t_train_auto, extrater, axis=0)
u_train_auto = np.delete(u_train_auto, extrater, axis=0)
v_train_auto = np.delete(v_train_auto, extrater, axis=0)

idx_auto0 = np.random.choice(x_train_auto0.shape[0], int(0.35 * len(x_net)), replace=False)
x0_net_auto0 = x_train_auto0[idx_auto0]
y0_net_auto0 = y_train_auto0[idx_auto0]
x_net_auto0 = x_train_auto0[idx_auto0]
y_net_auto0 = y_train_auto0[idx_auto0]
t_net_auto0 = t_train_auto0[idx_auto0]
u_net_auto0 = u_train_auto0[idx_auto0]
v_net_auto0 = v_train_auto0[idx_auto0]

idx_auto = np.random.choice(x_train_auto.shape[0], int(1 * len(x_net)), replace=False)
x0_net_auto = x_train_auto[idx_auto]
y0_net_auto = y_train_auto[idx_auto]
x_net_auto = x_train_auto[idx_auto]
y_net_auto = y_train_auto[idx_auto]
t_net_auto = t_train_auto[idx_auto]
u_net_auto = u_train_auto[idx_auto]
v_net_auto = v_train_auto[idx_auto]




x0_net_auto = np.vstack((x0_net_auto0, x0_net_auto))
y0_net_auto = np.vstack((y0_net_auto0, y0_net_auto))
x_net_auto = np.vstack((x_net_auto0, x_net_auto))
y_net_auto = np.vstack((y_net_auto0, y_net_auto))
t_net_auto = np.vstack((t_net_auto0, t_net_auto))
u_net_auto = np.vstack((u_net_auto0, u_net_auto))
v_net_auto = np.vstack((v_net_auto0, v_net_auto))


# 获取未被选中的索引
idx_remain0 = np.setdiff1d(np.arange(x_train_auto0.shape[0]), idx_auto0)
idx_remain = np.setdiff1d(np.arange(x_train_auto.shape[0]), idx_auto)
# 用补集索引取剩余数据
x_remain0 = x_train_auto0[idx_remain0]
y_remain0 = y_train_auto0[idx_remain0]
t_remain0 = t_train_auto0[idx_remain0]
u_remain0 = u_train_auto0[idx_remain0]
v_remain0 = v_train_auto0[idx_remain0]

x_remain = x_train_auto[idx_remain]
y_remain = y_train_auto[idx_remain]
t_remain = t_train_auto[idx_remain]
u_remain = u_train_auto[idx_remain]
v_remain = v_train_auto[idx_remain]


x_remain = np.vstack((x_remain0, x_remain))
y_remain = np.vstack((y_remain0, y_remain))
t_remain = np.vstack((t_remain0, t_remain))
u_remain = np.vstack((u_remain0, u_remain))
v_remain = np.vstack((v_remain0, v_remain))


# leak = set(idx_remain) & set(idx_auto)
# missing = set(range(x_train_auto.shape[0])) - set(idx_remain) - set(idx_auto)
#
# if leak:
#     print(f" Leakage: {len(leak)} overlapping indices")
# if missing:
#     print(f" Missing: {len(missing)} uncovered indices")
#
# print("No leakage, no missing")

#
# xxx_neet = x_net
# yyy_neet = y_net


# x0_train = np.vstack((x0_train,x0_net_auto))
# y0_train = np.vstack((y0_train,y0_net_auto))
# x_net = np.vstack((x_net,x_net_auto))
# y_net = np.vstack((y_net,y_net_auto))
# t_net = np.vstack((t_net,t_net_auto))
# u_net = np.vstack((u_net,u_net_auto))
# v_net = np.vstack((v_net,v_net_auto))

B_data = np.load('B.npz')
B_gauss_1 = B_data['B1']
B_gauss_2 = B_data['B2']
layers_2 = [500 * 2, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 2]
# layers_2 = [500 * 2, 60, 60, 60, 60, 60, 60, 60, 60, 3]
# p_net = np.array(p_net).flatten()[:, None]


# fig = plt.figure(figsize=(9, 6), dpi=300)
# ax = fig.add_subplot(111)
#
# plt.scatter(x_net,y_net,s =0.1, marker="o")
# # plt.scatter(xyt0_train[:,3:4],xyt0_train[:,6:7],s =0.1, marker="o",c='r')
# ax.set_xlabel('$x$', size=20)
# ax.set_ylabel('$y$', size=20)
# ax.tick_params(labelsize=15)
# plt.axis('equal')
# plt.show()


# cp_filename = "Cpnewelbow.csv"
#
# cp_Matrix = pd.read_csv(cp_filename, header=3)
# cp = np.array(cp_Matrix)
#
# #print('从fluent导出的训练数据为：')
# # train_data = np.delete(train_data, 2, axis=1)
# # train_data = np.delete(train_data, 4, axis=1)
# # train_data = np.delete(train_data, 0, axis=0)
# cp = cp.astype(float)
# np.set_printoptions(suppress=True)
# #print(train_data_test)
# # index = np.argwhere(train_data[:, 3:4] == 0.500999987 or train_data[:, 3:4] == 0.550999999 or train_data[:, 3:4] == 0.550999999)[:, 0:1].flatten()
# # N_p = 500
# # idx_p = np.random.choice(index.shape[0], N_p, replace=False)
# # index = index[idx_p]
#
#
# x_f_train = cp[:, 0:1]
# y_f_train = cp[:, 1:2]
# for i in range(4):
#     x_f_train = np.vstack([x_f_train,x_f_train])
#     y_f_train = np.vstack([y_f_train, y_f_train])
#
# x_f_train = x_f_train / L
# y_f_train = y_f_train / L



N_p = len(x_net)

# multiple_in = 1
# multiple_out = 2
multiple = 1
N_f = multiple * N_p

data = np.load('BULK_LOW_CP_before.npz')
x_f = data['x']
y_f = data['y']

y_f_max = max(y_f)
y_f = y_f_max-y_f

x_f = 0.082 * 0.001 * x_f
y_f = 0.082 * 0.001 * y_f

x_f = x_f / L
y_f = y_f / L

xxx_snap = x_f
yyy_snap = y_f
x_f = np.hstack([x_f,x_f,x_f])
y_f = np.hstack([y_f,y_f,y_f])

# N_f_in = multiple_in * N_p
# x_in_min = x_train.min(0)
# x_in_max = x_train.max(0)
# y_in_min = y_train.min(0)
# y_in_max = 0.15 / L

t_min = t_net.min(0)
t_max = t_net.max(0)

# N_f_out = multiple_out * N_p
# x_out_min = 0.5/L
# x_out_max = x_train.max(0)
# y_out_min = 0.15/L
# y_out_max = y_train.max(0)
# #print(x_min,x_max,y_min,y_max)
# x_f_train_in = x_in_min + (x_in_max - x_in_min) * lhs(1, N_f_in)
# y_f_train_in = y_in_min + (y_in_max - y_in_min) * lhs(1, N_f_in)
# t_f_train_in = t_min + (t_max - t_min) * lhs(1, N_f_in)
# x_f_train_out = x_out_min + (x_out_max - x_out_min) * lhs(1, N_f_out)
# y_f_train_out = y_out_min + (y_out_max - y_out_min) * lhs(1, N_f_out)
# idx_cp = np.random.choice(x_f_train.shape[0], N_f, replace=False)
idx_cp = np.random.choice(x_f.shape[0], N_f, replace=False)
x0_f_train = x_f[idx_cp]
y0_f_train = y_f[idx_cp]

x_f_train = x_f[:,None]
y_f_train = y_f[:,None]
t_f_train = t_min + (t_max - t_min) * lhs(1, N_f)
delta_t_train = [random.uniform(0,  0.005) for _ in range(N_f)]
delta_t_train = np.array(delta_t_train).flatten()[:,None]
delta_t_train = delta_t_train * (U / L)

t0_f_train = np.array(t_f_train).flatten()[:,None]
x0_f_train = np.array(x0_f_train).flatten()[:,None]
y0_f_train = np.array(y0_f_train).flatten()[:,None]
t_f_train = t0_f_train + delta_t_train
# t_f_train = []
# t0_f_train = t_net.flatten().tolist()
#
# for i in range(2000):
#     t_f_train.append(t0_f_train[:delta_i])
# t_f_train = np.array(t_f_train).flatten()[:, None]
#
# len_data = int(x_net.shape[0])
# x0_f_train_batch = x0_f_train[:len_data,:]
# y0_f_train_batch = y0_f_train[:len_data,:]
# t0_f_train_batch = t0_f_train[:len_data,:]
# t_f_train_batch = t_f_train[:len_data,:]
# for i in range(multiple - 1):
#     j = i + 1
#     x0_f_train_batch = np.hstack((x0_f_train_batch, x0_f_train[j * len_data:(j + 1) * len_data, :]))
#     y0_f_train_batch = np.hstack((y0_f_train_batch, y0_f_train[j * len_data:(j + 1) * len_data, :]))
#     t0_f_train_batch = np.hstack((t0_f_train_batch, t0_f_train[j * len_data:(j + 1) * len_data, :]))
#     t_f_train_batch = np.hstack((t_f_train_batch, t_f_train[j * len_data:(j + 1) * len_data, :]))
# # extrater_cylinder = []
# for i in range(len(x_f_train)):
#     if x_f_train[i]>0.005/L and x_f_train[i]<0.015/L and y_f_train[i]>0.005/L and y_f_train[i]<0.015/L:
#         extrater_cylinder.append(i)
#
# x_f_train = np.delete(x_f_train, extrater_cylinder, axis=0)
# y_f_train = np.delete(y_f_train, extrater_cylinder, axis=0)
# t_f_train = np.delete(t_f_train, extrater_cylinder, axis=0)
#
# N_f_extra = int(len(extrater_cylinder))
# x_f_train_extra = 0.015/L + (x_max - 0.015/L)*lhs(1, N_f_extra)
# y_f_train_extra = y_min + (y_max - y_min)*lhs(1, N_f_extra)
# t_f_train_extra = t_min + (t_max - t_min)*lhs(1, N_f_extra)
#
# x_f_train = np.vstack((x_f_train,x_f_train_extra))
# y_f_train = np.vstack((y_f_train,y_f_train_extra))
# t_f_train = np.vstack((t_f_train,t_f_train_extra))


# xyt0_train = np.hstack([x_net, y_net, t_net, x0_f_train_batch, y0_f_train_batch, t_f_train_batch])
xyt0_train = np.hstack([x_net, y_net, t_net, x0_f_train, y0_f_train, t_f_train])
xyuv_train = np.hstack([u_net, v_net])
#xyt0_star = np.hstack([x0_star, y0_star, t_star])
xyuv_test = np.hstack([xyt0_train,xyuv_train])



#jiangcaiyang
# M = []

# for i in range(int(len(x_net))):
#     if i % 100 != 0:
#         M.append(i)
#
# xyt0_train = np.delete(xyt0_train, M, axis=0)
# xyuv_train = np.delete(xyuv_train, M, axis=0)

# N_u = 20000
# idx = np.random.choice(xyt0_train.shape[0], N_u, replace=False)
# xyt0_train = xyt0_train[idx, :]
# xyuv_train = xyuv_train[idx, :]
#
fig = plt.figure(figsize=(9, 6), dpi=300)
ax = fig.add_subplot(111)

plt.scatter(xyt0_train[:,0:1],xyt0_train[:,1:2],s =0.1, marker="o")
# plt.scatter(xyt0_train[:,3:4],xyt0_train[:,5:6],s =0.1, marker="o",c='r')
ax.set_xlabel('$x$', size=20)
ax.set_ylabel('$y$', size=20)
ax.tick_params(labelsize=15)
plt.axis('equal')
plt.show()
##################################################################


# xyt0_train = torch.tensor(xyt0_train, requires_grad=True).float().to(device)
# xyuv_train = torch.tensor(xyuv_train, requires_grad=True).float().to(device)

# torch.set_default_tensor_type(torch.DoubleTensor)
xyt0_train = torch.tensor(xyt0_train).float()
xyuv_train = torch.tensor(xyuv_train).float()
B_gauss_2 = torch.tensor(B_gauss_2).float()


# model = TrajectoryNSNet(xyt0_train,  xyuv_train, B_gauss_10)
train_data = addbatch(xyt0_train,xyuv_train, 30000)
model = TrajectoryNSNet(B_gauss_2)

lambda_1 = (model.lambda_1)
lambda_1_value = lambda_1.detach().cpu().numpy()
print('l1')
print(lambda_1_value)

u_pred, v_pred, p_pred = model.predict(x_train_plot, y_train_plot, t_train_plot)
lambda_1 = 0.0008 * torch.sigmoid(model.lambda_1)
lambda_1_value = lambda_1.detach().cpu().numpy()
print(lambda_1_value)
error_u = np.linalg.norm(u_train_plot - u_pred, 2) / np.linalg.norm(u_train_auto, 2)
error_v = np.linalg.norm(v_train_plot - v_pred, 2) / np.linalg.norm(v_train_auto, 2)


print('Error u: %.8f' % (error_u))
print('Error v: %.8f' % (error_v))
print('l1: %.5f' % (1 / lambda_1_value))



wangge_u_pearsonr = u_train_plot.flatten()
wangge_v_pearsonr = v_train_plot.flatten()
u_test_pred_pearsonr = u_pred.flatten()
v_test_pred_pearsonr = v_pred.flatten()

coefficient_u_test ,_= stats.pearsonr(wangge_u_pearsonr,u_test_pred_pearsonr)
coefficient_v_test,_ = stats.pearsonr(wangge_v_pearsonr,v_test_pred_pearsonr)
print('Coefficient u test: %.8f' % (coefficient_u_test))
print('Coefficient v test: %.8f' % (coefficient_v_test))








#############without  PIV overlap ############################

u_pred_remain, v_pred_remain, p_pred_remain = model.predict(x_remain, y_remain, t_remain)

error_u_remain = np.linalg.norm(u_remain - u_pred_remain, 2) / np.linalg.norm(u_remain, 2)
error_v_remain = np.linalg.norm(v_remain - v_pred_remain, 2) / np.linalg.norm(v_remain, 2)


print('Error u no overlap: %.8f' % (error_u_remain))
print('Error v no overlap: %.8f' % (error_v_remain))


wangge_u_pearsonr_remain = u_remain.flatten()
wangge_v_pearsonr_remain = v_remain.flatten()
u_test_pred_pearsonr_remain = u_pred_remain.flatten()
v_test_pred_pearsonr_remain = v_pred_remain.flatten()

coefficient_u_test_remain ,_= stats.pearsonr(wangge_u_pearsonr_remain,u_test_pred_pearsonr_remain)
coefficient_v_test_remain,_ = stats.pearsonr(wangge_v_pearsonr_remain,v_test_pred_pearsonr_remain)
print('Coefficient u test no overlap: %.8f' % (coefficient_u_test_remain))
print('Coefficient v test no overlap: %.8f' % (coefficient_v_test_remain))
#########################################################################################################

folder_path = os.path.join(os.path.dirname(__file__), 'suanli3_matlab_npz')


npz_file = '000002.mat'
with h5py.File(os.path.join(folder_path, npz_file), 'r') as data_temp:
    y_temp = np.array(data_temp['ymesh']).flatten()[:, None]
    x_temp = np.array(data_temp['xmesh']).flatten()[:, None]
    u_temp = np.array(data_temp['u']).flatten()[:, None]
    v_temp = np.array(data_temp['v']).flatten()[:, None]
data_temp = np.hstack((x_temp, y_temp, u_temp, v_temp))
data_temp = data_temp[~np.isnan(data_temp).any(axis=1)]
print(f"处理文件: {npz_file}, 数据形状: {data_temp.shape}")  # 打印数据形状

# 计算 y_f_max 和 yyy_snap
xxx_snap = data_temp[:, 0][:, None]
yyy_snap = data_temp[:, 1][:, None]
uuu_snap = data_temp[:, 2][:, None]
vvv_snap = data_temp[:, 3][:, None]

yyy_snap_max = max(yyy_snap)
yyy_snap = yyy_snap_max - yyy_snap
vvv_snap = -vvv_snap
u_mag = (uuu_snap ** 2 + vvv_snap ** 2) ** 0.5
# 缩放
xxx_snap = xxx_snap / L
yyy_snap = yyy_snap / L

# 计算 ttt_snap
file_number = int(int(re.search(r'\d+', npz_file).group()))  # 从文件名中提取数字
print(file_number)
ttt_snap = 0.005 * file_number * (U / L)
ttt_snap = np.full((len(xxx_snap), 1), ttt_snap)  # 创建相应形状的数组

# Flatten arrays
xxx_snap = np.array(xxx_snap).flatten()[:, None]
yyy_snap = np.array(yyy_snap).flatten()[:, None]

# 预测
u_pred, v_pred, p_pred = model.predict(xxx_snap, yyy_snap, ttt_snap)
u_pred = u_pred * U
v_pred = v_pred * U
p_pred = p_pred * (1328.4 * (U ** 2))
u_mag_pred = (u_pred ** 2 + v_pred ** 2) ** 0.5
NE_u_2 = abs(u_pred - uuu_snap) / uuu_plot_cor
NE_v_2 = abs(v_pred - vvv_snap) / vvv_plot_cor
NE_mag_2 = abs(u_mag_pred - u_mag) / 0.5
# np.savetxt('3NE_u_2.csv', NE_u_2, fmt='%.18f', delimiter=',', newline='\n')
# np.savetxt('3NE_v_2.csv', NE_v_2, fmt='%.18f', delimiter=',', newline='\n')
fig = plt.figure(dpi=600,figsize=(5,2))
ax1= fig.add_subplot(121,aspect='equal')
ax2= fig.add_subplot(122,aspect='equal')
U_pred = ax2.scatter(xxx_snap,yyy_snap, c=u_mag_pred, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmax= 0.5, vmin=0)
U_true = ax1.scatter(xxx_snap,yyy_snap, c=u_mag, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmax= 0.5, vmin=0)
# ax1.set_xlabel('$x$', size=10)
# ax2.set_xlabel('$x$', size=10)
# ax1.set_ylabel('$y$', size=10)
# ax2.set_ylabel('$y$', size=10)
ax1.set_title('u true t=2s', fontsize = 10)
ax2.set_title('u predict t=2s', fontsize = 10)
ax1.set_xticks([])
ax1.set_yticks([])
for spine in ax1.spines.values():
    spine.set_visible(False)
ax2.set_xticks([])
ax2.set_yticks([])
for spine in ax2.spines.values():
    spine.set_visible(False)
fig.subplots_adjust(hspace=10.0)
clim = U_true.get_clim()
# 创建包含五个刻度位置的数组
ticks_positions = np.linspace(clim[0], clim[1], 5)

# 添加颜色条，并指定其宽度、长度、刻度位置及格式
cbar = fig.colorbar(U_true, ax=[ax1, ax2], fraction=0.046, pad=0.04, ticks=ticks_positions, format='%.2f')
cbar.ax.tick_params(labelsize=8)  # 设置刻度标签字体大小
plt.rcParams['svg.fonttype'] = 'none'
fig.savefig('3_u_mag_2' + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()

fig = plt.figure(dpi=600,figsize=(5,2))
# ax1= fig.add_subplot(121,aspect='equal')
ax2= fig.add_subplot(122,aspect='equal')
U_pred = ax2.scatter(xxx_snap,yyy_snap, c=p_pred, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmin=-500, vmax= 300)
# U_true = ax1.scatter(xxx_snap,yyy_snap, c=u_mag, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmax= 0.5, vmin=0)
# ax1.set_xlabel('$x$', size=10)
# ax2.set_xlabel('$x$', size=10)
# ax1.set_ylabel('$y$', size=10)
# ax2.set_ylabel('$y$', size=10)
ax2.set_title('p true t=2s', fontsize = 10)
ax2.set_xticks([])
ax2.set_yticks([])
for spine in ax2.spines.values():
    spine.set_visible(False)
fig.subplots_adjust(hspace=10.0)
clim = U_pred.get_clim()
# 创建包含五个刻度位置的数组
ticks_positions = np.linspace(clim[0], clim[1], 5)

# 添加颜色条，并指定其宽度、长度、刻度位置及格式
cbar = fig.colorbar(U_pred, ax=ax2, fraction=0.046, pad=0.04, ticks=ticks_positions, format='%.2f')
cbar.ax.tick_params(labelsize=8)  # 设置刻度标签字体大小
plt.rcParams['svg.fonttype'] = 'none'
fig.savefig('3_p_mag_2' + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()
##############################################################################
npz_file = '000025.mat'
with h5py.File(os.path.join(folder_path, npz_file), 'r') as data_temp:
    y_temp = np.array(data_temp['ymesh']).flatten()[:, None]
    x_temp = np.array(data_temp['xmesh']).flatten()[:, None]
    u_temp = np.array(data_temp['u']).flatten()[:, None]
    v_temp = np.array(data_temp['v']).flatten()[:, None]
data_temp = np.hstack((x_temp, y_temp, u_temp, v_temp))
data_temp = data_temp[~np.isnan(data_temp).any(axis=1)]
print(f"处理文件: {npz_file}, 数据形状: {data_temp.shape}")  # 打印数据形状

# 计算 y_f_max 和 yyy_snap
xxx_snap = data_temp[:, 0][:, None]
yyy_snap = data_temp[:, 1][:, None]
uuu_snap = data_temp[:, 2][:, None]
vvv_snap = data_temp[:, 3][:, None]

yyy_snap_max = max(yyy_snap)
yyy_snap = yyy_snap_max - yyy_snap
vvv_snap = -vvv_snap
u_mag = (uuu_snap ** 2 + vvv_snap ** 2) ** 0.5
# 缩放
xxx_snap = xxx_snap / L
yyy_snap = yyy_snap / L

# 计算 ttt_snap
file_number = int(int(re.search(r'\d+', npz_file).group()))  # 从文件名中提取数字
print(file_number)
ttt_snap = 0.005 * file_number * (U / L)
ttt_snap = np.full((len(xxx_snap), 1), ttt_snap)  # 创建相应形状的数组

# Flatten arrays
xxx_snap = np.array(xxx_snap).flatten()[:, None]
yyy_snap = np.array(yyy_snap).flatten()[:, None]

# 预测
u_pred, v_pred, p_pred = model.predict(xxx_snap, yyy_snap, ttt_snap)
u_pred = u_pred * U
v_pred = v_pred * U
p_pred = p_pred * (1328.4 * (U ** 2))
u_mag_pred = (u_pred ** 2 + v_pred ** 2) ** 0.5
NE_u_25 = abs(u_pred - uuu_snap) / uuu_plot_cor
NE_v_25 = abs(v_pred - vvv_snap) / vvv_plot_cor
NE_mag_25 = abs(u_mag_pred - u_mag) / 0.5

fig = plt.figure(dpi=600,figsize=(5,2))
ax1= fig.add_subplot(121,aspect='equal')
ax2= fig.add_subplot(122,aspect='equal')
U_pred = ax2.scatter(xxx_snap,yyy_snap, c=u_mag_pred, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmax= 0.5, vmin=0)
U_true = ax1.scatter(xxx_snap,yyy_snap, c=u_mag, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmax= 0.5, vmin=0)
# ax1.set_xlabel('$x$', size=10)
# ax2.set_xlabel('$x$', size=10)
# ax1.set_ylabel('$y$', size=10)
# ax2.set_ylabel('$y$', size=10)
ax1.set_title('u true t=25s', fontsize = 10)
ax2.set_title('u predict t=25s', fontsize = 10)
ax1.set_xticks([])
ax1.set_yticks([])
for spine in ax1.spines.values():
    spine.set_visible(False)
ax2.set_xticks([])
ax2.set_yticks([])
for spine in ax2.spines.values():
    spine.set_visible(False)
fig.subplots_adjust(hspace=10.0)
clim = U_true.get_clim()
# 创建包含五个刻度位置的数组
ticks_positions = np.linspace(clim[0], clim[1], 5)

# 添加颜色条，并指定其宽度、长度、刻度位置及格式
cbar = fig.colorbar(U_true, ax=[ax1, ax2], fraction=0.046, pad=0.04, ticks=ticks_positions, format='%.2f')
cbar.ax.tick_params(labelsize=8)  # 设置刻度标签字体大小
plt.rcParams['svg.fonttype'] = 'none'
fig.savefig('3_u_mag_25' + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()



fig = plt.figure(dpi=600,figsize=(5,2))
# ax1= fig.add_subplot(121,aspect='equal')
ax2= fig.add_subplot(122,aspect='equal')
U_pred = ax2.scatter(xxx_snap,yyy_snap, c=p_pred, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmin=-500, vmax= 300)
# U_true = ax1.scatter(xxx_snap,yyy_snap, c=u_mag, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmax= 0.5, vmin=0)
# ax1.set_xlabel('$x$', size=10)
# ax2.set_xlabel('$x$', size=10)
# ax1.set_ylabel('$y$', size=10)
# ax2.set_ylabel('$y$', size=10)
ax2.set_title('p true t=25s', fontsize = 10)
ax2.set_xticks([])
ax2.set_yticks([])
for spine in ax2.spines.values():
    spine.set_visible(False)
fig.subplots_adjust(hspace=10.0)
clim = U_pred.get_clim()
# 创建包含五个刻度位置的数组
ticks_positions = np.linspace(clim[0], clim[1], 5)

# 添加颜色条，并指定其宽度、长度、刻度位置及格式
cbar = fig.colorbar(U_pred, ax=ax2, fraction=0.046, pad=0.04, ticks=ticks_positions, format='%.2f')
cbar.ax.tick_params(labelsize=8)  # 设置刻度标签字体大小
plt.rcParams['svg.fonttype'] = 'none'
fig.savefig('3_p_mag_25' + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()
######################################################################################
npz_file = '000050.mat'
with h5py.File(os.path.join(folder_path, npz_file), 'r') as data_temp:
    y_temp = np.array(data_temp['ymesh']).flatten()[:, None]
    x_temp = np.array(data_temp['xmesh']).flatten()[:, None]
    u_temp = np.array(data_temp['u']).flatten()[:, None]
    v_temp = np.array(data_temp['v']).flatten()[:, None]
data_temp = np.hstack((x_temp, y_temp, u_temp, v_temp))
data_temp = data_temp[~np.isnan(data_temp).any(axis=1)]
print(f"处理文件: {npz_file}, 数据形状: {data_temp.shape}")  # 打印数据形状

# 计算 y_f_max 和 yyy_snap
xxx_snap = data_temp[:, 0][:, None]
yyy_snap = data_temp[:, 1][:, None]
uuu_snap = data_temp[:, 2][:, None]
vvv_snap = data_temp[:, 3][:, None]

yyy_snap_max = max(yyy_snap)
yyy_snap = yyy_snap_max - yyy_snap
vvv_snap = -vvv_snap
u_mag = (uuu_snap ** 2 + vvv_snap ** 2) ** 0.5
# 缩放
xxx_snap = xxx_snap / L
yyy_snap = yyy_snap / L

# 计算 ttt_snap
file_number = int(int(re.search(r'\d+', npz_file).group()))  # 从文件名中提取数字
print(file_number)
ttt_snap = 0.005 * file_number * (U / L)
ttt_snap = np.full((len(xxx_snap), 1), ttt_snap)  # 创建相应形状的数组

# Flatten arrays
xxx_snap = np.array(xxx_snap).flatten()[:, None]
yyy_snap = np.array(yyy_snap).flatten()[:, None]

# 预测
u_pred, v_pred, p_pred = model.predict(xxx_snap, yyy_snap, ttt_snap)
u_pred = u_pred * U
v_pred = v_pred * U
p_pred = p_pred * (1328.4 * (U ** 2))
u_mag_pred = (u_pred ** 2 + v_pred ** 2) ** 0.5
NE_u_50 = abs(u_pred - uuu_snap) / uuu_plot_cor
NE_v_50 = abs(v_pred - vvv_snap) / vvv_plot_cor
NE_mag_50 = abs(u_mag_pred - u_mag) / 0.5

fig = plt.figure(dpi=600,figsize=(5,2))
ax1= fig.add_subplot(121,aspect='equal')
ax2= fig.add_subplot(122,aspect='equal')
U_pred = ax2.scatter(xxx_snap,yyy_snap, c=u_mag_pred, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmax= 0.5, vmin=0)
U_true = ax1.scatter(xxx_snap,yyy_snap, c=u_mag, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmax= 0.5, vmin=0)
# ax1.set_xlabel('$x$', size=10)
# ax2.set_xlabel('$x$', size=10)
# ax1.set_ylabel('$y$', size=10)
# ax2.set_ylabel('$y$', size=10)
ax1.set_title('u true t=50s', fontsize = 10)
ax2.set_title('u predict t=50s', fontsize = 10)
ax1.set_xticks([])
ax1.set_yticks([])
for spine in ax1.spines.values():
    spine.set_visible(False)
ax2.set_xticks([])
ax2.set_yticks([])
for spine in ax2.spines.values():
    spine.set_visible(False)
fig.subplots_adjust(hspace=10.0)
clim = U_true.get_clim()
# 创建包含五个刻度位置的数组
ticks_positions = np.linspace(clim[0], clim[1], 5)

# 添加颜色条，并指定其宽度、长度、刻度位置及格式
cbar = fig.colorbar(U_true, ax=[ax1, ax2], fraction=0.046, pad=0.04, ticks=ticks_positions, format='%.2f')
cbar.ax.tick_params(labelsize=8)  # 设置刻度标签字体大小
plt.rcParams['svg.fonttype'] = 'none'
fig.savefig('3_u_mag_50' + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()


fig = plt.figure(dpi=600,figsize=(5,2))
# ax1= fig.add_subplot(121,aspect='equal')
ax2= fig.add_subplot(122,aspect='equal')
U_pred = ax2.scatter(xxx_snap,yyy_snap, c=p_pred, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmin=-500, vmax= 300)
# U_true = ax1.scatter(xxx_snap,yyy_snap, c=u_mag, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmax= 0.5, vmin=0)
# ax1.set_xlabel('$x$', size=10)
# ax2.set_xlabel('$x$', size=10)
# ax1.set_ylabel('$y$', size=10)
# ax2.set_ylabel('$y$', size=10)
ax2.set_title('p true t=50s', fontsize = 10)
ax2.set_xticks([])
ax2.set_yticks([])
for spine in ax2.spines.values():
    spine.set_visible(False)
fig.subplots_adjust(hspace=10.0)
clim = U_pred.get_clim()
# 创建包含五个刻度位置的数组
ticks_positions = np.linspace(clim[0], clim[1], 5)

# 添加颜色条，并指定其宽度、长度、刻度位置及格式
cbar = fig.colorbar(U_pred, ax=ax2, fraction=0.046, pad=0.04, ticks=ticks_positions, format='%.2f')
cbar.ax.tick_params(labelsize=8)  # 设置刻度标签字体大小
plt.rcParams['svg.fonttype'] = 'none'
fig.savefig('3_p_mag_50' + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()

######################################
npz_file = '000040.mat'
with h5py.File(os.path.join(folder_path, npz_file), 'r') as data_temp:
    y_temp = np.array(data_temp['ymesh']).flatten()[:, None]
    x_temp = np.array(data_temp['xmesh']).flatten()[:, None]
    u_temp = np.array(data_temp['u']).flatten()[:, None]
    v_temp = np.array(data_temp['v']).flatten()[:, None]
data_temp = np.hstack((x_temp, y_temp, u_temp, v_temp))
data_temp = data_temp[~np.isnan(data_temp).any(axis=1)]
print(f"处理文件: {npz_file}, 数据形状: {data_temp.shape}")  # 打印数据形状

# 计算 y_f_max 和 yyy_snap
xxx_snap = data_temp[:, 0][:, None]
yyy_snap = data_temp[:, 1][:, None]
uuu_snap = data_temp[:, 2][:, None]
vvv_snap = data_temp[:, 3][:, None]

yyy_snap_max = max(yyy_snap)
yyy_snap = yyy_snap_max - yyy_snap
vvv_snap = -vvv_snap
u_mag = (uuu_snap ** 2 + vvv_snap ** 2) ** 0.5
# 缩放
xxx_snap = xxx_snap / L
yyy_snap = yyy_snap / L

# 计算 ttt_snap
file_number = int(int(re.search(r'\d+', npz_file).group()))  # 从文件名中提取数字
print(file_number)
ttt_snap = 0.005 * file_number * (U / L)
ttt_snap = np.full((len(xxx_snap), 1), ttt_snap)  # 创建相应形状的数组

# Flatten arrays
xxx_snap = np.array(xxx_snap).flatten()[:, None]
yyy_snap = np.array(yyy_snap).flatten()[:, None]

# 预测
u_pred, v_pred, p_pred = model.predict(xxx_snap, yyy_snap, ttt_snap)
u_pred = u_pred * U
v_pred = v_pred * U
p_pred = p_pred * (1328.4 * (U ** 2))
u_mag_pred = (u_pred ** 2 + v_pred ** 2) ** 0.5
NE_u_40 = abs(u_pred - uuu_snap) / uuu_plot_cor
NE_v_40 = abs(v_pred - vvv_snap) / vvv_plot_cor
NE_mag_40 = abs(u_mag_pred - u_mag) / 0.5

fig = plt.figure(dpi=600,figsize=(5,2))
ax1= fig.add_subplot(121,aspect='equal')
ax2= fig.add_subplot(122,aspect='equal')
U_pred = ax2.scatter(xxx_snap,yyy_snap, c=u_mag_pred, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmax= 0.5, vmin=0)
U_true = ax1.scatter(xxx_snap,yyy_snap, c=u_mag, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmax= 0.5, vmin=0)
# ax1.set_xlabel('$x$', size=10)
# ax2.set_xlabel('$x$', size=10)
# ax1.set_ylabel('$y$', size=10)
# ax2.set_ylabel('$y$', size=10)
ax1.set_title('u true t=40s', fontsize = 10)
ax2.set_title('u predict t=40s', fontsize = 10)
ax1.set_xticks([])
ax1.set_yticks([])
for spine in ax1.spines.values():
    spine.set_visible(False)
ax2.set_xticks([])
ax2.set_yticks([])
for spine in ax2.spines.values():
    spine.set_visible(False)
fig.subplots_adjust(hspace=10.0)
clim = U_true.get_clim()
# 创建包含五个刻度位置的数组
ticks_positions = np.linspace(clim[0], clim[1], 5)

# 添加颜色条，并指定其宽度、长度、刻度位置及格式
cbar = fig.colorbar(U_true, ax=[ax1, ax2], fraction=0.046, pad=0.04, ticks=ticks_positions, format='%.2f')
cbar.ax.tick_params(labelsize=8)  # 设置刻度标签字体大小
plt.rcParams['svg.fonttype'] = 'none'
fig.savefig('3_u_mag_40' + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()



fig = plt.figure(dpi=600,figsize=(5,2))
# ax1= fig.add_subplot(121,aspect='equal')
ax2= fig.add_subplot(122,aspect='equal')
U_pred = ax2.scatter(xxx_snap,yyy_snap, c=p_pred, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmin=-500, vmax= 300)
# U_true = ax1.scatter(xxx_snap,yyy_snap, c=u_mag, cmap='rainbow', s=1, marker=',', alpha=0.9, edgecolors='none', rasterized=True, vmax= 0.5, vmin=0)
# ax1.set_xlabel('$x$', size=10)
# ax2.set_xlabel('$x$', size=10)
# ax1.set_ylabel('$y$', size=10)
# ax2.set_ylabel('$y$', size=10)
ax2.set_title('p true t=40s', fontsize = 10)
ax2.set_xticks([])
ax2.set_yticks([])
for spine in ax2.spines.values():
    spine.set_visible(False)
fig.subplots_adjust(hspace=10.0)
clim = U_pred.get_clim()
# 创建包含五个刻度位置的数组
ticks_positions = np.linspace(clim[0], clim[1], 5)

# 添加颜色条，并指定其宽度、长度、刻度位置及格式
cbar = fig.colorbar(U_pred, ax=ax2, fraction=0.046, pad=0.04, ticks=ticks_positions, format='%.2f')
cbar.ax.tick_params(labelsize=8)  # 设置刻度标签字体大小
plt.rcParams['svg.fonttype'] = 'none'
fig.savefig('3_p_mag_40' + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()
















########################################################################################
def verify_exact_overlap(x_mat, y_mat, t_mat, x_auto, y_auto, t_auto):
    """
    Returns:
        match_mask: bool，len(x_mat)，True means match in mat data
        n_overlap: match number
        n_total: total mat data number
    """
    scale = 1e8

    def encode(x, y, t):
        return (np.round(np.asarray(x).flatten() * scale).astype(np.int64) * 1000000 +
                np.round(np.asarray(y).flatten() * scale).astype(np.int64) * 1000 +
                np.round(np.asarray(t).flatten() * scale).astype(np.int64))

    keys_mat = encode(x_mat, y_mat, t_mat)
    keys_auto = encode(x_auto, y_auto, t_auto)

    # overlap
    auto_set = set(keys_auto)
    match_mask = np.array([k in auto_set for k in keys_mat])

    n_total = len(keys_mat)
    n_overlap = int(np.sum(match_mask))
    return match_mask, n_overlap, n_total


# ======================== 主验证流程 ========================

target_files = [2, 25, 50, 40]
U_over_L = U / L

t_auto_flat = np.asarray(t_net_auto).flatten()
x_auto_flat = np.asarray(x_net_auto).flatten()
y_auto_flat = np.asarray(y_net_auto).flatten()

fn_auto = np.round(t_auto_flat / (0.005 * U_over_L)).astype(int)


auto_indices_by_fn = {}
for fn in target_files:
    mask = fn_auto == fn
    auto_indices_by_fn[fn] = np.where(mask)[0]

print("=" * 75)
print("Training PIV data vs Overlap data")
print(f"Total training PIV data: {len(x_net_auto)}")
print("=" * 75)
print(f"{'Timestep':>6} | {'Training PIV data':>16} | {'Overlap data':>14} | {'Differentials':>6} | Results")
print("-" * 75)

for fn in target_files:
    # ---- 训练集中该时间步的点数 ----
    idx = auto_indices_by_fn.get(fn, np.array([], dtype=int))
    n_auto_at_fn = len(idx)

    if n_auto_at_fn == 0:
        print(f"{fn:>6} | {0:>16} | {'N/A':>14} | {'N/A':>6} | ⚠️ No training data in this timestep")
        continue

    # ---- 读取对应 mat 文件 ----
    fname = f'{fn:06d}.mat'
    with h5py.File(os.path.join(folder_path, fname), 'r') as d:
        x_raw = np.array(d['xmesh']).flatten()
        y_raw = np.array(d['ymesh']).flatten()

    y_max = np.max(y_raw)
    x_mat = (x_raw / L).astype(np.float64)
    y_mat = ((y_max - y_raw) / L).astype(np.float64)
    t_mat = np.full_like(x_mat, 0.005 * fn * U_over_L)

    # ---- 调用统一验证函数（注意方向：mat → 训练集该时刻子集）----
    _, n_overlap, _ = verify_exact_overlap(
        x_mat, y_mat, t_mat,
        x_auto_flat[idx], y_auto_flat[idx], t_auto_flat[idx]
    )

    # ---- 对比：训练集该时刻点数 vs 从mat中精确匹配回来的重叠数 ----
    diff = n_auto_at_fn - n_overlap
    status = "True" if diff == 0 else f"False Loss{diff}"
    print(f"{fn:>6} | {n_auto_at_fn:>16} | {n_overlap:>14} | {diff:>16} | {status}")

print("=" * 75)





######################################################################################取1 25 50
npz_file = '000002.mat'
with h5py.File(os.path.join(folder_path, npz_file), 'r') as data_temp:
    y_temp = np.array(data_temp['ymesh']).flatten()[:, None]
    x_temp = np.array(data_temp['xmesh']).flatten()[:, None]
    u_temp = np.array(data_temp['u']).flatten()[:, None]
    v_temp = np.array(data_temp['v']).flatten()[:, None]
data_temp = np.hstack((x_temp, y_temp, u_temp, v_temp))
data_temp = data_temp[~np.isnan(data_temp).any(axis=1)]
print(f"处理文件: {npz_file}, 数据形状: {data_temp.shape}")  # 打印数据形状

# 计算 y_f_max 和 yyy_snap
xxx_snap = data_temp[:, 0][:, None]
yyy_snap = data_temp[:, 1][:, None]
uuu_snap = data_temp[:, 2][:, None]
vvv_snap = data_temp[:, 3][:, None]

yyy_snap_max = max(yyy_snap)
yyy_snap = yyy_snap_max - yyy_snap
vvv_snap = -vvv_snap
u_mag = (uuu_snap ** 2 + vvv_snap ** 2) ** 0.5
# 缩放
xxx_snap = xxx_snap / L
yyy_snap = yyy_snap / L

# 计算 ttt_snap
file_number = int(int(re.search(r'\d+', npz_file).group()))  # 从文件名中提取数字
print(file_number)
ttt_snap = 0.005 * file_number * (U / L)
ttt_snap = np.full((len(xxx_snap), 1), ttt_snap)  # 创建相应形状的数组

# Flatten arrays
xxx_snap = np.array(xxx_snap).flatten()[:, None]
yyy_snap = np.array(yyy_snap).flatten()[:, None]


##################################################################################################
idx_fn_time = np.where(fn_auto == file_number)[0]

if len(idx_fn_time) > 0:
    match_mask, n_overlap, n_total = verify_exact_overlap(
        xxx_snap.flatten(), yyy_snap.flatten(), ttt_snap.flatten(),
        np.asarray(x_net_auto).flatten()[idx_fn_time],
        np.asarray(y_net_auto).flatten()[idx_fn_time],
        np.asarray(t_net_auto).flatten()[idx_fn_time]
    )
    non_overlap_mask = ~match_mask
    print(f"t={file_number}: mat total data number={n_total}, overlap={n_overlap}, non overlap={np.sum(non_overlap_mask)}")

    xxx_overlap = xxx_snap[match_mask]
    yyy_overlap = yyy_snap[match_mask]

    xxx_snap = xxx_snap[non_overlap_mask]
    yyy_snap = yyy_snap[non_overlap_mask]
    uuu_snap = uuu_snap[non_overlap_mask]
    vvv_snap = vvv_snap[non_overlap_mask]
    u_mag = u_mag[non_overlap_mask]
    ttt_snap = ttt_snap[non_overlap_mask]
##################################################################################################

# 预测
u_pred, v_pred, p_pred = model.predict(xxx_snap, yyy_snap, ttt_snap)
u_pred = u_pred * U
v_pred = v_pred * U
p_pred = p_pred * (1328.4 * (U ** 2))
u_mag_pred = (u_pred ** 2 + v_pred ** 2) ** 0.5
NE_u_2 = abs(u_pred - uuu_snap) / uuu_plot_cor
NE_v_2 = abs(v_pred - vvv_snap) / vvv_plot_cor
NE_mag_2 = abs(u_mag_pred - u_mag) / 0.5
np.savetxt('3NE_mag_2_nonoverlap.csv', NE_mag_2, fmt='%.18f', delimiter=',', newline='\n')

##############################################################################
npz_file = '000025.mat'
with h5py.File(os.path.join(folder_path, npz_file), 'r') as data_temp:
    y_temp = np.array(data_temp['ymesh']).flatten()[:, None]
    x_temp = np.array(data_temp['xmesh']).flatten()[:, None]
    u_temp = np.array(data_temp['u']).flatten()[:, None]
    v_temp = np.array(data_temp['v']).flatten()[:, None]
data_temp = np.hstack((x_temp, y_temp, u_temp, v_temp))
data_temp = data_temp[~np.isnan(data_temp).any(axis=1)]
print(f"处理文件: {npz_file}, 数据形状: {data_temp.shape}")  # 打印数据形状

# 计算 y_f_max 和 yyy_snap
xxx_snap = data_temp[:, 0][:, None]
yyy_snap = data_temp[:, 1][:, None]
uuu_snap = data_temp[:, 2][:, None]
vvv_snap = data_temp[:, 3][:, None]

yyy_snap_max = max(yyy_snap)
yyy_snap = yyy_snap_max - yyy_snap
vvv_snap = -vvv_snap
u_mag = (uuu_snap ** 2 + vvv_snap ** 2) ** 0.5
# 缩放
xxx_snap = xxx_snap / L
yyy_snap = yyy_snap / L

# 计算 ttt_snap
file_number = int(int(re.search(r'\d+', npz_file).group()))  # 从文件名中提取数字
print(file_number)
ttt_snap = 0.005 * file_number * (U / L)
ttt_snap = np.full((len(xxx_snap), 1), ttt_snap)  # 创建相应形状的数组

# Flatten arrays
xxx_snap = np.array(xxx_snap).flatten()[:, None]
yyy_snap = np.array(yyy_snap).flatten()[:, None]


##################################################################################################
idx_fn_time = np.where(fn_auto == file_number)[0]

if len(idx_fn_time) > 0:
    match_mask, n_overlap, n_total = verify_exact_overlap(
        xxx_snap.flatten(), yyy_snap.flatten(), ttt_snap.flatten(),
        np.asarray(x_net_auto).flatten()[idx_fn_time],
        np.asarray(y_net_auto).flatten()[idx_fn_time],
        np.asarray(t_net_auto).flatten()[idx_fn_time]
    )
    non_overlap_mask = ~match_mask
    print(f"t={file_number}: mat total data number={n_total}, overlap={n_overlap}, non overlap={np.sum(non_overlap_mask)}")

    xxx_overlap = xxx_snap[match_mask]
    yyy_overlap = yyy_snap[match_mask]

    xxx_snap = xxx_snap[non_overlap_mask]
    yyy_snap = yyy_snap[non_overlap_mask]
    uuu_snap = uuu_snap[non_overlap_mask]
    vvv_snap = vvv_snap[non_overlap_mask]
    u_mag = u_mag[non_overlap_mask]
    ttt_snap = ttt_snap[non_overlap_mask]
##################################################################################################

# 预测
u_pred, v_pred, p_pred = model.predict(xxx_snap, yyy_snap, ttt_snap)
u_pred = u_pred * U
v_pred = v_pred * U
p_pred = p_pred * (1328.4 * (U ** 2))
u_mag_pred = (u_pred ** 2 + v_pred ** 2) ** 0.5
NE_u_25 = abs(u_pred - uuu_snap) / uuu_plot_cor
NE_v_25 = abs(v_pred - vvv_snap) / vvv_plot_cor
NE_mag_25 = abs(u_mag_pred - u_mag) / 0.5
np.savetxt('3NE_mag_25_nonoverlap.csv', NE_mag_25, fmt='%.18f', delimiter=',', newline='\n')

######################################################################################
npz_file = '000050.mat'
with h5py.File(os.path.join(folder_path, npz_file), 'r') as data_temp:
    y_temp = np.array(data_temp['ymesh']).flatten()[:, None]
    x_temp = np.array(data_temp['xmesh']).flatten()[:, None]
    u_temp = np.array(data_temp['u']).flatten()[:, None]
    v_temp = np.array(data_temp['v']).flatten()[:, None]
data_temp = np.hstack((x_temp, y_temp, u_temp, v_temp))
data_temp = data_temp[~np.isnan(data_temp).any(axis=1)]
print(f"处理文件: {npz_file}, 数据形状: {data_temp.shape}")  # 打印数据形状

# 计算 y_f_max 和 yyy_snap
xxx_snap = data_temp[:, 0][:, None]
yyy_snap = data_temp[:, 1][:, None]
uuu_snap = data_temp[:, 2][:, None]
vvv_snap = data_temp[:, 3][:, None]

yyy_snap_max = max(yyy_snap)
yyy_snap = yyy_snap_max - yyy_snap
vvv_snap = -vvv_snap
u_mag = (uuu_snap ** 2 + vvv_snap ** 2) ** 0.5
# 缩放
xxx_snap = xxx_snap / L
yyy_snap = yyy_snap / L

# 计算 ttt_snap
file_number = int(int(re.search(r'\d+', npz_file).group()))  # 从文件名中提取数字
print(file_number)
ttt_snap = 0.005 * file_number * (U / L)
ttt_snap = np.full((len(xxx_snap), 1), ttt_snap)  # 创建相应形状的数组

# Flatten arrays
xxx_snap = np.array(xxx_snap).flatten()[:, None]
yyy_snap = np.array(yyy_snap).flatten()[:, None]


##################################################################################################
idx_fn_time = np.where(fn_auto == file_number)[0]

if len(idx_fn_time) > 0:
    match_mask, n_overlap, n_total = verify_exact_overlap(
        xxx_snap.flatten(), yyy_snap.flatten(), ttt_snap.flatten(),
        np.asarray(x_net_auto).flatten()[idx_fn_time],
        np.asarray(y_net_auto).flatten()[idx_fn_time],
        np.asarray(t_net_auto).flatten()[idx_fn_time]
    )
    non_overlap_mask = ~match_mask
    print(f"t={file_number}: mat total data number={n_total}, overlap={n_overlap}, non overlap={np.sum(non_overlap_mask)}")

    xxx_overlap = xxx_snap[match_mask]
    yyy_overlap = yyy_snap[match_mask]

    xxx_snap = xxx_snap[non_overlap_mask]
    yyy_snap = yyy_snap[non_overlap_mask]
    uuu_snap = uuu_snap[non_overlap_mask]
    vvv_snap = vvv_snap[non_overlap_mask]
    u_mag = u_mag[non_overlap_mask]
    ttt_snap = ttt_snap[non_overlap_mask]
##################################################################################################


# 预测
u_pred, v_pred, p_pred = model.predict(xxx_snap, yyy_snap, ttt_snap)
u_pred = u_pred * U
v_pred = v_pred * U
p_pred = p_pred * (1328.4 * (U ** 2))
u_mag_pred = (u_pred ** 2 + v_pred ** 2) ** 0.5
NE_u_50 = abs(u_pred - uuu_snap) / uuu_plot_cor
NE_v_50 = abs(v_pred - vvv_snap) / vvv_plot_cor
NE_mag_50 = abs(u_mag_pred - u_mag) / 0.5
np.savetxt('3NE_mag_50_nonoverlap.csv', NE_mag_50, fmt='%.18f', delimiter=',', newline='\n')


######################################
npz_file = '000040.mat'
with h5py.File(os.path.join(folder_path, npz_file), 'r') as data_temp:
    y_temp = np.array(data_temp['ymesh']).flatten()[:, None]
    x_temp = np.array(data_temp['xmesh']).flatten()[:, None]
    u_temp = np.array(data_temp['u']).flatten()[:, None]
    v_temp = np.array(data_temp['v']).flatten()[:, None]
data_temp = np.hstack((x_temp, y_temp, u_temp, v_temp))
data_temp = data_temp[~np.isnan(data_temp).any(axis=1)]
print(f"处理文件: {npz_file}, 数据形状: {data_temp.shape}")  # 打印数据形状

# 计算 y_f_max 和 yyy_snap
xxx_snap = data_temp[:, 0][:, None]
yyy_snap = data_temp[:, 1][:, None]
uuu_snap = data_temp[:, 2][:, None]
vvv_snap = data_temp[:, 3][:, None]

yyy_snap_max = max(yyy_snap)
yyy_snap = yyy_snap_max - yyy_snap
vvv_snap = -vvv_snap
u_mag = (uuu_snap ** 2 + vvv_snap ** 2) ** 0.5
# 缩放
xxx_snap = xxx_snap / L
yyy_snap = yyy_snap / L

# 计算 ttt_snap
file_number = int(int(re.search(r'\d+', npz_file).group()))  # 从文件名中提取数字
print(file_number)
ttt_snap = 0.005 * file_number * (U / L)
ttt_snap = np.full((len(xxx_snap), 1), ttt_snap)  # 创建相应形状的数组

# Flatten arrays
xxx_snap = np.array(xxx_snap).flatten()[:, None]
yyy_snap = np.array(yyy_snap).flatten()[:, None]


##################################################################################################
idx_fn_time = np.where(fn_auto == file_number)[0]

if len(idx_fn_time) > 0:
    match_mask, n_overlap, n_total = verify_exact_overlap(
        xxx_snap.flatten(), yyy_snap.flatten(), ttt_snap.flatten(),
        np.asarray(x_net_auto).flatten()[idx_fn_time],
        np.asarray(y_net_auto).flatten()[idx_fn_time],
        np.asarray(t_net_auto).flatten()[idx_fn_time]
    )
    non_overlap_mask = ~match_mask
    print(f"t={file_number}: mat total data number={n_total}, overlap={n_overlap}, non overlap={np.sum(non_overlap_mask)}")

    xxx_overlap = xxx_snap[match_mask]
    yyy_overlap = yyy_snap[match_mask]

    xxx_snap = xxx_snap[non_overlap_mask]
    yyy_snap = yyy_snap[non_overlap_mask]
    uuu_snap = uuu_snap[non_overlap_mask]
    vvv_snap = vvv_snap[non_overlap_mask]
    u_mag = u_mag[non_overlap_mask]
    ttt_snap = ttt_snap[non_overlap_mask]
##################################################################################################


# 预测
u_pred, v_pred, p_pred = model.predict(xxx_snap, yyy_snap, ttt_snap)
u_pred = u_pred * U
v_pred = v_pred * U
p_pred = p_pred * (1328.4 * (U ** 2))
u_mag_pred = (u_pred ** 2 + v_pred ** 2) ** 0.5
NE_u_40 = abs(u_pred - uuu_snap) / uuu_plot_cor
NE_v_40 = abs(v_pred - vvv_snap) / vvv_plot_cor
NE_mag_40 = abs(u_mag_pred - u_mag) / 0.5
np.savetxt('3NE_mag_40_nonoverlap.csv', NE_mag_40, fmt='%.18f', delimiter=',', newline='\n')
