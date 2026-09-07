import os
import random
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
import sys
import hashlib

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)


# ==================== 文件路径配置 ====================
SEED1 = 1547
SEED2 = 1234
DATA_PATH = 'train_data.npy'                # 训练数据路径
AUTO_DATA_PATH = 'suanli4_wang_new.npz'                  # 自动化数据路径
B_NPZ_PATH = 'suanli4_B.npz'                              # B矩阵数据路径
CP_DATA_PATH = 'suanli4_CP.npz'                      # CP数据路径
MODEL_NET1_PATH = "Case4_net1.pth"                # 最终保存的Net1模型路径
MODEL_NET2_PATH = "Case4_net2.pth"                # 最终保存的Net2模型路径
HASH_OUTPUT_PATH = "Case4_hash.txt"               # 哈希值输出文件路径
MAX_ITER = 2000                                  # 最大训练迭代次数
# ====================================================================

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
random.seed(SEED1)
np.random.seed(SEED1)
torch.manual_seed(SEED2)
torch.cuda.manual_seed_all(SEED2)
device = torch.device('cuda')


# ============== 哈希函数 =========================
def compute_file_sha256(filepath):
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_array_sha256(arr):
    """计算numpy数组的SHA-256哈希值（基于原始字节）"""
    return hashlib.sha256(arr.tobytes()).hexdigest()


def compute_state_dict_sha256(state_dict):
    """对state_dict中所有张量的原始字节做SHA-256（绕过pickle非确定性）"""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key]
        h.update(key.encode('utf-8'))
        arr = tensor.detach().cpu().contiguous().numpy()
        h.update(arr.tobytes())
    return h.hexdigest()
# ==========================================================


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

            layers_list.append(
                ('activation_%d' % i, self.activation())  # 每一层都加激活函数Tanh
            )

        layers_list.append(
            ('layer_%d' % (self.depth - 1), nn.Linear(layers_2[-2], layers_2[-1]))  # 最后线性输出
        )
        layerDict = OrderedDict(layers_list)  # 用有序字典

        self.layers = nn.Sequential(layerDict)  # 用Sequential容器做一个网络

    def forward(self, x, y, t1, B1):
        xyt = torch.cat([x, y, t1], dim=1)
        FF_xyt = input_mapping(xyt, B1)
        u_v_p = self.layers(FF_xyt)
        return u_v_p


# 将两个神经网络串联起来
class Nets(nn.Module):
    def __init__(self, net1, net2):
        super(Nets, self).__init__()
        self.net1 = net1
        self.net2 = net2

    def forward(self, x0, y0, t1, t0, B1, t2, B2):
        x, y, dt = self.net1(x0, y0, t1, t0, B1)
        psi_p = self.net2(x, y, t2, B2)
        return x, y, dt, psi_p


class TrajectoryNSNet():
    def __init__(self, B1, B2):
        self.layers_1 = layers_1
        self.layers_2 = layers_2
        self.B1 = B1.to(device)
        self.B2 = B2.to(device)
        self.net_1 = Net1(layers_1).to(device)
        self.net_2 = Net2(layers_2).to(device)

        self.lambda_1 = torch.tensor([0.0], requires_grad=True).to(device)
        self.lambda_1 = nn.Parameter(self.lambda_1)
        self.net_2.register_parameter('lambda_1', self.lambda_1)  # 将一个参数添加到模块中
        # self.net_1.load_state_dict(torch.load("suanli4net1pretrain_test.pth"))
        # self.net_2.load_state_dict(torch.load("suanli4net2pretrain_test.pth"))
        # self.lambda_1 = self.lambda_1.requires_grad_(False)
        self.nets = Nets(self.net_1, self.net_2).to(device)

        self.optimizer = torch.optim.LBFGS(
            self.nets.parameters(),
            lr=1.0,
            max_iter=500000,
            max_eval=500000,
            history_size=50,
            tolerance_grad=1e-5,
            tolerance_change=1.0 * np.finfo(float).eps,
            line_search_fn="strong_wolfe"
        )
        self.optimizer_Adam = torch.optim.Adam(self.nets.parameters(), lr=1e-3)
        # self.lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer_Adam, gamma=0.99999996)
        self.iter = 0


    def net_x(self, x0, y0, t1, t0, B1):
        x, y, dt = self.net_1(x0, y0, t1, t0, B1)

        return x, y, dt

    def net_x_psi_p(self, x0, y0, t1, t0, t2, B1, B2):
        x, y, _ = self.net_x(x0, y0, t1, t0, B1)
        psi_p = self.net_2(x, y, t2, B2)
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

        return u, v, p

    def net_E(self, x0, y0, t1, t0, t2, B1, B2):
        x, y, dt = self.net_x(x0, y0, t1, t0, B1)
        u, v, _ = self.net_x_psi_p(x0, y0, t1, t0, t2, B1, B2)
        x_t = torch.autograd.grad(
            x, dt,
            grad_outputs=torch.ones_like(x),
            retain_graph=True,  # 由于后面要求二阶导所以此处应设置为true
            create_graph=True
        )[0]
        y_t = torch.autograd.grad(
            y, dt,
            grad_outputs=torch.ones_like(y),
            retain_graph=True,  # 由于后面要求二阶导所以此处应设置为true
            create_graph=True
        )[0]

        E_x = x_t - u
        E_y = y_t - v

        return E_x, E_y

    def net_f(self, x0, y0, t1, t0, t2, B1, B2):
        lambda_1 = self.lambda_1
        x, y, _ = self.net_x(x0, y0, t1, t0, B1)
        psi_p = self.net_2(x, y, t2, B2)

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

        u_t = torch.autograd.grad(
            u, t2,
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
            v, t2,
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

        self.RE1 = 0.0005  * torch.sigmoid(lambda_1)

        f_u = u_t + u * u_x + v * u_y + p_x - self.RE1 * (u_xx + u_yy)
        f_v = v_t + u * v_x + v * v_y + p_y - self.RE1 * (v_xx + v_yy)


        return f_u, f_v

    def closure(self):
        self.optimizer.zero_grad()
        self.x_pred, self.y_pred, _ = self.net_x(self.x0, self.y0, self.t1, self.t0, self.B1)
        self.u_pred, self.v_pred, self.p_pred = self.net_x_psi_p(self.x0, self.y0, self.t1, self.t0, self.t2,self.B1, self.B2)
        self.E_x_pred, self.E_y_pred = self.net_E(self.x0_f_train, self.y0_f_train, self.t1_f_train, self.t0_f_train,
                                                  self.t2_f_train, self.B1, self.B2)
        self.f_u_pred, self.f_v_pred = self.net_f(self.x0_f_train, self.y0_f_train, self.t1_f_train, self.t0_f_train,
                                                  self.t2_f_train, self.B1, self.B2)
        loss_x = torch.mean((self.x - self.x_pred) ** 2) + \
                 torch.mean((self.y - self.y_pred) ** 2)
        loss_u = torch.mean((self.u - self.u_pred) ** 2) + \
                 torch.mean((self.v - self.v_pred) ** 2)
        loss_e = torch.mean((self.E_x_pred) ** 2) + \
                 torch.mean((self.E_y_pred) ** 2)
        loss_f = torch.mean((self.f_u_pred) ** 2) + \
                 torch.mean((self.f_v_pred) ** 2)

        total_loss =   1 * loss_x +   0.5 * loss_e +  loss_u +   0.0001 * loss_f

        self.iter += 1
        if self.iter % 10 == 0:
            print(
                'It: %d, total_loss: %.5e, loss_x: %.5e, loss_u: %.5e, loss_e: %.5e, loss_f: %.5e, l1: %.6f' %
                (
                    self.iter,
                    total_loss.item(),
                    loss_x.item(),
                    loss_u.item(),
                    loss_e.item(),
                    loss_f.item(),
                    self.RE1
                )
            )
        if self.iter >= MAX_ITER:
            self._stop_training = True
            raise StopIteration(f"Reached MAX_ITER={MAX_ITER}, stopping training.")

        total_loss.backward()
        return total_loss

    def train(self, traindata):
        self.nets.train()
        try:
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
        except StopIteration as e:
            print(f"[INFO] {e}")

        print('End')

        torch.save(self.net_1.state_dict(), MODEL_NET1_PATH)
        torch.save(self.net_2.state_dict(), MODEL_NET2_PATH)

        # ========== 计算并保存所有哈希值至 Case3_hash.txt ==========
        hash_sd_net1 = compute_state_dict_sha256(self.net_1.state_dict())
        hash_sd_net2 = compute_state_dict_sha256(self.net_2.state_dict())

        hash_file_net1 = compute_file_sha256(MODEL_NET1_PATH)
        hash_file_net2 = compute_file_sha256(MODEL_NET2_PATH)

        hash_B1 = compute_array_sha256(B_gauss_1_np)
        hash_B2 = compute_array_sha256(B_gauss_2_np)

        hash_xyt0_train = compute_array_sha256(xyt0_train_np)
        hash_xyuv_train = compute_array_sha256(xyuv_train_np)

        with open(HASH_OUTPUT_PATH, 'w') as f:
            f.write("Case4 Hash Manifest\n")

            f.write("[Fourier Matrices]\n")
            f.write(f"{B_NPZ_PATH} -> B1 (sha256 of numpy array): {hash_B1}\n")
            f.write(f"{B_NPZ_PATH} -> B2 (sha256 of numpy array): {hash_B2}\n\n")

            f.write("[Training Input Data]\n")
            f.write(f"xyt0_train (sha256 of numpy array): {hash_xyt0_train}\n")
            f.write(f"xyuv_train (sha256 of numpy array): {hash_xyuv_train}\n\n")

            f.write("[Model Checkpoints - state_dict tensor bytes SHA-256]\n")
            f.write(f"{MODEL_NET1_PATH} (state_dict): {hash_sd_net1}\n")
            f.write(f"{MODEL_NET2_PATH} (state_dict): {hash_sd_net2}\n\n")

            f.write("[Model Checkpoints - pth file SHA-256]\n")
            f.write(f"{MODEL_NET1_PATH} (file): {hash_file_net1}\n")
            f.write(f"{MODEL_NET2_PATH} (file): {hash_file_net2}\n\n")

            f.write("[Seeds]\n")
            f.write(f"python_random: {SEED1}\n")
            f.write(f"numpy: {SEED1}\n")
            f.write(f"torch_manual: {SEED2}\n")
            f.write(f"torch_cuda: {SEED2}\n")
            f.write(f"dataloader_generator: {SEED2}\n\n")

            f.write("[Network Architecture]\n")
            f.write(f"layers_1: {layers_1}\n")
            f.write(f"layers_2: {layers_2}\n\n")

        print(f"[Hash] All HASH SAVED {HASH_OUTPUT_PATH}")
        print(f"[Hash] {MODEL_NET1_PATH} (state_dict): {hash_sd_net1}")
        print(f"[Hash] {MODEL_NET2_PATH} (state_dict): {hash_sd_net2}")
        print(f"[Hash] B1: {hash_B1}")
        print(f"[Hash] B2: {hash_B2}")
        print(f"[Hash] xyt0_train: {hash_xyt0_train}")
        print(f"[Hash] xyuv_train: {hash_xyuv_train}")
        # ===========================================================




        print('End')



        # torch.save(self.net_1.state_dict(), "suanli4net1nopretrain_all_aug_final.pth")
        # torch.save(self.net_2.state_dict(), "suanli4net2nopretrain_all_aug_final.pth")


def addbatch(data_train,data_test,batchsize):

    data = TensorDataset(data_train,data_test)
    data_loader = DataLoader(data, batch_size=batchsize, shuffle=True, generator=torch.Generator().manual_seed(SEED2))#shuffle是是否打乱数据集，可自行设置

    return data_loader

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

data_train = np.load(DATA_PATH)

x0_train = data_train[:,0][:, None]
y0_train = data_train[:,1][:, None]
t0_train = data_train[:,2][:, None]
x_net = data_train[:,3][:, None]
y_net = data_train[:,4][:, None]
t_net = data_train[:,5][:, None]
u_net = data_train[:,6][:, None]
v_net = data_train[:,7][:, None]

fig = plt.figure(figsize=(6, 6), dpi=300)
ax = fig.add_subplot(111)
plt.scatter(x0_train, y0_train)
plt.axis('equal')

plt.show()

########################################
data_auto = np.load(AUTO_DATA_PATH)

# 访问保存的数组
x_auto = data_auto['x']
y_auto = data_auto['y']
t_auto = data_auto['t']
u_auto = data_auto['u']
v_auto = data_auto['v']
y_auto_max = max(y_auto)
x_auto = [i+0.0469760 for i in x_auto]
y_auto = [i+0.0118951 for i in y_auto]
x_auto = np.array(x_auto).flatten()[:, None]
y_auto = np.array(y_auto).flatten()[:, None]
t_auto = np.array(t_auto).flatten()[:, None]
u_auto = np.array(u_auto).flatten()[:, None]
v_auto = np.array(v_auto).flatten()[:, None]

L = 0.0720799771312063
U = 0.9368397326288259



# U = 1
# L = 0.01
x_train_auto = x_auto / L
y_train_auto = y_auto / L
t_train_auto = t_auto * (U / L)
u_train_auto = u_auto / U
v_train_auto = v_auto / U
# p_train = p / (1 * (U ** 2))
# extrater = []
# for i in range(len(x_train_auto)):
#     if t_train_auto[i]>0.04:
#         extrater.append(i)
#
# x_train_auto0 = np.delete(x_train_auto, extrater, axis=0)
# y_train_auto0 = np.delete(y_train_auto, extrater, axis=0)
# t_train_auto0 = np.delete(t_train_auto, extrater, axis=0)
# u_train_auto0 = np.delete(u_train_auto, extrater, axis=0)
# v_train_auto0 = np.delete(v_train_auto, extrater, axis=0)
#
# extrater = []
# for i in range(len(x_train_auto)):
#     if t_train_auto[i]<0.04:
#         extrater.append(i)
#
# x_train_auto = np.delete(x_train_auto, extrater, axis=0)
# y_train_auto = np.delete(y_train_auto, extrater, axis=0)
# t_train_auto = np.delete(t_train_auto, extrater, axis=0)
# u_train_auto = np.delete(u_train_auto, extrater, axis=0)
# v_train_auto = np.delete(v_train_auto, extrater, axis=0)
#
# idx_auto0 = np.random.choice(x_train_auto0.shape[0], int(0.35 * len(x_net)), replace=False)
# x0_net_auto0 = x_train_auto0[idx_auto0]
# y0_net_auto0 = y_train_auto0[idx_auto0]
# t0_net_auto0 = t_train_auto0[idx_auto0]
# x_net_auto0 = x_train_auto0[idx_auto0]
# y_net_auto0 = y_train_auto0[idx_auto0]
# t_net_auto0 = t_train_auto0[idx_auto0]
# u_net_auto0 = u_train_auto0[idx_auto0]
# v_net_auto0 = v_train_auto0[idx_auto0]
#
#
#
# idx_auto = np.random.choice(x_train_auto.shape[0], int(1 * len(x_net)), replace=False)
# x0_net_auto = x_train_auto[idx_auto]
# y0_net_auto = y_train_auto[idx_auto]
# t0_net_auto = t_train_auto[idx_auto]
# x_net_auto = x_train_auto[idx_auto]
# y_net_auto = y_train_auto[idx_auto]
# t_net_auto = t_train_auto[idx_auto]
# u_net_auto = u_train_auto[idx_auto]
# v_net_auto = v_train_auto[idx_auto]

idx_auto = np.random.choice(x_train_auto.shape[0], int(3 * len(x_net)), replace=False)
x0_net_auto = x_train_auto[idx_auto]
y0_net_auto = y_train_auto[idx_auto]
t0_net_auto = t_train_auto[idx_auto]
x_net_auto = x_train_auto[idx_auto]
y_net_auto = y_train_auto[idx_auto]
t_net_auto = t_train_auto[idx_auto]
u_net_auto = u_train_auto[idx_auto]
v_net_auto = v_train_auto[idx_auto]

# xxx_neet = x_net
# yyy_neet = y_net


# x0_train = np.vstack((x0_train,x0_net_auto))
# y0_train = np.vstack((y0_train,y0_net_auto))
# t0_train = np.vstack((t0_train,t0_net_auto))
# x_net = np.vstack((x_net,x_net_auto))
# y_net = np.vstack((y_net,y_net_auto))
# t_net = np.vstack((t_net,t_net_auto))
# u_net = np.vstack((u_net,u_net_auto))
# v_net = np.vstack((v_net,v_net_auto))


###########轨迹切片数据增强############################
def trajectory_augmentation(x0_train, y0_train, t0_train,
                            x_net, y_net, t_net,
                            u_net, v_net,
                            min_time_steps_list=[2],
                            verify_plot=True):
    x0_train = np.array(x0_train).flatten()
    y0_train = np.array(y0_train).flatten()
    t0_train = np.array(t0_train).flatten()
    x_net = np.array(x_net).flatten()
    y_net = np.array(y_net).flatten()
    t_net = np.array(t_net).flatten()
    u_net = np.array(u_net).flatten()
    v_net = np.array(v_net).flatten()

    n_samples = len(t_net)
    assert len(x_net) == n_samples

    precision = 1e-6
    t_idx = np.round(t0_train / precision).astype(np.int64)
    x_idx = np.round(x0_train / precision).astype(np.int64)
    y_idx = np.round(y0_train / precision).astype(np.int64)
    particle_keys = t_idx * 1_000_000_000_000 + x_idx * 1_000_000 + y_idx

    change_mask = np.diff(particle_keys) != 0
    trajectory_starts = np.concatenate([[0], np.where(change_mask)[0] + 1])
    trajectory_ends = np.concatenate([trajectory_starts[1:], [n_samples]])
    print(f" {len(trajectory_starts)} trajectories dectected")

    new_x0, new_y0, new_t0 = [], [], []
    new_x, new_y, new_t = [], [], []
    new_u, new_v = [], []
    step_to_traj_id = []
    step_to_slice_len = []  # ✅ 仅多这一个列表

    for traj_id, (start_idx, end_idx) in enumerate(zip(trajectory_starts, trajectory_ends)):
        traj_len = end_idx - start_idx
        tx = x_net[start_idx:end_idx]
        ty = y_net[start_idx:end_idx]
        tt = t_net[start_idx:end_idx]
        tu = u_net[start_idx:end_idx]
        tv = v_net[start_idx:end_idx]

        for slice_len in min_time_steps_list:
            if traj_len < slice_len:
                continue
            num_slices = traj_len - slice_len + 1
            for s in range(num_slices):
                e = s + slice_len
                sx0, sy0, st0 = tx[s], ty[s], tt[s]
                for k in range(s, e):
                    new_x0.append(sx0); new_y0.append(sy0); new_t0.append(st0)
                    new_x.append(tx[k]); new_y.append(ty[k]); new_t.append(tt[k])
                    new_u.append(tu[k]); new_v.append(tv[k])
                    step_to_traj_id.append(traj_id)
                    step_to_slice_len.append(slice_len)  # ✅ 仅多这一行

    result = tuple(
        np.array(arr).flatten()[:, None]
        for arr in [new_x0, new_y0, new_t0, new_x, new_y, new_t, new_u, new_v]
    )
    print(f"Data points after augmentation: {result[0].shape[0]}")

    if verify_plot and len(new_x) > 0:
        _verify_all_slices_in_one_plot(result, step_to_traj_id, step_to_slice_len)

    return result


def _verify_all_slices_in_one_plot(aug_data, step_to_traj_id, step_to_slice_len):
    aug_x = aug_data[3].flatten()
    aug_y = aug_data[4].flatten()
    step_to_traj_id = np.array(step_to_traj_id)
    step_to_slice_len = np.array(step_to_slice_len)

    unique_ids = np.unique(step_to_traj_id)
    n_trajs = len(unique_ids)
    print(f" plot: Total {n_trajs} trajectories")

    cmap = plt.colormaps['rainbow']
    colors = {tid: cmap(i / max(n_trajs - 1, 1)) for i, tid in enumerate(unique_ids)}

    fig, ax = plt.subplots(figsize=(14, 14))

    # ✅ 按 (traj_id, slice_len) 联合分组 → 每组就是一个完整切片
    # 同 traj_id 同色叠加，切片之间天然断开
    for tid in unique_ids:
        tid_mask = step_to_traj_id == tid
        slens = step_to_slice_len[tid_mask]
        px = aug_x[tid_mask]
        py = aug_y[tid_mask]
        color = colors[tid]

        for sl in np.unique(slens):
            seg_mask = slens == sl
            ax.plot(px[seg_mask], py[seg_mask], '-', color=color, linewidth=2.0, alpha=0.5, rasterized=True)
            ax.scatter(px, py, c=[colors[tid]] * len(px), s=5, edgecolors='none', alpha=0.5, rasterized=True)

    ax.set_xlabel('X', fontsize=14)
    ax.set_ylabel('Y', fontsize=14)
    ax.set_title(f'Augmented Slices ({n_trajs} trajectories)\nSame color = same particle | Each segment = one slice',
                 fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='datalim')
    plt.tight_layout()
    plt.savefig('Case4_trajectory_slice_verification_all.svg', dpi=150, bbox_inches='tight')
    plt.show()
    print("pic saved")


# ==================== 使用示例 ====================
print("Original data shape:")
print(f"x0_train: {x0_train.shape}, x_net: {x_net.shape}")

(x0_train_aug, y0_train_aug, t0_train_aug,
 x_net_aug, y_net_aug, t_net_aug,
 u_net_aug, v_net_aug) = trajectory_augmentation(
    x0_train, y0_train, t0_train,
    x_net, y_net, t_net,
    u_net, v_net,
    min_time_steps_list=[2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50],
    verify_plot=True
)


idx_aug = np.random.choice(x0_train_aug.shape[0], 18000, replace=False)
x0_train_aug = x0_train_aug[idx_aug]
y0_train_aug = y0_train_aug[idx_aug]
t0_train_aug = t0_train_aug[idx_aug]
x_net_aug = x_net_aug[idx_aug]
y_net_aug = y_net_aug[idx_aug]
t_net_aug = t_net_aug[idx_aug]
u_net_aug = u_net_aug[idx_aug]
v_net_aug = v_net_aug[idx_aug]

print("data shape after augmentation:")
print(f"x0_train: {x0_train_aug.shape}")
print(f"x_net: {x_net_aug.shape}")
print(f"Verify: x0_train lines == x_net lines: {x0_train_aug.shape[0] == x_net_aug.shape[0]}")


x0_train =  np.vstack((x0_train,x0_train_aug))
y0_train =  np.vstack((y0_train,y0_train_aug))
t0_train =  np.vstack((t0_train,t0_train_aug))
x_net =  np.vstack((x_net,x_net_aug))
y_net =  np.vstack((y_net,y_net_aug))
t_net =  np.vstack((t_net,t_net_aug))
u_net =  np.vstack((u_net,u_net_aug))
v_net =  np.vstack((v_net,v_net_aug))

x0_train = np.vstack((x0_train,x0_net_auto))
y0_train = np.vstack((y0_train,y0_net_auto))
t0_train = np.vstack((t0_train,t0_net_auto))
x_net = np.vstack((x_net,x_net_auto))
y_net = np.vstack((y_net,y_net_auto))
t_net = np.vstack((t_net,t_net_auto))
u_net = np.vstack((u_net,u_net_auto))
v_net = np.vstack((v_net,v_net_auto))


# B_gauss_1 = np.random.randn(500, 4)
# B_gauss_1 = B_gauss_1 * 1
# B_gauss_2 = np.random.randn(500, 3)
# B_gauss_2 = B_gauss_2 * 1
# np.savez('B.npz',B1 = B_gauss_1, B2 = B_gauss_2)

B_data = np.load(B_NPZ_PATH)
B_gauss_1_np = B_data['B1']
B_gauss_2_np = B_data['B2']

layers_1 = [1000 * 2, 40, 40, 40, 40, 2]
layers_2 = [1000 * 2, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 2]


N_p = len(x_net)

# multiple_in = 1
# multiple_out = 2
multiple = 1
N_f = multiple * N_p

data = np.load(CP_DATA_PATH)
x_f = data['x']
y_f = data['y']

y_f_max = max(y_f)
y_f = y_f_max-y_f

x_f = 0.05 * 0.001 * x_f
y_f = 0.05 * 0.001 * y_f

x_f = x_f / L
y_f = y_f / L
x_f_train = np.hstack([x_f,x_f,x_f])
y_f_train = np.hstack([y_f,y_f,y_f])


# N_p = len(x0_train)
N_p_t = len(x0_train)
# multiple_in = 1
# multiple_out = 2
multiple = 1
# N_f = multiple * N_p
N_f = multiple * N_p_t
# N_f_t = multiple * N_p
# N_f_in = multiple_in * N_p
# x_in_min = x_train.min(0)
# x_in_max = x_train.max(0)
# y_in_min = y_train.min(0)
# y_in_max = 0.15 / L
t_min = t_net.min(0)
t_max = t_net.max(0)


idx_cp = np.random.choice(x_f_train.shape[0], N_f, replace=False)
x_f_train = x_f_train[idx_cp]
y_f_train = y_f_train[idx_cp]
t0_f_train = t_min + (t_max - t_min) * lhs(1, N_f)
delta_t_train = [random.uniform(0, 0.005) for _ in range(N_f)]
delta_t_train  = np.array(delta_t_train).flatten()[:,None]
t0_f_train = np.array(t0_f_train).flatten()[:,None]
x0_f_train = np.array(x_f_train).flatten()[:,None]
y0_f_train = np.array(y_f_train).flatten()[:,None]
t_f_train = t0_f_train + delta_t_train


# t_f_train = []
# t0_f_train = t_net.flatten().tolist()
#
# for i in range(2000):
#     t_f_train.append(t0_f_train[:delta_i])
# t_f_train = np.array(t_f_train).flatten()[:, None]

len_data = int(x0_train.shape[0])
x0_f_train_batch = x0_f_train[:len_data,:]
y0_f_train_batch = y0_f_train[:len_data,:]
t0_f_train_batch = t0_f_train[:len_data,:]
t_f_train_batch = t_f_train[:len_data,:]
for i in range(multiple - 1):
    j = i + 1
    x0_f_train_batch = np.hstack((x0_f_train_batch, x0_f_train[j * len_data:(j + 1) * len_data, :]))
    y0_f_train_batch = np.hstack((y0_f_train_batch, y0_f_train[j * len_data:(j + 1) * len_data, :]))
    t0_f_train_batch = np.hstack((t0_f_train_batch, t0_f_train[j * len_data:(j + 1) * len_data, :]))
    t_f_train_batch = np.hstack((t_f_train_batch, t_f_train[j * len_data:(j + 1) * len_data, :]))


xyt0_train_np = np.hstack([x0_train, y0_train, t_net, t0_train, x0_f_train_batch, y0_f_train_batch, t0_f_train_batch, t_f_train_batch])
xyuv_train_np = np.hstack([x_net, y_net, u_net, v_net])
#xyt0_star = np.hstack([x0_star, y0_star, t_star])
xyuv_test = np.hstack([xyt0_train_np,xyuv_train_np])



####################training data plot#############################


t_traindata_plot = t_net / (U / L)
t_traindata_plot = t_traindata_plot

u_traindata_plot = u_net * U
v_traindata_plot = v_net * U
extrater_traindata_plot = []
for i in range(len(t_net)):
    if t_traindata_plot[i]<0.051 and t_traindata_plot[i]>0.049:
        extrater_traindata_plot.append(i)
u_mag_train_plot = (u_traindata_plot[extrater_traindata_plot] ** 2 + v_traindata_plot[extrater_traindata_plot] ** 2) ** 0.5
fig = plt.figure(figsize=(6, 6), dpi=300)
ax = fig.add_subplot(111)


U_train = ax.scatter(x_net[extrater_traindata_plot],y_net[extrater_traindata_plot], c=u_mag_train_plot, cmap='rainbow', s=15, marker='s', alpha=0.9, edgecolors='none', vmax= 0.5, vmin=0, rasterized=True)


# plt.scatter(x_pred,y_pred,s =1, marker="o",c='#36b5fc')
#plt.scatter(x0_f_train,y0_f_train,s =0.2, marker="x",c='k')
# plt.legend()
ax.set_xlabel('$x$', size=15)
ax.set_ylabel('$y$', size=15)
# ax.set_title('particle test', fontsize = 20)
plt.axis('equal')
fig.colorbar(U_train, ax=ax, fraction=0.03, shrink=0.5)
plt.xlim([0, 1])  # 设置x轴范围为0到10
plt.ylim([0, 1])
fig.savefig('4_all_train_velo_mag_0.05'  + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()


t_traindata_plot = t_net / (U / L)
t_traindata_plot = t_traindata_plot

u_traindata_plot = u_net * U
v_traindata_plot = v_net * U
extrater_traindata_plot = []
for i in range(len(t_net)):
    if t_traindata_plot[i]<0.601 and t_traindata_plot[i]>0.599:
        extrater_traindata_plot.append(i)
u_mag_train_plot = (u_traindata_plot[extrater_traindata_plot] ** 2 + v_traindata_plot[extrater_traindata_plot] ** 2) ** 0.5
fig = plt.figure(figsize=(6, 6), dpi=300)
ax = fig.add_subplot(111)


U_train = ax.scatter(x_net[extrater_traindata_plot],y_net[extrater_traindata_plot], c=u_mag_train_plot, cmap='rainbow', s=15, marker='s', alpha=0.9, edgecolors='none', vmax= 0.5, vmin=0, rasterized=True)


# plt.scatter(x_pred,y_pred,s =1, marker="o",c='#36b5fc')
#plt.scatter(x0_f_train,y0_f_train,s =0.2, marker="x",c='k')
# plt.legend()
ax.set_xlabel('$x$', size=15)
ax.set_ylabel('$y$', size=15)
# ax.set_title('particle test', fontsize = 20)
plt.axis('equal')
fig.colorbar(U_train, ax=ax, fraction=0.03, shrink=0.5)
plt.xlim([0, 1])  # 设置x轴范围为0到10
plt.ylim([0, 1])
fig.savefig('4_all_train_velo_mag_0.6'  + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()

t_traindata_plot = t_net / (U / L)
t_traindata_plot = t_traindata_plot

u_traindata_plot = u_net * U
v_traindata_plot = v_net * U
extrater_traindata_plot = []
for i in range(len(t_net)):
    if t_traindata_plot[i]<0.101 and t_traindata_plot[i]>0.099:
        extrater_traindata_plot.append(i)
u_mag_train_plot = (u_traindata_plot[extrater_traindata_plot] ** 2 + v_traindata_plot[extrater_traindata_plot] ** 2) ** 0.5
fig = plt.figure(figsize=(6, 6), dpi=300)
ax = fig.add_subplot(111)


U_train = ax.scatter(x_net[extrater_traindata_plot],y_net[extrater_traindata_plot], c=u_mag_train_plot, cmap='rainbow', s=15, marker='s', alpha=0.9, edgecolors='none', vmax= 0.5, vmin=0, rasterized=True)


# plt.scatter(x_pred,y_pred,s =1, marker="o",c='#36b5fc')
#plt.scatter(x0_f_train,y0_f_train,s =0.2, marker="x",c='k')
# plt.legend()
ax.set_xlabel('$x$', size=15)
ax.set_ylabel('$y$', size=15)
# ax.set_title('particle test', fontsize = 20)
plt.axis('equal')
fig.colorbar(U_train, ax=ax, fraction=0.03, shrink=0.5)
plt.xlim([0, 1])  # 设置x轴范围为0到10
plt.ylim([0, 1])
fig.savefig('4_all_train_velo_mag_0.10'  + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()



t_traindata_plot = t_net / (U / L)
t_traindata_plot = t_traindata_plot

u_traindata_plot = u_net * U
v_traindata_plot = v_net * U
extrater_traindata_plot = []
for i in range(len(t_net)):
    if t_traindata_plot[i]<0.301 and t_traindata_plot[i]>0.299:
        extrater_traindata_plot.append(i)
u_mag_train_plot = (u_traindata_plot[extrater_traindata_plot] ** 2 + v_traindata_plot[extrater_traindata_plot] ** 2) ** 0.5
fig = plt.figure(figsize=(6, 6), dpi=300)
ax = fig.add_subplot(111)


U_train = ax.scatter(x_net[extrater_traindata_plot],y_net[extrater_traindata_plot], c=u_mag_train_plot, cmap='rainbow', s=15, marker='s', alpha=0.9, edgecolors='none', vmax= 0.5, vmin=0, rasterized=True)


# plt.scatter(x_pred,y_pred,s =1, marker="o",c='#36b5fc')
#plt.scatter(x0_f_train,y0_f_train,s =0.2, marker="x",c='k')
# plt.legend()
ax.set_xlabel('$x$', size=15)
ax.set_ylabel('$y$', size=15)
# ax.set_title('particle test', fontsize = 20)
plt.axis('equal')
fig.colorbar(U_train, ax=ax, fraction=0.03, shrink=0.5)
plt.xlim([0, 1])  # 设置x轴范围为0到10
plt.ylim([0, 1])
fig.savefig('4_all_train_velo_mag_0.30'  + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()


t_traindata_plot = t_net / (U / L)
t_traindata_plot = t_traindata_plot

u_traindata_plot = u_net * U
v_traindata_plot = v_net * U
extrater_traindata_plot = []
for i in range(len(t_net)):
    if t_traindata_plot[i]<0.501 and t_traindata_plot[i]>0.499:
        extrater_traindata_plot.append(i)
u_mag_train_plot = (u_traindata_plot[extrater_traindata_plot] ** 2 + v_traindata_plot[extrater_traindata_plot] ** 2) ** 0.5
fig = plt.figure(figsize=(6, 6), dpi=300)
ax = fig.add_subplot(111)


U_train = ax.scatter(x_net[extrater_traindata_plot],y_net[extrater_traindata_plot], c=u_mag_train_plot, cmap='rainbow', s=15, marker='s', alpha=0.9, edgecolors='none', vmax= 0.5, vmin=0, rasterized=True)


# plt.scatter(x_pred,y_pred,s =1, marker="o",c='#36b5fc')
#plt.scatter(x0_f_train,y0_f_train,s =0.2, marker="x",c='k')
# plt.legend()
ax.set_xlabel('$x$', size=15)
ax.set_ylabel('$y$', size=15)
# ax.set_title('particle test', fontsize = 20)
plt.axis('equal')
fig.colorbar(U_train, ax=ax, fraction=0.03, shrink=0.5)
plt.xlim([0, 1])  # 设置x轴范围为0到10
plt.ylim([0, 1])
fig.savefig('4_all_train_velo_mag_0.5'  + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()

t_traindata_plot = t_net / (U / L)
t_traindata_plot = t_traindata_plot

u_traindata_plot = u_net * U
v_traindata_plot = v_net * U
extrater_traindata_plot = []
for i in range(len(t_net)):
    if t_traindata_plot[i]<0.951 and t_traindata_plot[i]>0.949:
        extrater_traindata_plot.append(i)
u_mag_train_plot = (u_traindata_plot[extrater_traindata_plot] ** 2 + v_traindata_plot[extrater_traindata_plot] ** 2) ** 0.5
fig = plt.figure(figsize=(6, 6), dpi=300)
ax = fig.add_subplot(111)


U_train = ax.scatter(x_net[extrater_traindata_plot],y_net[extrater_traindata_plot], c=u_mag_train_plot, cmap='rainbow', s=15, marker='s', alpha=0.9, edgecolors='none', vmax= 0.5, vmin=0, rasterized=True)


# plt.scatter(x_pred,y_pred,s =1, marker="o",c='#36b5fc')
#plt.scatter(x0_f_train,y0_f_train,s =0.2, marker="x",c='k')
# plt.legend()
ax.set_xlabel('$x$', size=15)
ax.set_ylabel('$y$', size=15)
# ax.set_title('particle test', fontsize = 20)
plt.axis('equal')
fig.colorbar(U_train, ax=ax, fraction=0.03, shrink=0.5)
plt.xlim([0, 1])  # 设置x轴范围为0到10
plt.ylim([0, 1])
fig.savefig('4_all_train_velo_mag_0.95'  + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()
####################################################################





# xyt0_train = xyt0_train[:32000,:]
# xyuv_train = xyuv_train[:32000,:]
#jiangcaiyang
# M = []

# for i in range(int(len(x_net))):
#     if i % 100 != 0:
#         M.append(i)
#
# xyt0_train = np.delete(xyt0_train, M, axis=0)
# xyuv_train = np.delete(xyuv_train, M, axis=0)

# N_u = 50000
# idx = np.random.choice(xyt0_train.shape[0], N_u, replace=False)
# xyt0_train = xyt0_train[idx, :]
# xyuv_train = xyuv_train[idx, :]
#
fig = plt.figure(figsize=(9, 6), dpi=300)
ax = fig.add_subplot(111)

plt.scatter(x0_train,y0_train, c = t0_train / (U / L),s =2, marker="o")
ax.set_xlabel('$x$', size=20)
ax.set_ylabel('$y$', size=20)
ax.tick_params(labelsize=15)
plt.colorbar()
plt.axis('equal')
plt.show()


##################################################################


xyt0_train = torch.tensor(xyt0_train_np).float()
xyuv_train = torch.tensor(xyuv_train_np).float()
B_gauss_1 = torch.tensor(B_gauss_1_np).float()
B_gauss_2 = torch.tensor(B_gauss_2_np).float()
train_data = addbatch(xyt0_train,xyuv_train, 3500000000)
model = TrajectoryNSNet(B_gauss_1, B_gauss_2)
model.train( train_data)


