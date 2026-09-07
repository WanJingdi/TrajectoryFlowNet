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
from matplotlib.patches import Polygon
import sys
import hashlib

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)

# ==================== 文件路径配置 ====================
SEED = 1234
DATA_PATH = 'all_particle_data_with_pressure_filtered.npy'   # 训练数据路径
B2_NPZ_PATH = 'B.npz'                                        # B矩阵数据路径
B1_NPZ_PATH = 'suanli2B1.npz'                               # B1矩阵数据路径
CP_FILENAME = "shiyanCP.csv"                                 # CP数据文件路径
MODEL_NET1_PATH = "Case2_net1_816.pth"                  # 保存的Net1模型路径
MODEL_NET2_PATH = "Case2_net2_816.pth"                  # 保存的Net2模型路径
HASH_OUTPUT_PATH = "Case2_hash.txt"                    # 哈希值输出文件路径
# ====================================================================

os.environ['CUDA_VISIBLE_DEVICES']='0'
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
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

# 自定义第二个神经网络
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

        # self.net_1.load_state_dict(torch.load("newsuanli2net1pretrain_12.24.pth"))
        # self.net_2.load_state_dict(torch.load("newsuanli2_elbowwithcylindernet2pretrain_small.pth"))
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

        f_u = u_t + u * u_x + v * u_y + p_x - (0.001003 / (998.2 * U * L)) * (u_xx + u_yy)
        f_v = v_t + u * v_x + v * v_y + p_y - (0.001003 / (998.2 * U * L)) * (v_xx + v_yy)

        return f_u, f_v

    def closure(self):
        self.optimizer.zero_grad()
        self.x_pred, self.y_pred, _ = self.net_x(self.x0, self.y0, self.t1, self.t0, self.B1)
        self.u_pred, self.v_pred, self.p_pred = self.net_x_psi_p(self.x0, self.y0, self.t1, self.t0, self.t2, self.B1,
                                                                 self.B2)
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

        total_loss =  100 * loss_x + loss_e + loss_u +  loss_f
        self.iter += 1
        if self.iter % 10 == 0:
            print(
                'It: %d, total_loss: %.5e, loss_x: %.5e, loss_u: %.5e, loss_e: %.5e, loss_f: %.5e' %
                (
                    self.iter,
                    total_loss.item(),
                    loss_x.item(),
                    loss_u.item(),
                    loss_e.item(),
                    loss_f.item(),
                )
            )

        total_loss.backward()
        return total_loss

    def train(self, traindata):
        self.nets.train()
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
            # self.p = labels[:, 4:5].clone().detach().requires_grad_(True)

            self.optimizer.step(closure=self.closure)
        print('End')
        torch.save(self.net_1.state_dict(), MODEL_NET1_PATH)
        torch.save(self.net_2.state_dict(), MODEL_NET2_PATH)

        # ========== 计算并保存所有哈希值至 Case2_hash.txt ==========
        hash_sd_net1 = compute_state_dict_sha256(self.net_1.state_dict())
        hash_sd_net2 = compute_state_dict_sha256(self.net_2.state_dict())

        hash_file_net1 = compute_file_sha256(MODEL_NET1_PATH)
        hash_file_net2 = compute_file_sha256(MODEL_NET2_PATH)

        hash_B1 = compute_array_sha256(B_gauss_1_np)
        hash_B2 = compute_array_sha256(B_gauss_2_np)

        hash_xyt0_train = compute_array_sha256(xyt0_train_np)
        hash_xyuv_train = compute_array_sha256(xyuv_train_np)

        with open(HASH_OUTPUT_PATH, 'w') as f:
            f.write("Case2 Hash Manifest\n")

            f.write("[Fourier Matrices]\n")
            f.write(f"{B1_NPZ_PATH} -> B1 (sha256 of numpy array): {hash_B1}\n")
            f.write(f"{B2_NPZ_PATH} -> B2 (sha256 of numpy array): {hash_B2}\n\n")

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
            f.write(f"python_random: {SEED}\n")
            f.write(f"numpy: {SEED}\n")
            f.write(f"torch_manual: {SEED}\n")
            f.write(f"torch_cuda: {SEED}\n")
            f.write(f"dataloader_generator: {SEED}\n\n")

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


def addbatch(data_train,data_test,batchsize):

    data = TensorDataset(data_train,data_test)
    data_loader = DataLoader(data, batch_size=batchsize, shuffle=True, generator=torch.Generator().manual_seed(SEED))#shuffle是是否打乱数据集，可自行设置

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

B_data = np.load(B2_NPZ_PATH)
B1_data = np.load(B1_NPZ_PATH)
B_gauss_1_np = B1_data['suanli2B1']
B_gauss_2_np = B_data['B2']
layers_1 = [5000 * 2, 40, 40, 40, 40,40, 40, 40, 40, 40, 40, 2]
layers_2 = [500 * 2, 60, 60, 60, 60, 60, 60, 2]
# Load Data


train_data = np.load(DATA_PATH)

#print('从fluent导出的训练数据为：')
# train_data = np.delete(train_data, 4, axis=1)
# train_data = np.delete(train_data, 0, axis=0)
#print(train_data_test)
# index = np.argwhere(train_data[:, 3:4] == 0.500999987 or train_data[:, 3:4] == 0.550999999 or train_data[:, 3:4] == 0.550999999)[:, 0:1].flatten()
# N_p = 500
# idx_p = np.random.choice(index.shape[0], N_p, replace=False)
# index = index[idx_p]

id = train_data[:, 0]
x = train_data[:, 2]
y = train_data[:, 3]
t = train_data[:, 1]
# p = train_data[:, 4:5]
u = train_data[:, 4]
v = train_data[:, 5]

t_start = 24.5
t_end = 25.5
t_step = (t_end-t_start)/0.02



def find_diff_positions(arr):
    diff_positions = []
    diff_positions.append(0)
    for i in range(1, len(arr)):
        if arr[i] - arr[i-1] != 0:
            diff_positions.append(i)
    return diff_positions
index = find_diff_positions(id)
index.append(int(len(id)))
# for i in index:
#     print(id[i])
# x = [i-0.08 for i in x]
# y = [i+0.02 for i in y]
# u_min = min(abs(u))
# v_min = min(abs(v))
# uv_min = float(min(u_min, v_min))


t = [i-t_start for i in t]
# u = [i-uv_min for i in u]
# v = [i-uv_min for i in v]

x = np.array(x).flatten()[:, None]
y = np.array(y).flatten()[:, None]
# p = np.array(p).flatten()[:, None]
u = np.array(u).flatten()[:, None]
v = np.array(v).flatten()[:, None]
t = np.array(t).flatten()[:, None]

x_ab = max(abs(x))
y_ab = max(abs(y))
L = float(max(x_ab, y_ab))
u_ab = max(abs(u))
v_ab = max(abs(v))
U = float(max(u_ab, v_ab))

# U = 1
# L = 0.01
x_train = x / L
y_train = y / L
t_train = t * (U / L)
u_train = u / U
v_train = v / U
# p_train = p / (998.2 * (U ** 2))


k = 0
x00_train = []
y00_train = []
t00_train = []
x0_train = []
y0_train = []
t0_train = []
x_net =[]
y_net =[]
t_net =[]
u_net =[]
v_net =[]
# p_net =[]
# par_num = []
# delta_i = 1400

for i in index[:-1]:
    x0 = x_train[i]
    y0 = y_train[i]
    t0 = t_train[i]
    delta_i = index[k+1] - index[k]
    k = k+1
    for j in range(delta_i):
        x00_train.append(x0)
        y00_train.append(y0)
        t00_train.append(t0)

# k = 0
# for i in index:
index = np.array(index)
N_p = 2000
N_p_test = 200
all_idx = np.arange(index.shape[0]-1)
idx_p = np.random.choice(index.shape[0]-1, N_p, replace=False)
remaining = np.setdiff1d(all_idx, idx_p)


idx_test = np.random.choice(remaining, N_p_test, replace=False)

remaining_idx = np.setdiff1d(np.arange(index.shape[0]-1), idx_p)

leak = list(set(idx_p) & set(idx_test))

if leak:
    print(f"LLeakage detected: {leak}")
    sys.exit(1)


idx_p1 = [i+1 for i in idx_p]
index_N = index[idx_p]
delta_index = index[idx_p1] - index_N
for i in range(int(len(index_N))):
    x0_train.append(x00_train[index_N[i]:index_N[i] + delta_index[i]])
    y0_train.append(y00_train[index_N[i]:index_N[i] + delta_index[i]])
    t0_train.append(t00_train[index_N[i]:index_N[i] + delta_index[i]])
    x_net.append(x_train[index_N[i]:index_N[i]+delta_index[i]])
    y_net.append(y_train[index_N[i]:index_N[i]+delta_index[i]])
    t_net.append(t_train[index_N[i]:index_N[i]+delta_index[i]])
    u_net.append(u_train[index_N[i]:index_N[i]+delta_index[i]])
    v_net.append(v_train[index_N[i]:index_N[i]+delta_index[i]])
    # p_net.append(p_train[index_N[i]:index_N[i]+delta_index[i]])

# x_in = x_train
# y_in = y_train
# t_in = t_train
# u_in = u_train
# v_in = v_train
# p_in = p_train
# x_net.append(x_in)
# y_net.append(y_in)
# t_net.append(t_in)
# u_net.append(u_in)
# v_net.append(v_in)
# p_net.append(p_in)
x0_train = list(flatten(x0_train))
y0_train = list(flatten(y0_train))
t0_train = list(flatten(t0_train))
x_net = list(flatten(x_net))
y_net = list(flatten(y_net))
u_net = list(flatten(u_net))
v_net = list(flatten(v_net))
# p_net = list(flatten(p_net))
t_net = list(flatten(t_net))

x0_train = np.array(x0_train).flatten()[:, None]
y0_train = np.array(y0_train).flatten()[:, None]
t0_train = np.array(t0_train).flatten()[:, None]
x_net = np.array(x_net).flatten()[:, None]
y_net = np.array(y_net).flatten()[:, None]
t_net = np.array(t_net).flatten()[:, None]
u_net = np.array(u_net).flatten()[:, None]
v_net = np.array(v_net).flatten()[:, None]
# p_net = np.array(p_net).flatten()[:, None]








cp_Matrix = pd.read_csv(CP_FILENAME, header=3)
cp = np.array(cp_Matrix)

#print('从fluent导出的训练数据为：')
# train_data = np.delete(train_data, 2, axis=1)
# train_data = np.delete(train_data, 4, axis=1)
# train_data = np.delete(train_data, 0, axis=0)
cp = cp.astype(float)
np.set_printoptions(suppress=True)
#print(train_data_test)
# index = np.argwhere(train_data[:, 3:4] == 0.500999987 or train_data[:, 3:4] == 0.550999999 or train_data[:, 3:4] == 0.550999999)[:, 0:1].flatten()
# N_p = 500
# idx_p = np.random.choice(index.shape[0], N_p, replace=False)
# index = index[idx_p]


x_f_train = cp[:, 0:1]
y_f_train = cp[:, 1:2]
for i in range(10):
    x_f_train = np.vstack([x_f_train,x_f_train])
    y_f_train = np.vstack([y_f_train, y_f_train])

x_f_train = x_f_train / L
y_f_train = y_f_train / L



N_p_t = len(x_net)

# multiple_in = 1
# multiple_out = 2
multiple = 3
N_f = multiple * N_p_t
N_f_t = multiple * N_p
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
idx_cp = np.random.choice(x_f_train.shape[0], N_f, replace=False)
x_f_train = x_f_train[idx_cp]
y_f_train = y_f_train[idx_cp]
t0_f_train = t_min + (t_max - t_min) * lhs(1, N_f)
delta_t_train = [random.uniform(0, 0.02 * (U / L)) for _ in range(N_f)]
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
index_plot = np.cumsum(delta_index)
index_plot = np.append(0, index_plot)
index_plot = index_plot[:-1]
fig = plt.figure(figsize=(6, 3), dpi=300)
ax = fig.add_subplot(111)
plt.tick_params(direction='in')
vertices = [(0, 0), (0, 0.1/L), (0.5/L, 0.1/L), (0.5/L, 0.08/L), (0.34619/L, 0.08/L), (0.3/L, 0)]
poly = Polygon(vertices, facecolor='white', edgecolor='black')
ax.add_patch(poly)
circle = plt.Circle((0.05/L, 0.05/L), 0.01/L, color='black', fill=False)
plt.gca().add_patch(circle)


plot_test_index = np.random.choice(2000, 300, replace=False)

for i in range(int(len(plot_test_index))):

    j=plot_test_index[i]
    # print(j)
    plt.scatter(x_net[index_plot[j]:index_plot[j]+delta_index[j]], y_net[index_plot[j]:index_plot[j]+delta_index[j]],s=0.1, marker="o", color='gray', alpha=1 ,label='trajectory', rasterized=True)
    plt.scatter(x0_train[index_plot[j]:index_plot[j]+delta_index[j]], y0_train[index_plot[j]:index_plot[j]+delta_index[j]], s=0.5, marker="o", c='red', label='Initial position',zorder=10, rasterized=True)

# plt.scatter(x_net, y_net, s=0.1, marker=",", color='gray', alpha=0.2 ,label='trajectory', rasterized=True)
# plt.scatter(x0_train, y0_train, s=0.1, marker=",", c='red', label='Initial position',zorder=5, rasterized=True)

# plt.scatter(x_pred,y_pred,s =1, marker="o",c='#36b5fc')
#plt.scatter(x0_f_train,y0_f_train,s =0.2, marker="x",c='k')
# plt.legend()
ax.set_xlabel('$x$', size=15)
ax.set_ylabel('$y$', size=15)
# ax.set_title('particle test', fontsize = 20)
plt.axis('equal')

ax.set_xlim(0, 1)
ax.set_ylim(0, 0.2)
fig.savefig('2_DNS_all_train_particles'  + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()


t_traindata_plot = t_net / (U / L)
t_traindata_plot = t_traindata_plot + t_start

u_traindata_plot = u_net * U
v_traindata_plot = v_net * U
extrater_traindata_plot = []
for i in range(len(t_net)):
    if t_traindata_plot[i]<25.01 and t_traindata_plot[i]>24.99:
        extrater_traindata_plot.append(i)
u_mag_train_plot = (u_traindata_plot[extrater_traindata_plot] ** 2 + v_traindata_plot[extrater_traindata_plot] ** 2) ** 0.5
index_plot = np.cumsum(delta_index)
index_plot = np.append(0, index_plot)
index_plot = index_plot[:-1]
fig = plt.figure(figsize=(6, 3), dpi=300)
ax = fig.add_subplot(111)
plt.tick_params(direction='in')
vertices = [(0, 0), (0, 0.1/L), (0.5/L, 0.1/L), (0.5/L, 0.08/L), (0.34619/L, 0.08/L), (0.3/L, 0)]
poly = Polygon(vertices, facecolor='white', edgecolor='black')
ax.add_patch(poly)
circle = plt.Circle((0.05/L, 0.05/L), 0.01/L, color='black', fill=False)
plt.gca().add_patch(circle)

U_train = ax.scatter(x_net[extrater_traindata_plot],y_net[extrater_traindata_plot], c=u_mag_train_plot, cmap='rainbow', s=1,  marker=',', alpha=0.9, edgecolors='none',vmin = 0, vmax = 0.3, rasterized=True)


# plt.scatter(x_pred,y_pred,s =1, marker="o",c='#36b5fc')
#plt.scatter(x0_f_train,y0_f_train,s =0.2, marker="x",c='k')
# plt.legend()
ax.set_xlabel('$x$', size=15)
ax.set_ylabel('$y$', size=15)
# ax.set_title('particle test', fontsize = 20)
plt.axis('equal')
fig.colorbar(U_train, ax=ax, fraction=0.03, shrink=0.5)
ax.set_xlim(0, 1)
ax.set_ylim(0, 0.2)
fig.savefig('2_DNS_all_train_velo_mag_25'  + ".svg", bbox_inches='tight', dpi=600, pad_inches=0.1)
plt.show()



####################################################################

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
# fig = plt.figure(figsize=(9, 6), dpi=300)
# ax = fig.add_subplot(111)
#
# plt.scatter(xyt0_train[:,0:1],xyt0_train[:,1:2],s =2, marker="o")
# ax.set_xlabel('$x$', size=20)
# ax.set_ylabel('$y$', size=20)
# ax.tick_params(labelsize=15)
# plt.axis('equal')
# plt.show()
##################################################################


# xyt0_train = torch.tensor(xyt0_train, requires_grad=True).float().to(device)
# xyuv_train = torch.tensor(xyuv_train, requires_grad=True).float().to(device)

# torch.set_default_tensor_type(torch.DoubleTensor)
xyt0_train = torch.tensor(xyt0_train_np).float()
xyuv_train = torch.tensor(xyuv_train_np).float()
B_gauss_1 = torch.tensor(B_gauss_1_np).float()
B_gauss_2 = torch.tensor(B_gauss_2_np).float()
train_data = addbatch(xyt0_train,xyuv_train, 20000)
model = TrajectoryNSNet(B_gauss_1, B_gauss_2)

model.train( train_data)



