import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset
import sys
import os
import math


class Gamma(nn.Module):
    def __init__(self, params, input_dim, output_dim, device="cpu", final_layer=False):
        super().__init__()
        self.conv1 = nn.Conv2d(input_dim, params["gamma_feature_dim"] * 2, (1, 1)).to(device)
        self.conv2 = nn.Conv2d(params["gamma_feature_dim"] * 2, output_dim, (1, 1)).to(device)
        self.ex = (torch.ones((params["num_users"], params["num_users"])) -
                   torch.eye(params["num_users"])).to(device)
        self.n_cat1 = params["num_users"] - 1
        self.feature_dim = params["gamma_feature_dim"]
        self.num_users = params["num_users"]
        self.final_layer = final_layer

    def forward(self, gamma_input):
        # Input format: (data sample, feature, user, AP)
        def postprocess_layer(conv_output):
            features_c0 = conv_output[:, : self.feature_dim, :, :]
            features_c1 = self.ex[: num_users, : num_users] @ conv_output[:, self.feature_dim: (self.feature_dim * 2), :, :] / self.n_cat1
            return torch.cat((features_c0, features_c1), 1)

        num_users = gamma_input.shape[2]
        r = F.relu(self.conv1(gamma_input))
        r = postprocess_layer(r)
        r = self.conv2(r)
        if not self.final_layer:
            r = postprocess_layer(F.relu(r))
        return r


class Phi(nn.Module):
    def __init__(self, params, input_dim, output_dim, device="cpu"):
        super().__init__()
        self.conv1 = nn.Conv2d(input_dim, params["phi_feature_dim"] * 2, (1, 1)).to(device)
        self.conv2 = nn.Conv2d(params["phi_feature_dim"] * 2, output_dim, (1, 1)).to(device)
        self.ex = (torch.ones((params["num_users"], params["num_users"])) -
                   torch.eye(params["num_users"])).to(device)
        self.n_cat1 = params["num_users"] - 1
        self.feature_dim = params["phi_feature_dim"]
        self.num_users = params["num_users"]

    def forward(self, phi_input):
        def postprocess_layer(conv_output):
            features_c0 = conv_output[:, : self.feature_dim, :, :]
            features_c1 = self.ex[: num_users, : num_users] @ conv_output[:, self.feature_dim: (self.feature_dim * 2), :, :] / self.n_cat1
            return torch.cat((features_c0, features_c1), 1)

        num_users = phi_input.shape[2]
        r = F.relu(self.conv1(phi_input))
        r = postprocess_layer(r)
        r = self.conv2(r)
        r = postprocess_layer(r)
        r = torch.sigmoid(r)
        return r


class GNN(nn.Module):
    def __init__(self, params, device="cpu"):
        super().__init__()
        self.params = params
        self.device = device
        phi_output_dim = params["message_bits"]
        gamma_output_dim = params["gamma_feature_dim"] * 2
        if params["reduced_msg_input"]:
            phi_input_dim = gamma_output_dim * 1 + params["input_feature_dim"]
            phi_input_dim_init = params["input_feature_dim"] * 2
        else:
            phi_input_dim = gamma_output_dim * 2 + params["input_feature_dim"]
            phi_input_dim_init = 3 * params["input_feature_dim"]
        gamma_input_dim_init = params["input_feature_dim"] + phi_output_dim
        gamma_input_dim = gamma_output_dim + phi_output_dim

        self.phi1 = Phi(params, phi_input_dim_init, phi_output_dim, device)
        self.phi2 = Phi(params, phi_input_dim, phi_output_dim, device)
        self.phi3 = Phi(params, phi_input_dim, phi_output_dim, device)
        self.phi4 = Phi(params, phi_input_dim, phi_output_dim, device)
        self.phi5 = Phi(params, phi_input_dim, phi_output_dim, device)
        # self.phi6 = Phi(params, phi_input_dim, phi_output_dim, device)
        # self.phi7 = Phi(params, phi_input_dim, phi_output_dim, device)

        self.gamma1 = Gamma(params, gamma_input_dim_init, gamma_output_dim, device)
        self.gamma2 = Gamma(params, gamma_input_dim, gamma_output_dim, device)
        self.gamma3 = Gamma(params, gamma_input_dim, gamma_output_dim, device)
        self.gamma4 = Gamma(params, gamma_input_dim, gamma_output_dim, device)
        self.gamma5 = Gamma(params, gamma_input_dim, 1, device, final_layer=True)
        # self.gamma6 = Gamma(params, gamma_input_dim, gamma_output_dim, device)
        # self.gamma7 = Gamma(params, gamma_input_dim, 1, device, final_layer=True)

        # Make ex trainable to optimize the message passing
        # self.ex = (0.5 * (torch.ones((params["num_aps"], params["num_aps"])) -
        #                   torch.eye(params["num_aps"]))).requires_grad_().to(device)
        self.alpha = nn.Parameter(torch.tensor(1e3)).requires_grad_()
        self.distances = generate_distance_matrix(params["ap_pos"], device)
        # self.ex = generate_sparse_msg_passing_network(params["ap_pos"], 500, device)
        # self.norm_factor = self.ex.sum(dim=1)[None, None, None, :]

    def forward(self, channel_gains, beta):
        def process_edge(edge_features, node_features, phi):
            phi_input = torch.cat([edge_features, node_features], dim=1)
            phi_output = phi(phi_input)
            discreteness_penalty = calc_discreteness_penalty(phi_output, False).mean(dim=[1, 2])
            return phi_output, discreteness_penalty

        def process_node(msgs, node_features, gamma, ex, norm_factor):
            agg_msgs = msgs @ ex / norm_factor
            gamma_input = torch.cat([node_features, agg_msgs], dim=1)
            gamma_output = gamma(gamma_input)
            return gamma_output

        ex = 1 - torch.sigmoid(self.distances / beta - 6)
        if self.params["beta_known"]:
            ex = torch.round(ex)
        norm_factor = ex.sum(dim=1)[None, None, None, :]

        msgs, penalty = process_edge(channel_gains, channel_gains, self.phi1)
        r = process_node(msgs, channel_gains, self.gamma1, ex, norm_factor)

        msgs, penalty = process_edge(channel_gains, r, self.phi2)
        r = process_node(msgs, r, self.gamma2, ex, norm_factor)

        msgs, penalty = process_edge(channel_gains, r, self.phi3)
        r = process_node(msgs, r, self.gamma3, ex, norm_factor)

        msgs, penalty = process_edge(channel_gains, r, self.phi4)
        r = process_node(msgs, r, self.gamma4, ex, norm_factor)

        msgs, penalty = process_edge(channel_gains, r, self.phi5)
        r = process_node(msgs, r, self.gamma5, ex, norm_factor)

        # For numerical stability, otherwise r would increase to infinity
        r = torch.tanh(r) * 10

        return r


class GNNRecursive(nn.Module):
    def __init__(self, params, device):
        super().__init__()
        self.gnn = GNN(params, device)
        self.softplus = nn.Softplus()
        self.device = device

    def forward(self, gnn_input, beta):
        deficiency = torch.ones_like(gnn_input)[:, :1, :, :1] * self.gnn.params["min_conns_ue"]
        support_list = list()
        total_assignment = torch.zeros_like(gnn_input)[:, :1, :, :]
        assignment = torch.zeros_like(gnn_input)[:, :1, :, :]

        for _ in range(self.gnn.params["max_conns_ap"]):
            gnn_input_with_deficiency = torch.cat((gnn_input,
                                                   assignment / 2,
                                                   deficiency.repeat(1, 1, 1, self.gnn.params["num_aps"]) / 2), dim=1)
            a = self.gnn(gnn_input_with_deficiency, beta)
            # a = 50 * torch.tanh(2 * torch.tanh(a))
            p = a
            assignment = torch.nn.functional.softmax(p, dim=-2)
            old_total_assignment = total_assignment
            total_assignment = torch.max(assignment, old_total_assignment)
            diff_assignment = total_assignment - old_total_assignment
            deficiency -= diff_assignment.sum(dim=-1, keepdim=True)

        sparsity_penalty = beta

        return (total_assignment,
                torch.sum(torch.relu(deficiency), dim=[1, 2, 3]),
                sparsity_penalty)


def calc_discreteness_penalty(p, sum_up=True):
    if sum_up:
        return -torch.mean(torch.log(p + 1e-6) * p, dim=[1, 2, 3])
    else:
        return -torch.mean(torch.log(p + 1e-6) * p, dim=-2)


def calc_alm_penalty(penalty, mu, lambdaa):
    return lambdaa * penalty + mu / 2 * penalty ** 2


class CFData(Dataset):
    def __init__(self, params, path="", device="cpu", test=False):
        super().__init__()
        self.params = params
        self.test = test
        self.path = path
        self.device = device

        f = np.load(self.path)
        self.channels = torch.tensor(f.f.channels, dtype=torch.float32, device=device)
        self.channels = self.channels[:, None, :, :]
        self.ue_pos = torch.tensor(f.f.ue_pos, dtype=torch.float32, device=device)

    def one_hot(self):
        max_indices = torch.argmax(self.channels, dim=-2)
        one_hot_tensor = torch.zeros_like(self.channels)
        one_hot_tensor.scatter_(2, max_indices.unsqueeze(2), 1)
        self.channels *= one_hot_tensor
        self.channels.detach()

    def __getitem__(self, item):
        return item, self.channels[item, :, :], self.ue_pos[item, :, :]

    def __len__(self):
        return self.channels.shape[0]


def sumrate(channel, assignment, params):
    rss = (channel[:, 0, :, :] * torch.max(assignment, dim=1).values).sum(dim=2)
    sum_rate = torch.log2(1 + (rss * 1e-3 / params["noise_power"])).sum(dim=1)
    return sum_rate


def alm_update_lambda_mu(old_lambda, old_mu, delta_mu, maximum, minimum, residual, device="cpu"):
    mu = torch.tensor((old_mu + delta_mu).item())
    lambdaa = old_lambda + old_mu * residual.mean().item()
    return (torch.maximum(torch.minimum(lambdaa, torch.tensor(maximum).to(device)), torch.tensor(minimum).to(device)),
            torch.maximum(torch.minimum(mu, torch.tensor(maximum).to(device)), torch.tensor(minimum).to(device)))


def whether_converged(indicator, obj="min", patience=100, buffer=0):
    if len(indicator) < patience:
        return False
    else:
        mean = np.mean(indicator)
        if obj == "min":
            return indicator[-1] >= mean - buffer
        else:
            return indicator[-1] <= mean + buffer


def alm(loss, penalty, mu, lambdaa, history, converged, delta_mu, params, maximum=5e4, device="cpu", buffer=0):
    penalty2 = calc_alm_penalty(penalty, mu, lambdaa)
    loss = loss + penalty2
    while len(history) > params["patience"]:
        history.popleft()
    history.append(penalty.mean().item())
    converged &= whether_converged(history, "min", params["patience"], buffer)
    if converged:
        history.clear()
        lambdaa, mu = alm_update_lambda_mu(lambdaa,
                                           mu,
                                           delta_mu,
                                           maximum,
                                           0,
                                           penalty,
                                           device)
    return loss, history, converged, mu, lambdaa


def l0norm(alpha, beta, device):
    zeta = 2.1
    gamma = -0.05

    u = torch.ones_like(alpha) * 0.5
    epsilon = 1e-6
    s = torch.sigmoid((torch.log(u + epsilon) - torch.log(1 - u + epsilon) + torch.log(torch.relu(alpha) + epsilon)) / beta)
    s_bar = s * (zeta - gamma) + gamma
    z = torch.min(torch.tensor(1).to(device), torch.max(torch.tensor(0).to(device), s_bar))
    return z, torch.relu(alpha).sum()


def compute_beta(start, end, current):
    return torch.tensor(np.clip((end - current) / (end - start) * 1000, 1, 1000))
    # return 2 / 3


def save_model(model, counter, params, optimizer, n_models= sys.maxsize):
    cp = {
        'epoch': counter,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        # 'scheduler_state_dict': scheduler.state_dict()
    }
    torch.save(cp,os.path.join(params["results_path"], f"model_{counter + 1}.pt"))

    all_models = [f for f in os.listdir(params["results_path"]) if
                  f.startswith("model_") and f.endswith(".pt")]
    s_models = sorted(all_models, key=lambda x: int(x.split("_")[1].split(".")[0]))
    while len(s_models) > n_models:
        os.remove(os.path.join(params["results_path"], s_models[0]))
        s_models.pop(0)


def generate_targets(model, data, params):
    model.eval()
    with torch.no_grad():
        batch_size = 512
        targets = torch.cat([model((data.channels[i * batch_size: (i + 1) * batch_size, :, :, :] -
                                    params["mean_channel"]) / params["std_channel"], -1)[0]
                             for i in range(math.ceil(data.channels.shape[0] / batch_size))], dim=0)
    return targets


def generate_sparse_msg_passing_network(coordinates, threshold, device="cpu"):
    num_aps = coordinates.shape[0]
    ex = np.zeros((num_aps, num_aps))
    for ap_i in range(num_aps):
        for ap_j in range(num_aps):
            if 0 < np.linalg.norm(coordinates[ap_i, :] - coordinates[ap_j, :]) < threshold:
                ex[ap_i, ap_j] = 1

    ex = torch.tensor(ex, dtype=torch.float32).to(device)
    return ex


def generate_distance_matrix(coordinates, device="cpu"):
    num_aps = coordinates.shape[0]
    distance = np.zeros((num_aps, num_aps))
    for ap_i in range(num_aps):
        for ap_j in range(num_aps):
            distance[ap_i, ap_j] = np.linalg.norm(coordinates[ap_i, :] - coordinates[ap_j, :])

    distance += np.eye(coordinates.shape[0]) * 1e5
    distance = torch.tensor(distance, dtype=torch.float32).to(device)
    return distance
