from core import CFData, sumrate, whether_converged, GNNRecursive
from core import calc_discreteness_penalty, alm, compute_beta, save_model
import torch.optim as optim
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import os
import argparse
import datetime
from pathlib import Path
from params import params
from collections import deque
from core import generate_targets

torch.set_default_dtype(torch.float32)
tb = True
try:
    from tensorboardX import SummaryWriter
except:
    tb = False


def record_w(writer, counter, **kwargs):
    for n, v in kwargs.items():
        if v is not None and hasattr(v, 'mean'):
            v = v.float()
            writer.add_scalar(n, v.mean().item(), counter)


def test_model(model, data, params, counter, beta):
    with torch.no_grad():
        channels = data.channels
        # users2keep_test = np.random.randint(params["num_users"] / 3 * 2, params["num_users"])
        users2keep_test = 4
        channels = channels[:, :, :users2keep_test, :]
        p_test, deficiency_test, sparsity_penalty_test = model(
            (channels - params["mean_channel"]) / params["std_channel"], beta)
        sr_test = sumrate(10 ** (channels / 10), p_test, params)
        _, k = torch.topk(p_test, k=params["max_conns_ap"], dim=2)
        discreteness_penalty_test = calc_discreteness_penalty(p_test)
    return (sr_test, deficiency_test, discreteness_penalty_test, sparsity_penalty_test)


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device")
    parser.add_argument("--record")
    parser.add_argument("--beta")
    parser.add_argument("--num_data_samples", type=int)
    # if data is present then compute the number of chunks based on the available data else use the number of chunks provided
    args = parser.parse_args()

    path = f'data/{params["num_users"]}ue_{params["num_aps"]}aps'  # initialize the path variable to a default path

    # in order to record the training behaviour with tensorboard
    if args.record is not None:
        record = tb and args.record == "True"
    else:
        record = tb

    # selects the device to run the machine learning algorithm from
    if args.device is not None:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    beta_known = (args.beta is not None)
    params["beta_known"] = beta_known
    if beta_known:
        beta = torch.tensor(float(args.beta))

    # record training data
    if record:
        now = datetime.datetime.now()
        dt_string = now.strftime("%d-%m-%Y_%H-%M-%S")
        Path(params["results_path"] + dt_string).mkdir(parents=True, exist_ok=True)
        params["results_path"] = params["results_path"] + dt_string + "/"
        p_s = ["num_aps", "num_users", "mean_channel", "std_channel", "gradient_accumulation", "epoch",
               "batch_size"]
        with open(params["results_path"] + dt_string + ".txt", 'w') as f:
            for key in p_s:
                f.write(f"{key}: {params[key]}\n")

    # if number of samples is passed as an argument, use that data instead of the default one present in the params file
    if args.num_data_samples is not None:
        params["num_data_samples"] = int(args.num_data_samples)

    # if the dataset path is passed as an argument, load data from the specified path
    if args.dataset_path is not None:
        params["data_available"] = True
        chunks = len(os.listdir(path))
        if chunks == 0:
            print(f'data not available at the specified directory {path}')
        else:
            params["num_samples_chunks"] = np.ceil(params["num_data_samples"] / chunks)

    model = GNNRecursive(params, device)
    # debug
    # model.load_state_dict(
    #     torch.load("results/02-03-2025_21-49-41/model_160001.pt", map_location=device)["model_state_dict"])

    model.to(device)

    dataset = CFData(params, path=params["training_data_path"], device=device)
    dataset_testing = CFData(params, path=params["testing_data_path"], device=device, test=True)
    dataset_testing.channels = dataset_testing.channels[: 512, :, :]
    train_loader = DataLoader(dataset=dataset, batch_size=params['batch_size'], shuffle=True)
    optimizer = optim.Adam(model.parameters(), params["lr"] / params["gradient_accumulation"])
    scheduler = ReduceLROnPlateau(optimizer=optimizer,
                                  mode="min",
                                  factor=0.5,
                                  patience=params["epoch"]/5,
                                  cooldown=params["epoch"]/10,
                                  min_lr=params["min_lr"])
    model.train()

    lambda_conn_deficiency = torch.zeros(1).to(device)
    lambda_discreteness = torch.zeros(1).to(device)
    lambda_msg = torch.zeros(1).to(device)
    lambda_sparsity = torch.zeros(1).to(device)
    mu_conn_deficiency = torch.zeros(1).to(device)
    mu_discreteness = torch.zeros(1).to(device)
    mu_msg = torch.zeros(1).to(device)
    mu_sparsity = torch.zeros(1).to(device)

    discreteness_history = deque()
    conn_deficiency_history = deque()
    loss_history = deque()

    if record and tb:
        writer = SummaryWriter(logdir=params["results_path"])

    optimizer.zero_grad()
    # debug
    # counter = 160001
    counter = 0
    while counter <= params["epoch"] * 6:
        for indices, channels, ue_pos in train_loader:
            if counter % params["epoch"] == 0:
                if counter // params["epoch"] < 2:
                    lr = params["lr"]
                elif 2 <= counter // params["epoch"] < 5:
                    lr = 1 * params["lr"]
                else:
                    lr = None
                if lr is not None:
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = lr

            users2keep = np.random.randint(params["num_users"] / 3 * 2, params["num_users"] + 1)
            channels = channels[:, :, :users2keep, :]

            if not beta_known:
                beta = compute_beta(params["epoch"] * 4, params["epoch"] * 6, counter)
            p, deficiency, sparsity_penalty = model((channels - params["mean_channel"])
                                                                 / params["std_channel"], beta)

            sr = sumrate(10 ** (channels / 10), p, params)
            loss = -sr
            discreteness_penalty = calc_discreteness_penalty(p)

            converged = whether_converged(loss_history, "min", params["patience"])
            # Connection deficiency
            if counter > params["epoch"]:
                loss, conn_deficiency_history, converged, mu_conn_deficiency, lambda_conn_deficiency = alm(
                    loss, deficiency, mu_conn_deficiency, lambda_conn_deficiency,
                    conn_deficiency_history, converged, 60, params, 5e4, device)
                while len(loss_history) > params["patience"]:
                    loss_history.popleft()
                loss_history.append(loss.mean().item())

            # Discreteness of optimization variables
            if counter > params["epoch"] * 2:
                loss, discreteness_history, converged, mu_discreteness, lambda_discreteness = alm(
                    loss, discreteness_penalty, mu_discreteness, lambda_discreteness,
                    discreteness_history, converged, 10000, params, 5e5, device)

            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2)
            torch.nn.utils.clip_grad_value_(model.parameters(), 1.9)

            optimizer.step()
            optimizer.zero_grad()
            for param in model.parameters():
                if torch.numel(param) > 1:
                    param.data.clamp_(min=-1.1, max=1.1)
            if counter > params["epoch"] * 0.5:
                scheduler.step(loss.mean().item())

            (sr_test, deficiency_test, discreteness_penalty_test, sparsity_penalty_test) = (
                test_model(model, dataset_testing, params, counter, beta))

            output = f"Iter={counter}, rate={sr.mean()}, conn_deficiency={deficiency_test.mean()}"
            if counter > params["epoch"]:
                output += f", loss={loss.mean()}, deficiency={deficiency.mean()}"
                if counter > params["epoch"] * 2:
                    output += f", discreteness={discreteness_penalty_test.mean()}"
            print(output)

            data_to_record = {
                "Training/sum_rate": sr,
                "Training/loss": loss,
                "Training/conn_deficiency": deficiency.mean(),
                "Training/sparsity_penalty": beta,
                "Training/lr": torch.tensor([optimizer.param_groups[0]["lr"]]),
                "Training/discreteness_penalty": discreteness_penalty.mean(),
                "Testing/sum_rate": sr_test,
                "Testing/conn_deficiency": deficiency_test.mean(),
                "Testing/discreteness_penalty": discreteness_penalty_test.mean(),
                # "Testing/edge_discreteness_penalty": edge_discreteness_penalty_test.mean(),
                "Training/converged":  float(converged),
                # "Testing/sparsity_penalty": sparsity_penalty_test,
                "ALM/lambda_conn_deficiency": lambda_conn_deficiency,
                "ALM/lambda_discreteness": lambda_discreteness,
                "ALM/lambda_sparsity": lambda_sparsity,
                "ALM/lambda_discrete_msgs": lambda_msg,
                "ALM/mu_conn_deficiency": mu_conn_deficiency,
                "ALM/mu_discreteness": mu_discreteness,
                "ALM/mu_sparsity": mu_sparsity,
                "ALM/mu_discrete_msgs": mu_msg,
            }
            if record and counter % 500 == 0:
                record_w(writer, counter, **data_to_record)
                save_model(model, counter, params, optimizer)
            counter += 1


if __name__ == "__main__":
    train()
