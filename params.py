import numpy as np


params = {
          # Scenario settings
          "num_aps": 56, # number of Access points (AP) in the network
          "num_users": 40, # number of user devices in the network
          "num_antennas": 50, # number of antennas per AP
          "preselection_ap": 10,  # number of users each AP can serve
          "square_length": 100, # the square length of the area
          "pmax": 1, # max power
          # "mean_channel": 3.4025e-11,  # 10 APs, 15 users
          # "std_channel": 8.1370e-10,  # 10 APs, 15 users
          "mean_channel": -126.086,  # 10 APs, 15 users
          "std_channel": 10.67,  # 10 APs, 15 users
          "std_rate_requirements": 0.23,
          "mean_rate_requirements": 0.4,
          "objective": "sumrate",  # power or sumrate
          "noise_power": 1.38e-23 * 300 * 500e6,  # noise power
          "preselection": "all",  # type of preselection ("all", "dom" or "gsd" are the options)
          "beamformer": "mrt", # type of beamformer ("mrt", "zf")
          "ign_th": 1.22e-14,
          "max_conns_ap": 2,
          "min_conns_ue": 2,

    # GNN settings
          "input_feature_dim": 3,  # 2D for InterferenceNet (power control problem)
          "phi_feature_dim": 40,  # 2D for InterferenceNet (power control problem)
          "gamma_feature_dim": 40,  # 2D for InterferenceNet (power control problem)
          "lr": 1.732e-4,  # learning rate
          "gradient_accumulation": 1,
          "min_lr": 1e-5,  # minimum learning rate in learning rate scheduler
          "epoch": 40000,  # number of interations200000
          "batch_size": 32, # batch size
          "reduced_msg_input": True, # Whether x_i is input to phi, True if no x_i
          "global_kappa": False,
          "message_bits": 40,

          # Miscellaneous
          "data_available": True, # data set already exists on device
          "channels_path": "data/channels_training", # path to access the channel data for training
          "training_data_path": "data/training_data.npz",
          "testing_data_path": "data/testing_data.npz",
          "positions": "data/positions", # path to access positions for visualization
          "num_data_samples": 10240, # number of drops
          "num_samples_chunks": 1024, # number of samples per chunk
          "results_path": "results/", # path to store the results
          "patience": 150,
          "weight_l1": 10,
          }

params["ap_pos"] = np.load("data/40ue_56aps/ap_locations.npy")
