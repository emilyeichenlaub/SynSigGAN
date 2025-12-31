# -*- coding: utf-8 -*-
"""
SynSigGAN - create synthetic IMU signals from a subset of sensors
Emily Eichenlaub
2025
"""
#%% Initialize
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import h5py
import tensorflow as tf
import sys
import os
from scipy.signal import butter, filtfilt
from scipy.ndimage import uniform_filter1d
import scipy.io as sio
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
#from tensorflow import keras
from tensorflow.keras import Model  # (also covers `Model(...)`)
from tensorflow.keras.layers import (
    Layer, RNN, Bidirectional, Input,
    TimeDistributed,
    Conv1D, Dense, Dropout,
    GlobalMaxPooling1D, BatchNormalization,
    Concatenate, LeakyReLU, MaxPooling1D, Flatten
)
from tensorflow.keras.optimizers import Adam
import keras
from keras.utils import register_keras_serializable
import time
import json

# Windowing params
WINDOW_SIZE = 256
STEP = 128

# Training hyperparams
PRETRAIN_EPOCHS = 10            # generator pretraining
GAN_EPOCHS = 50                 # adversarial epochs per fold
BATCH_SIZE = 64
LR_GEN = 5e-4
LR_DIS = 1e-4
LAMBDA_RECON = 0.001            # weight for reconstruction loss in generator objective
VERBOSE = 1

def butter_lowpass_filter(data, cutoff, fs, order=6):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data, axis = 0)
    return y

# --- Generator (BiGridLSTM) ---
@register_keras_serializable(package="Custom", name="GridLSTMCell")
class GridLSTMCell(Layer):
    """
    Full GridLSTM cell modeled after Hazra et al. 2020
    State vector order:
      states = [h_t, c_t, h_d, c_d]
    - h_t, c_t: time-hidden and time cell state (previous time step)
    - h_d, c_d: depth-hidden and depth cell state (previous depth / layer)
    The equations implement distinct A, B, D, g weights per gate.
    """
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        # Four states: h_t, c_t, h_d, c_d
        self.state_size = [units, units, units, units]
        self.output_size = units  # we will return combined H_out (H^Tm + H^dep or a projection)
    
    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg

    @classmethod
    def from_config(cls, config):
        return cls(config["units"])

    
    def build(self, input_shape):
        input_dim = input_shape[-1]

        U = self.units
        
        # ---- Time-LSTM weight sets for I,F,O and C-hat gates ----
        # A^dep_* : multiplies H^dep_{t, l-1}  (depth-hidden from previous layer)
        
        # self.A_I_tm = self.add_weight((U, U), initializer="glorot_uniform", name="A_I_tm")
        # self.A_F_tm = self.add_weight((U, U), initializer="glorot_uniform", name="A_F_tm")
        # self.A_C_tm = self.add_weight((U, U), initializer="glorot_uniform", name="A_C_tm")
        # self.A_O_tm = self.add_weight((U, U), initializer="glorot_uniform", name="A_O_tm")
        # B^Tm_* : multiplies H^Tm_{t-1, l} (time-hidden previous)
        self.B_I_tm = self.add_weight((U, U), initializer="orthogonal", name="B_I_tm")
        self.B_F_tm = self.add_weight((U, U), initializer="orthogonal", name="B_F_tm")
        self.B_C_tm = self.add_weight((U, U), initializer="orthogonal", name="B_C_tm")
        self.B_O_tm = self.add_weight((U, U), initializer="orthogonal", name="B_O_tm")
        # D^Tm_* : multiplies C^Tm_{t-1, l} (previous time cell)
        self.D_I_tm = self.add_weight((U, U), initializer="glorot_uniform", name="D_I_tm")
        self.D_F_tm = self.add_weight((U, U), initializer="glorot_uniform", name="D_F_tm")
        # self.D_C_tm = self.add_weight((U, U), initializer="glorot_uniform", name="D_C_tm")
        self.D_O_tm = self.add_weight((U, U), initializer="glorot_uniform", name="D_O_tm")
        # biases g^Tm_*
        self.g_I_tm = self.add_weight((U,), initializer="zeros", name="g_I_tm")
        self.g_F_tm = self.add_weight((U,), initializer="zeros", name="g_F_tm")
        self.g_C_tm = self.add_weight((U,), initializer="zeros", name="g_C_tm")
        self.g_O_tm = self.add_weight((U,), initializer="zeros", name="g_O_tm")

        # Projection matrix for time-hidden final (A'_proj,l in equation)
        self.A_P_tm = self.add_weight((U, U), initializer="glorot_uniform", name="A_P_tm")


        # ---- Depth-LSTM weight sets for I,F,O and C-hat gates ----
        # A^dep_* multiplies H^dep_{t, l-1} (depth hidden from previous layer)
        self.A_I_dep = self.add_weight((U, U), initializer="glorot_uniform", name="A_I_dep")
        self.A_F_dep = self.add_weight((U, U), initializer="glorot_uniform", name="A_F_dep")
        self.A_C_dep = self.add_weight((U, U), initializer="glorot_uniform", name="A_C_dep")
        self.A_O_dep = self.add_weight((U, U), initializer="glorot_uniform", name="A_O_dep")
        # B^Tm_* multiplies H^Tm_{t-1,l} (time-hidden previous)
        # self.B_I_dep = self.add_weight((U, U), initializer="orthogonal", name="B_I_dep")
        # self.B_F_dep = self.add_weight((U, U), initializer="orthogonal", name="B_F_dep")
        # self.B_C_dep = self.add_weight((U, U), initializer="orthogonal", name="B_C_dep")
        # self.B_O_dep = self.add_weight((U, U), initializer="orthogonal", name="B_O_dep")
        # D^dep_* multiplies C^dep_{t, l-1} (previous depth cell)
        self.D_I_dep = self.add_weight((U, U), initializer="glorot_uniform", name="D_I_dep")
        self.D_F_dep = self.add_weight((U, U), initializer="glorot_uniform", name="D_F_dep")
        # self.D_C_dep = self.add_weight((U, U), initializer="glorot_uniform", name="D_C_dep")
        self.D_O_dep = self.add_weight((U, U), initializer="glorot_uniform", name="D_O_dep")
        # biases g^dep_*
        self.g_I_dep = self.add_weight((U,), initializer="zeros", name="g_I_dep")
        self.g_F_dep = self.add_weight((U,), initializer="zeros", name="g_F_dep")
        self.g_C_dep = self.add_weight((U,), initializer="zeros", name="g_C_dep")
        self.g_O_dep = self.add_weight((U,), initializer="zeros", name="g_O_dep")

        # Projection matrix for depth-hidden final (A'_proj_dep)
        self.A_P_dep = self.add_weight((U, U), initializer="glorot_uniform", name="A_P_dep")

        super().build(input_shape)

    def call(self, x, states):
        """
        x: current input at time t (shape (batch, input_dim))
        states: [h_t, c_t, h_d, c_d] (each shape (batch, units))
        returns: (h_out, new_states)
        where new_states = [h_t_new, c_t_new, h_d_new, c_d_new]
        """
        h_t, c_t, h_d, c_d = states  # previous-time states and previous-depth states

        # --- Time-LSTM gates (equations 10) ---
        # I^Tm_{t,l} = sigma(Adep_I * H_dep_{t,l-1} + Btm_I * H_tm_{t-1,l} + Dtm_I * C_tm_{t-1,l} + g_I_tm)
        I_tm = tf.sigmoid(
            tf.matmul(h_d, self.A_I_dep) +  # (batch, U) @ (U,U) -> (batch, U)
            tf.matmul(h_t, self.B_I_tm) +
            tf.matmul(c_t, self.D_I_tm) +
            self.g_I_tm)

        F_tm = tf.sigmoid(
            tf.matmul(h_d, self.A_F_dep) +
            tf.matmul(h_t, self.B_F_tm) +
            tf.matmul(c_t, self.D_F_tm) +
            self.g_F_tm)

        C_hat_tm = tf.tanh(
            tf.matmul(h_d, self.A_C_dep) +
            tf.matmul(h_t, self.B_C_tm) +
            self.g_C_tm)

        C_tm = F_tm * c_t + I_tm * C_hat_tm

        O_tm = tf.sigmoid(
            tf.matmul(h_d, self.A_O_dep) +
            tf.matmul(h_t, self.B_O_tm) +
            tf.matmul(C_tm, self.D_O_tm) +
            self.g_O_tm)

        H_tm = tf.matmul(O_tm * tf.tanh(C_tm), self.A_P_tm)

        # --- Depth-LSTM gates ---
        I_dep = tf.sigmoid(
            tf.matmul(h_d, self.A_I_dep) +
            tf.matmul(h_t, self.B_I_tm) +
            tf.matmul(c_d, self.D_I_dep) +
            self.g_I_dep)

        F_dep = tf.sigmoid(
            tf.matmul(h_d, self.A_F_dep) +
            tf.matmul(h_t, self.B_F_tm) +
            tf.matmul(c_d, self.D_F_dep) +
            self.g_F_dep)

        C_hat_dep = tf.tanh(
            tf.matmul(h_d, self.A_C_dep) +
            tf.matmul(h_t, self.B_C_tm) +
            self.g_C_dep)

        C_dep = F_dep * c_d + I_dep * C_hat_dep

        O_dep = tf.sigmoid(
            tf.matmul(h_d, self.A_O_dep) +
            tf.matmul(h_t, self.B_O_tm) +
            tf.matmul(C_dep, self.D_O_dep) +
            self.g_O_dep)

        H_dep = tf.matmul(O_dep * tf.tanh(C_dep), self.A_P_dep)

        # Combine as in paper: final cell output is combination of H_tm and H_dep
        H_out = H_tm + H_dep

        # Return output and new states in same order as state_size
        return H_out, [H_tm, C_tm, H_dep, C_dep]

class BiGridLSTM(Layer):
    def __init__(self, units, return_sequences=True, name=None):
        super().__init__(name=name)
        self.units = units
        self.return_sequences = return_sequences

        self.fwd = RNN(GridLSTMCell(units), return_sequences=return_sequences, name="grid_lstm_forward")
        self.bwd = RNN(GridLSTMCell(units), return_sequences=return_sequences, go_backwards=True, name="grid_lstm_backward")

        self.bi = Bidirectional(self.fwd, backward_layer=self.bwd, merge_mode="concat", name=f"biglstm_{name}" if name else None)

    def call(self, inputs):
        return self.bi(inputs)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "units": self.units,
            "return_sequences": self.return_sequences
        })
        return cfg

    @classmethod
    def from_config(cls, config):
        return cls(**config)

def build_BiGridLSTM_generator(input_shape, output_features, units=128):
    inp = Input(shape=input_shape)
    x = BiGridLSTM(units, return_sequences=True)(inp)     # returns (batch, T, 2*units) due to concat
    x = BiGridLSTM(units, return_sequences=True)(x)       # stacked BiGridLSTM
    out = TimeDistributed(Dense(output_features, activation="linear"))(x)
    gen = Model(inp, out, name="BiGridLSTM_Generator")
    return gen

# --- Discriminator (CNN) ---
def build_CNN_discriminator(input_shape):
    """Convolutional Neural Network """
    inputs = Input(shape=input_shape)
    
    x = Conv1D(filters=64, kernel_size=5, strides=3, activation="relu", padding='same')(inputs)
    
    x = MaxPooling1D(pool_size=2)(x)

    x = Conv1D(filters=128, kernel_size=3, strides=1,activation="relu", padding='same')(x)
    
    x = MaxPooling1D(pool_size=2)(x)
    
    x = Flatten()(x)

    # dense head
    outputs = Dense(1, activation="sigmoid", name="real_fake_classification")(x)

    # outputs = Dense(output_dim, activation='sigmoid')(x) # ALL 24 OUTPUT SIGNALS
    # outputs = Dense(1, activation='sigmoid')(x) # ONE OUTPUT FOR ALL 24 SIGNALS
    model = Model(inputs, outputs)
    
    model.compile(optimizer=Adam(0.0002, beta_1=0.5), loss='binary_crossentropy')
    
    return model


# ---------- DEFINE LOSS AND OPTIMIZERS ----------
cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    total_loss = real_loss + fake_loss
    return total_loss

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)

generator_optimizer = tf.keras.optimizers.Adam(1e-4)
discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)


# ---------- Combined GAN model builder ----------
def build_gan(generator, discriminator, timesteps, features_in, features_out, lambda_recon=LAMBDA_RECON):
    """
    Create a combined model where discriminator is frozen. The generator is trained by:
      - fooling the discriminator (binary crossentropy to label "1")
      - reconstructing the real Y with an L2/MSE (weighted by lambda_recon)
    Model with two outputs:
      1) discriminator_prob (from disc on concatenated X + Y_pred)
      2) Y_pred (the generated sequence)
    Then compile with two losses and weights.
    """
    discriminator.trainable = False
    gen_input = generator.input  # (batch, timesteps, features_in)
    gen_output = generator(gen_input)  # (batch, timesteps, features_out)

    # Concatenate X and generated Y along last axis to feed discriminator
    # Discriminator input must be (T, features_in + features_out = 42)
    disc_in = Concatenate(axis=-1)([gen_input, gen_output])  # (batch, timesteps, features_in+features_out)
    disc_out = discriminator(disc_in)

    combined = Model(gen_input, [disc_out, gen_output])
    combined.compile(
        optimizer=Adam(LR_GEN),
        loss=['binary_crossentropy', 'mse'],
        loss_weights=[1.0, lambda_recon],
        metrics=[None, "mae"]
    )
    return combined

# ---------- Training helpers ----------
def make_tf_dataset(X, Y, batch_size=BATCH_SIZE, shuffle=False):
    """Create a tf.data.Dataset from (X, Y) where X: (N, T, F_in), Y: (N, T, F_out)."""
    ds = tf.data.Dataset.from_tensor_slices((X, Y))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(10000, len(X)))
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

def plot_real_vs_generated(Y_true, Y_pred, window_idx=0, feature_idx=0, title=None):
    """
    Y_true, Y_pred: (N_windows, T, features_out)
    """
    y_true = Y_true[window_idx, :, feature_idx]
    y_pred = Y_pred[window_idx, :, feature_idx]

    plt.figure(figsize=(10, 4))
    plt.plot(y_true, label="Real", linewidth=2)
    plt.plot(y_pred, label="Generated", linestyle="--")
    plt.xlabel("Time")
    plt.ylabel("Signal value")
    plt.legend()
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.show()

hz = 128
dt = 0.0078125

# # ---------- Save Checkpoints ----------
# checkpoint_dir = './training_checkpoints'
# checkpoint_prefix = os.path.join(checkpoint_dir, "ckpt")
# checkpoint = tf.train.Checkpoint(generator_optimizer=generator_optimizer,
#                                   discriminator_optimizer=discriminator_optimizer,
#                                   generator=generator,
#                                   discriminator=discriminator)

#%% Extract IMU data from all subjects

subjects = ['01','02','03','04','05','06','07','08','09','10','11','12','13','14','15','16','17','18','19','20']
heights = [1.73,1.8,1.8,1.68,1.78,1.83,1.83,1.78,1.88,1.57,1.78,1.88,1.88,1.68,1.65,1.55,1.83,1.73,1.8,1.71]
masses = [82.8,94.4,80.6,77.1,94.9,84.2,88.2,89.1,85.5,64.5,78,75.8,114.2,73,72.2,50.3,79.5,66.8,79.6,91.3] 
subjects_data = {}

for subj_idx, subj in enumerate(subjects):
  
    subject = f"OAD{subj}" 
    print(subject)
    print(' ')
    print(' ')
    filepath = f"C:\\Users\\emily\\OneDrive\\Desktop\\Misc\\UNC Research\\Project1-Balance\\DLB IMU\\{subject}\\rawData\\"
    dir_list = os.listdir(filepath)
    
    trial = next((f for f in dir_list if "Walk" in f), None) # get first walk trial, which is the unperturbed trial
    if subject == 'OAD03':
        trial = dir_list[2]
    filename = f"{filepath}{trial}"
    h5 = h5py.File(filename,'r')
    sensors = h5['Sensors']
    
    all_sensors = {}
    
    # compile all sensor data for the walking trial
    for s_idx, s in enumerate(sensors):
    # print(f" {s_idx}: {s}")
        config_group = h5['Sensors'][s]['Configuration'] # s = sensor number ID
        label_0 = config_group.attrs['Label 0'] # get sensor location
        label = label_0.decode('UTF-8')
        
        # extract data from h5 file
        accel = h5['Sensors'][s]['Accelerometer']
        gyro = h5['Sensors'][s]['Gyroscope']
        time = h5['Sensors'][s]['Time']
        mag = h5['Sensors'][s]['Magnetometer']
        
        # convert data type to array
        accel_np = accel[()]
        gyro_np = gyro[()]
        time_np = time[()]
        mag_np = mag[()]
        
        # concatenate sensor accelerations and gyrations
        sensor_data = np.concatenate([accel_np,gyro_np], axis = 1)
    
        # pre-processing
        dm_signals = sensor_data - np.mean(sensor_data, axis = 0) # demean data
        filt_signals = butter_lowpass_filter(dm_signals, 30, 128, order=6) # 6th order Butterworth filter, 30 Hz cutoff, fs = 128
        all_sensors[label] = filt_signals # add sensor data to compiled sensor data dictionary
        
        # get time data from beginning of trial starting at 0
        n_samples = accel_np.shape[0]
        time_np = np.arange(n_samples) * dt  # redo the time variable exported from IMU sensors to start from t = 0

    # ----- WALKING START DETECTION -----
    # 1. Identify roughly start of walking
    # 2. Omit all data prior to walking onset
    # 3. Pad data to 22000 so all data is same length for all subjects (22000 is arbitrary, can be any number if needs to be adjusted)
    
    # Extract accel data for left lower leg
    accel = all_sensors['Left Lower Leg'][:, 0:3]
    
    # Compute vector magnitude, cut off first 500 frames for accelerations
    vector_mag = np.linalg.norm(accel[700:,:], axis=1)
    
    
    # # 2. Smooth heavily to capture general trends (not noise)
    # smooth_mag = uniform_filter1d(vector_mag, size=500)  # adjust 300–1000 based on sampling rate
    
    # # 3. Compute difference between consecutive samples
    # diff = np.diff(smooth_mag)
    
    # # 4. Use a smaller threshold because it's smoothed
    # threshold = 0.03  # tune this
    
    # # 5. Find where the smoothed signal *changes direction or level*
    # jump_indices = np.where(np.abs(diff) > threshold)[0]
    
    # # 6. Group nearby detections into a single event
    # min_gap = 1000  # larger gap = fewer detections
    # clean_jumps = []
    # last_idx = -min_gap
    # for idx in jump_indices:
    #     if idx - last_idx > min_gap:
    #         clean_jumps.append(idx)
    #         last_idx = idx
    
    # transition_indices = clean_jumps
    # start_idx = transition_indices[0]  # first = walk start
    # speed_change = transition_indices[1:]
    
    # Find big jumps in the *smoothed* signal
    diff = np.diff(vector_mag)
    threshold = 7.0   # <-- adjust based on your signal range
    jump_indices = np.where(np.abs(diff) > threshold)[0]
    
    # Optional: enforce a minimum gap between detections
    min_gap = 3000
    clean_jumps = []
    last_idx = -min_gap
    for idx in jump_indices:
        if idx - last_idx > min_gap:
            clean_jumps.append(idx)
            last_idx = idx
    
    # first jump
    start_idx = clean_jumps[0]
    speed_change = clean_jumps[1:]
    #print(subject, start_idx, speed_change)
    
    # plot to make sure the walk start is correct
    # plt.figure()
    # plt.plot(vector_mag) # 'b-' for blue line
    # plt.plot(start_idx, 0, 'ro', marker="o", color="red", markersize=8, label="Start Index")
    # plt.plot(speed_change, np.zeros(len(speed_change)), 'ro', marker="o", color="red", markersize=8, label="Start Index")
    # plt.title(f"{subject} {trial}")
    subj_start_idx = [2397,4844,3200,0,1905,4800,7637,1172,2500,6500,1600,1030,5895,4250,8251,2500,7312,1330,1622,1147]
    # pad data
    target_length = 11520 # 128 Hz over 90 seconds; avoids padding data for all subjects
    for label, data in all_sensors.items():
        # Cut everything before start_idx
        #walk_data = data[start_idx:]
        walk_data = data[subj_start_idx[subj_idx]:-700]
        if subject == 'OAD11':
            walk_data = data[subj_start_idx[subj_idx]:13800]
        # print(len(walk_data))
        # plt.figure()
        # plt.plot(vector_mag) # 'b-' for blue line
        # plt.plot(subj_start_idx[subj_idx], 0, 'ro', marker="o", color="red", markersize=8, label="Start Index")
        # plt.plot(len(vector_mag)-700, 0, 'ro', marker="o", color="blue", markersize=8, label="Finish Index")
        # plt.title(f"{subject} {trial}")
        
        # Compute padding length
        pad_length = target_length - walk_data.shape[0]
        
        # Pad data
        if pad_length > 0:
            if walk_data.ndim == 1:
                padded_data = np.pad(walk_data, (0, pad_length), mode='constant', constant_values=0)
            else:
                # pad along the first dimension (time)
                padded_data = np.pad(walk_data, ((0, pad_length), (0, 0)), mode='constant', constant_values=0)
        else:
            padded_data = walk_data[:target_length]  # truncate if too long
        
        # Save back to full subjects dictionary
        # initialize subjects_data dictionary with empty arrays for each sensor
        if label not in subjects_data:
            subjects_data[label] = np.zeros((len(subjects), target_length,padded_data.shape[1]))
        # if it does exist in subjects_data, add padded data to subjects' dictionary
        subjects_data[label][np.int64(subj_idx), :, :] = padded_data
        
        
#%% Use subjects_data to run through ML
# GAN: Generator = bidirectional grid long short-term memory, Discriminator = convolutional neural network
# Use last 30 seconds of testing set, rest of the data for one participant, and 100% for all other participants
# 0.5 second overlap 50% overlap?

# input shape = (11520, 18) ---- 6 signals, 3 sensors
# output_dimensions = 24 ---- 6 signals, 4 sensors
dataset = subjects_data

# Organize sensor data and distribute into windows
inputs = ['Left Lower Leg','Lumbar','Right Wrist']
outputs = ['Right Lower Leg','Left Wrist','Right Upper Leg','Left Upper Leg']

# stack input (X) and output (Y) sensors data
def build_XY(subjects_data, input_sensors, output_sensors):
    
    # Stack input sensors along last feature dimension
    X_list = [subjects_data[s] for s in input_sensors]   # list of arrays
    Y_list = [subjects_data[s] for s in output_sensors]  # list of arrays

    # Concatenate so features = 3 sensors × 6 = 18
    X = np.concatenate(X_list, axis=-1)   # shape (20, 11520, 18)
    Y = np.concatenate(Y_list, axis=-1)   # shape (20, 11520, 24)

    return X, Y

X, Y = build_XY(subjects_data, inputs, outputs)

def create_windows(data, window_size=256, step=128):
    windows = []
    for start in range(0, data.shape[1] - window_size, step):
        end = start + window_size
        windows.append(data[:, start:end, :])  
        # output shape: (20, num_windows, window_size, features)
    return np.stack(windows, axis=1)

# split up input and output data with windows
X_win = create_windows(X)
Y_win = create_windows(Y)

#%% TESTING AND TRAINING SPLITS
# Fei, H., & Tan, F. (2018). Bidirectional Grid Long Short-Term Memory (BiGridLSTM): A Method to Address Context-Sensitivity and Vanishing Gradient. Algorithms, 11(11), 172. https://doi.org/10.3390/a11110172
# SynSigGAN: Generative Adversarial Networks for Synthetic Biomedical Signal Generation Debapriya Hazra and Yung-Cheol Byun
# ---------- Main LOSO + GAN ----------
def run_loso_gan(subjects_data,
                 input_sensors,
                 output_sensors,
                 pretrain_epochs=PRETRAIN_EPOCHS,
                 gan_epochs=GAN_EPOCHS,
                 batch_size=BATCH_SIZE,
                 lambda_recon=LAMBDA_RECON,
                 verbose=VERBOSE):
    all_results = []
    # shape of subjects' data when divided into windows
    subjects, windows, timesteps, features_in = X_win.shape
    _, _, _, features_out = Y_win.shape
    
    for held in range(subjects):
    
        print(f"\n===== Held-out subject {held} =====")
        #start_time = time.time()
        
        # Training data (all but held subject)
        X_loso = np.delete(X_win, held, axis=0).reshape(-1, timesteps, features_in)
        Y_loso = np.delete(Y_win, held, axis=0).reshape(-1, timesteps, features_out)
        
        # Test split (50% train, 50% test)
        X_held = X_win[held]
        Y_held = Y_win[held]
        
        X_train = np.concatenate((X_loso,  X_held[windows//2:,:,:]))
        Y_train = np.concatenate((Y_loso,  Y_held[windows//2:,:,:]))
        
        #X_val = X_held[windows//2:,:,:]
        X_test = X_held[:windows//2,:,:]
        #Y_val = Y_held[windows//2:,:,:]
        Y_test = Y_held[:windows//2,:,:]
        
        # Build generator and discriminator models
            # input shape is subject num, 256, 18
        gen_inputs = Input(shape=(timesteps, features_in), name="generator_inputs")
        # call class BiGridLSTM as gen model
        x = BiGridLSTM(units=256, return_sequences=True)(gen_inputs)
        gen_outputs = Dense(features_out, activation=None, name="gen_output_projection")(x)
        gen = Model(inputs=gen_inputs, outputs=gen_outputs)
        
        #gen = Model(inputs, BiGridLSTM(128, return_sequences=True)(inputs))
        #gen = build_BiLSTM_generator(input_shape=(timesteps, features_in), output_dim=features_out)
        disc = build_CNN_discriminator(input_shape=(timesteps, features_in+features_out))
    
        # Compile discriminator
        disc.compile(optimizer=Adam(LR_DIS), loss='binary_crossentropy', metrics=['accuracy'])
    
        # Build combined model
        combined = build_gan(gen, disc, timesteps, features_in, features_out, lambda_recon=LAMBDA_RECON)
    
        # # 4) Pretrain generator (regression) — stabilizes GAN training
        # print("\nPretraining generator ...")
        # gen.compile(optimizer=Adam(LR_GEN), loss='mse', metrics=['mae'])
        # X_train_ds = make_tf_dataset(X_train, Y_train, batch_size=batch_size, shuffle=False)
        # X_val_ds = make_tf_dataset(X_val, Y_val, batch_size=batch_size, shuffle=False)
        # gen.fit(X_train_ds, epochs=pretrain_epochs, validation_data=X_val_ds, verbose=verbose)
        # # Evaluate pretrain on held test set
        # pre_loss, pre_mae = gen.evaluate(X_test, Y_test, verbose=0)
        # print(f"Pretrain eval (held test) — loss: {pre_loss:.4f}, mae: {pre_mae:.4f}")
    
        # ---- GAN Training loop ----
        print("\nStarting adversarial training ...")
        # Create tf datasets for adversarial loop (shuffle training pairs)
        train_ds = make_tf_dataset(X_train, Y_train, batch_size=batch_size, shuffle=True)
    
        steps_per_epoch = max(1, int(np.ceil(X_train.shape[0] / batch_size))) # how many batches are in each epoch
        for epoch in range(1, gan_epochs+1):
            #epoch_start = time.time()
            d_losses = []
            g_losses = []
    
            # iterate batches within each epoch
            for step, (x_batch, y_batch) in enumerate(train_ds):
                
                # --- Train discriminator ---
                # real: concat x_batch + y_batch
                real_pairs = tf.concat([x_batch, y_batch], axis=-1)
                # fake: use generator to predict Y
                y_fake = gen.predict(x_batch, verbose=0)  # (batch, T, features_out)
                fake_pairs = tf.concat([x_batch, y_fake], axis=-1)
    
                # Labels
                real_labels = tf.ones((real_pairs.shape[0], 1), dtype=np.float32) # real = 1
                fake_labels = tf.zeros((fake_pairs.shape[0], 1), dtype=np.float32) # fake = 0       
                    
                # Train discriminator on real + fake
                d_loss_real = disc.train_on_batch(real_pairs, real_labels)
                d_loss_fake = disc.train_on_batch(fake_pairs, fake_labels)
                
                # collect loss scalars (train_on_batch may return list [loss, acc])
                # make them floats
                if isinstance(d_loss_real, (list, tuple)):
                    d_loss_real_val = float(d_loss_real[0])
                else:
                    d_loss_real_val = float(d_loss_real)
                if isinstance(d_loss_fake, (list, tuple)):
                    d_loss_fake_val = float(d_loss_fake[0])
                else:
                    d_loss_fake_val = float(d_loss_fake)
    
                # average discriminator losses over real and fake
                d_losses.append(0.5 * (d_loss_real_val + d_loss_fake_val))
    
                # --- Train generator via combined model ---
                # Generator tries to: make discriminator output "1" on (X, Y_pred) AND minimize MSE to Y_batch
                trick_labels = tf.ones((x_batch.shape[0], 1), dtype=np.float32)
                # train_on_batch(input, targets)
                # combined expects inputs: x_batch and outputs: [real/fake label, y_true]
                # so targets are [ones, y_batch]
                combined_loss = combined.train_on_batch(x_batch, [trick_labels, y_batch])
                # print("combined_loss (raw):", combined_loss)
                # print("combined.metrics_names:", combined.metrics_names)
                
                # combined.train_on_batch returns a list: [total_loss, disc_loss, recon_loss, ... metrics ...]
                # Save total loss
                if isinstance(combined_loss, (list, tuple)):
                    g_losses.append(float(combined_loss[0]))
                else:
                    g_losses.append(float(combined_loss))
                    
    
            # end epoch
            epoch_len = len(d_losses) if len(d_losses) > 0 else 1
            mean_d_loss = np.mean(d_losses) # mean disc loss over whole epoch
            mean_g_loss = np.mean(g_losses) # mean gen loss over whole epoch
            #epoch_time = time.time() - epoch_start
    
            if verbose:
                print(f"Epoch {epoch}/{gan_epochs} — d_loss: {mean_d_loss:.6f}, g_loss: {mean_g_loss:.6f}")
            
            # Save the model every 15 epochs
            if (epoch + 1) % 15 == 0:
                checkpoint_dir = './training_checkpoints'
                checkpoint_prefix = os.path.join(checkpoint_dir, "ckpt")
                checkpoint = tf.train.Checkpoint(generator_optimizer=generator_optimizer,
                    discriminator_optimizer=discriminator_optimizer,
                    generator=gen,
                    discriminator=disc)
                checkpoint.save(file_prefix = checkpoint_prefix)
      
        # End of GAN training for this fold
        # Evaluate generator on held test set
        test_pred = gen.predict(X_test, verbose=0)
        test_mse = np.mean(np.square(test_pred - Y_test))
        test_mae = np.mean(np.abs(test_pred - Y_test))
        print(f"\nFold {held} final generator test MSE: {test_mse:.6f}, MAE: {test_mae:.6f}")
        
        # ---- Plot example signals ----
        plot_real_vs_generated(
            Y_true=Y_test,
            Y_pred=test_pred,
            window_idx=0,      # pick any window
            feature_idx=0,     # pick any output channel
            title=f"Held subject {held} — Output feature 0"
        )
    
        all_results.append({
            #"held": held,
            #"pretrain_mae": float(pre_mae),
            "final_test_mse": float(test_mse),
            "final_test_mae": float(test_mae)
        })
    
        print(f"Fold {held} completed")
        
    # Summary
    print("\nLOSO+GAN Summary:")
    for res in all_results:
        print(f"final_mae: {res['final_test_mae']:.4f}")
    
    mean_final_mae = np.mean([r['final_test_mae'] for r in all_results])
    print(f"\nOverall final MAE across folds: {mean_final_mae:.4f}")
    return all_results
    
    
results = run_loso_gan(subjects_data, inputs, outputs)