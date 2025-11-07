import numpy as np
import matplotlib.pyplot as plt

def compute_phase_angles(data):
    ## compute FFT of accelerometer data X, Y, Z
    reshaped = data.reshape((data.shape[0], data.shape[1] // 3, 3)) ## reshaped = (window_len, sensor_i, (x, y, z))
    # print(f"Shape of reshaped: {reshaped.shape}")
    all_phase_features = []
    for i in range(reshaped.shape[1]): # i -> # of sensors (12)
        fftX = np.fft.fft(reshaped[:, i, 0])
        fftY = np.fft.fft(reshaped[:, i, 1])
        fftZ = np.fft.fft(reshaped[:, i, 2])
        # Compute relative phase angles (complex-safe)
        phi_xy = np.angle(fftY * np.conj(fftX)) #np.arctan2(fftY, fftX)
        phi_xz = np.angle(fftZ * np.conj(fftX)) #np.arctan2(fftZ, fftX)
        phi_yz = np.angle(fftZ * np.conj(fftY)) #np.arctan2(fftZ, fftY)

        # Summarize or concatenate phase features
        # (e.g. mean/std of each across the frequency spectrum)
        f = np.array([
            np.mean(phi_xy), np.std(phi_xy),
            np.mean(phi_xz), np.std(phi_xz),
            np.mean(phi_yz), np.std(phi_yz)
        ])
        all_phase_features.append(f)
    plot_phase_angles(np.array(all_phase_features))
    # return all_phase_features

def plot_phase_angles(phase_angles):
    print(f"phase features shape: {phase_angles.shape}")
    # plt.plot()