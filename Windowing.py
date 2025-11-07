from scipy.signal.windows import blackman
import numpy as np
from Feature_Extraction import compute_phase_angles


"""
Psuedocode:
    Input: 
        - Time-series data array D
        - Window size N

    Output: List F containing feature vectors for each segment

    Method: 
    - Create a Blackman window W of size N
    - Initialize an empty list F to store feature vectors for each segment

    - For i = 0 to (length(D) - N) with a step size of N:
        - Extract a segment S from D [ i: i + N ]
        - Multiply S with W element-wise to get S_windowed
        - Compute features f from s_windowed, append f to F

return list F containing feature vectors for each segment
    
"""
    
# def Blackman_Windowing(timeSeriesData, WindowSize): ## https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.windows.blackman.html
#         # 50-sample window to represent 5 s (He and Jin, 2008; Hao, 2021; Liu et al., 2021; Hatamikia et al., 2014) of activity with 25% overlap
#     WindowSize = 50 ## this is the default they used in the paper
#     F = [] ## List containing feateure vectors for each segment
#     blackmanWindow = blackman(WindowSize - 1)
#     i = 0
#     while (i < (len(timeSeriesData) - WindowSize)):
#         ## implement
#         segment = timeSeriesData[i: i + WindowSize]
#         S_windowed = segment * blackmanWindow
#         ## TODO: Compute features (f) from s_windowed and append to F
        
#         i += WindowSize
#     return F #List containing feature vectors for each segment


def blackman_window(input_signal, window_size=50, overlap=12):
    """
    Implements Algorithm 1 (Blackman Windowing and Segmentation)
    described in the Frontiers in Physiology paper.

    Parameters
    ----------
    input_signal : np.ndarray
        Time-series data array (T, C) — T samples × C channels.
    window_size : int, default = 50
        Size N of the Blackman window (per paper: 50 samples ≈ 5 s).
    overlap : int, default = 12
        Number of overlapping samples between consecutive windows
        (25 % of window_size ≈ 12 for N = 50).

    Returns
    -------
    F : list[np.ndarray]
        List of feature vectors (one per window).
    """

    # Handle both (T, C) and (T,) inputs
    if input_signal.ndim == 1:
        input_signal = input_signal[:, np.newaxis]
    n_samples, n_channels = input_signal.shape

    # Step between window starts
    step = window_size - overlap

    # Create the Blackman window W (size N)
    W = blackman(window_size)[:, np.newaxis]   # (N, 1)

    # Initialize output list F (feature vectors)
    F = []

    # Slide the window across the signal
    for start in range(0, n_samples - window_size + 1, step):
        end = start + window_size

        # Extract segment S from D[i : i + N]
        S = input_signal[start:end, :]          # (N, C)

        # Multiply S with W element-wise → S_windowed
        S_windowed = S * W                      # (N, C)

        # --- Compute features f from S_windowed ---
        # Here: basic statistical features per channel
        f = S_windowed
        # phase_angles = compute_phase_angles(S_windowed)
        # compute_phase_angles(S_windowed)
        # return
        # mean_feat = np.mean(S_windowed, axis=0)
        # std_feat  = np.std(S_windowed,  axis=0)
        # max_feat  = np.max(S_windowed,  axis=0)
        # min_feat  = np.min(S_windowed,  axis=0)

        # Concatenate into a single feature vector
        # f = np.concatenate([mean_feat, std_feat, max_feat, min_feat])

        # Append f to F
        F.append(f)

    return np.array(F)
