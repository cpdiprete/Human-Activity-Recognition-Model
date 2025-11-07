from scipy.signal import butter, lfilter, sosfilt, sosfiltfilt

def Butterworth_filter(input_signal, fs=30):
    fc_hz = .1 * 0.5 * fs  # fc = 0.1 * (fs/2) = 0.05*fs
    
    sos = butter(N=3, Wn=fc_hz, btype='low', fs=fs, output='sos')
    filtered = sosfiltfilt(sos, input_signal, axis=0)
    return filtered

    
    