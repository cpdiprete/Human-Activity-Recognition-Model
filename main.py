import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import Preprocessing
import Windowing
from Feature_Extraction import compute_phase_angles


def getADLdataframe(folder, file_name):
    if file_name.lower().endswith(".dat") and ("adl" in file_name.lower()):
        fpath = os.path.join(folder, file_name)
        try:
            df = pd.read_csv(fpath, sep=r"\s+", header=None, na_values=["NaN", "nan", "null", ""])
            df = df.apply(pd.to_numeric, errors="coerce")
            df = pd.read_csv(fpath, sep=r"\s+", header=None, na_values="NaN")
            nan_fraction = df.isna().mean().mean()
            # print(f"Fraction of NaNs: {nan_fraction:.3f}")
            df = df.interpolate(method='linear', limit_direction='both', axis=0)
            df = df.fillna(method='bfill').fillna(method='ffill')
            return df
        except Exception as e:
            print(f"Couldn't read from file in getADLdataframe, got exception={e}")
def getDrilldataframe(folder, file_name):
    if file_name.lower().endswith(".dat") and ("drill" in file_name.lower()):
        fpath = os.path.join(folder, file_name)
        try:
            df = pd.read_csv(fpath, sep=r"\s+", header=None, na_values="NaN")
            return df
    
        except Exception as e:
            print(f"Couldn't read from file in getDrilldataframe, got exception={e}")

def getTotalLocomotionCounts(folder):
    count = tot_unlabeled = tot_lie = tot_standing = tot_walk = tot_sit = 0 
    for fname in os.listdir(folder):
        data = getADLdataframe(folder, fname)
        # data = getDrilldataframe(folder, fname)
        if (not (data is None)):
            count += 1
            unlabeled_count = (data.iloc[:, 243] == 0).sum()
            stand_count = (data.iloc[:, 243] == 1).sum()
            walk_count = (data.iloc[:, 243] == 2).sum()
            sit_count = (data.iloc[:, 243] == 4).sum()
            lie_count = (data.iloc[:, 243] == 5).sum()
            
            tot_unlabeled += unlabeled_count
            tot_standing += stand_count
            tot_walk += walk_count
            tot_sit += sit_count
            tot_lie += lie_count
                
    tot_samples = tot_unlabeled + tot_standing + tot_walk + tot_sit + tot_lie
    
    print(f"Total number of overall samples: {tot_samples}")
    
    # print(f"Total number of unlabeled samples: {tot_unlabeled}")
    # print(f"Total number of standing samples: {tot_standing}")
    # print(f"Total number of walking samples: {tot_walk}")
    # print(f"Total number of sitting samples: {tot_sit}")
    # print(f"Total number of lie samples: {tot_lie}")
    # print("--------------------------------------------------------------")
    # print(f"Number of files: {count}")
    # print("--------------------------------------------------------------")
    # print(f"{round(tot_unlabeled / tot_samples * 100, 2)} % are unlabeled")
    
    # print(f"{round(tot_standing / tot_samples * 100, 2)} % are standing")
    # print(f"{round(tot_walk / tot_samples * 100, 2)} % are walking")
    # print(f"{round(tot_sit / tot_samples* 100, 2)} % are sitting")
    # print(f"{round(tot_lie / tot_samples* 100, 2)} % are lying down")



def Data_Splitting(folder):
    """
    - Columns: [1-251]
    - Attribute/sensor collumns [0:243]
        - 1-37 are acceleromotors
        - 37-134 are intertial measurmeents
    
    - Label Columnns: [243:250]
    - 
    """
    for fname in os.listdir(folder):
        data = getADLdataframe(folder, fname)
        # accelerometer = np.zeros((data.shape[0], 37))
        if not (data is None):
            # print(data.shape)
            acc_body = get_accelorometer_splits(data)
            return acc_body
            # accelerometer_body = data.iloc[:, 1:37]
            # inertial_measurements = data.iloc[:, 37:134]
            # accelerometer_items = data.iloc[:, 134:194]
            # Reed_Switches = data.iloc[:, 194:207]
            # more_accelerometers_for_items = data.iloc[:, 207:231]
            # location_tag = data.iloc[:, 231:243]
            # label_cols = data.iloc[:, 243::]
            
            # all_accelerometer = pd.concat([accelerometer_body, accelerometer_items, more_accelerometers_for_items], axis=1) 
            # print(all_accelerometer.shape)
            # return all_accelerometer
        
def get_accelorometer_splits(data):
    return data.iloc[:, 1:37]
    
            
# def plot_accelerometer(accelerometer_array):
def test_butterworth_filter(data):
        print(f"Testing butterworth filter with input of shape: {data.shape}")
        original_signal = data
        first_col = original_signal.iloc[:, 0]
        second_col = original_signal.iloc[:, 1]
        plt.figure(figsize=(15, 8))
        # print(single_col)
        # plt.plot(original_signal)
        plt.plot(first_col, label='raw_data')
        # plt.plot(second_col)
        filtered_signal = Preprocessing.Butterworth_filter(data.to_numpy(), fs=30)
        filtered_col = filtered_signal[:, 0]
        print(f"Filtered_col = {filtered_col[0:20]}")
        # plt.plot(filtered_col)
        plt.plot(filtered_col, label='Butter_filtered')
        plt.legend()
        plt.show()
        
        print("completed test")
    




if __name__ == "__main__":
    print("Calvin did this")
    # getTotalLocomotionCounts()
    folder_path = "OpportunityUCIDataset/dataset"
    single_body_accelorometer_data = Data_Splitting(folder=folder_path)
    filtered_signal = Preprocessing.Butterworth_filter(single_body_accelorometer_data.to_numpy(), fs=30)
    windowed = Windowing.blackman_window(filtered_signal)
    print(f"Filtered Signal Shape: {filtered_signal.shape}")
    print(f"returned blackman windowed shape: {windowed.shape}")
    
    
    ## ----- Graphing fucntions -------
    # test_butterworth_filter(single_body_accelorometer_data)
    
    
    # ---------------------------------------------------------------------------------------------------------
    # single_accelorometer_data = Data_Splitting(folder=folder_path)
    # filtered_signal = Preprocessing.Butterworth_filter(single_accelorometer_data.to_numpy(), fs=30)
    # windowed = Windowing.blackman_window(filtered_signal)
    # print(f"Filtered Signal Shape: {filtered_signal.shape}")
    # print(f"returned blackman windowed shape: {windowed.shape}")
    