import pandas as pd
import matplotlib.pyplot as plt
from src.util import *

if __name__ == "__main__":
    for i in range(1):
        df_ref = pd.read_csv(f"./outputs/cell_{i+1}_log_RMC_F.csv")
        df = pd.read_csv(f"./outputs/log_based_result.csv")
        soc_ref = df_ref["SOC"].to_numpy()
        soc = df["SOC"].to_numpy()
        # error = ((soc - 0.9) ** 2)[31500:].mean()
        # print(f"{error}")
        time = df_ref["Time"].to_numpy()
        plt.plot(time, soc_ref, label=f"PyBaMM{i + 1}")
        #plt.plot(time, drive_cycle, label=f"Drive Cycle")
        plt.plot(time, soc, label=f"Bms{i+1}")
        # plt.plot(time, error, label=f"Error{i+1}")
        # plt.axhline(y=0.9,xmin=0,xmax=1, color='red', linestyle='dotted', label='pybamm')
        # plt.axhline(y=0.92,xmin=0,xmax=1, color='red', linestyle='dotted', label='pybamm')
        plt.legend()
        plt.title("Battery Model - SOC")
        plt.xlabel("Time [s]")
        plt.ylabel("SOC")
        plt.show()