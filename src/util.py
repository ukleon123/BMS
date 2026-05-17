import os
import numpy as np
import pandas as pd

import pybamm
import liionpack as lp
from scipy.interpolate import LinearNDInterpolator


def create_ocv_model():
    temps = [273.15, 278.15, 283.15, 288.15, 293.15, 298.15, 303.15, 308.15, 313.15, 318.15, 323.15]
    dfs = [pd.read_csv(f"./data/table/temperature/{temp}.csv") for temp in temps]
    points = []       # [온도, SOC] 좌표를 담을 리스트
    ocv_values = []   # 해당 좌표의 OCV 값을 담을 리스트

    for df, temp in zip(dfs, temps):
        for soc, ocv in zip(df['SOC'], df['OCV']):
            points.append([temp, soc])  # 2D 평면상의 (x, y) 좌표처럼 저장
            ocv_values.append(ocv)      # 그때의 높이(z) 값 저장

    points = np.array(points)
    ocv_values = np.array(ocv_values)

    ocv_model = LinearNDInterpolator(points, ocv_values)
    return ocv_model

def load_data(data_path, type):
    """
    Load data from a CSV file.

    Params:
        data_path: The relative path to the data file (CSV).
    Returns:
        The loaded data as a pandas DataFrame, or None if the file was not found.
    """
    base_path = os.path.join(os.getcwd(), "data")
    data_dir = os.path.join(base_path, type, data_path)
    if not os.path.exists(data_dir):
        print(f"Data file {data_path} not found in {data_dir}. Please check the path.")
        return None
    else:
        data = pd.read_csv(data_dir)
    return data

# Adc noise and dequantize implementation
def quantize(value, value_min, value_max, num_bits=16):
    """
    Linear quantization of a signal.

    Params:
        value: The input value (float).
        value_min: The minimum possible value (float).
        value_max: The maximum possible value (float).
        num_bits: The number of bits used for quantization (integer).
    Returns:
        The quantized value (integer).
    """
    quantization_level = 2 ** num_bits
    value_range = value_max - value_min

    return int((value - value_min) / value_range * (quantization_level - 1))

def get_cccv(load, voltage, current, cv_threshold=4.1, voltage_threshold=4.2, current_threshold=-1.4):
    result_load = load
    if load < 0:
            if voltage >= cv_threshold:
                result_load = (voltage - voltage_threshold)  / abs(voltage / current)
            else :
                if load < current_threshold:
                   result_load = current_threshold
    return result_load

def dequantize(value, value_min, value_max, num_bits=16):
    """
    Linear dequantization of a signal.

    Params:
        value: The quantized value (integer).
        value_min: The minimum possible value (float).
        value_max: The maximum possible value (float).
        num_bits: The number of bits used for quantization (integer).
    Returns:
        The dequantized value (float).
    """
    quantization_level = 2 ** num_bits
    value_range = value_max - value_min

    return value_min + (value / (quantization_level - 1)) * value_range

def add_noise(value, noise_level):
    """
    Add Gaussian white noise to a signal.

    Params:
        param value: The input signal (numpy array).
        param noise_level: The standard deviation of the noise to be added.
    Returns:
        The noisy signal (numpy array).
    """
    noise = np.random.normal(0, noise_level)
    return value + noise

# table data interpolation function
def interpolate_table(table, x, min, max):
    return np.interp(x, table.iloc[:, 0].to_numpy()[::-1], table.iloc[:, 1].to_numpy()[::-1], min, max)



def degradation_simulation(parameter_values=None):
    """
    Create a Basic PyBaMM simulation set up for integration with liionpack

    Args:
        parameter_values (pybamm.ParameterValues):
            The default is None.

    Returns:
        sim (pybamm.Simulation):
            A simulation that can be solved individually or passed into the
            liionpack solve method

    """
    # Create the pybamm model
    model = pybamm.lithium_ion.SPMe()

    # Add events to the model
    model = lp.add_events_to_model(model)

    # Set up parameter values
    if parameter_values is None:
        param = pybamm.ParameterValues("ORegan2022")
    else:
        param = parameter_values.copy()

    # Set up solver and simulation
    solver = pybamm.CasadiSolver(mode="safe")
    sim = pybamm.Simulation(
        model=model,
        parameter_values=param,
        solver=solver,
    )
    return sim


def thermal_external(parameter_values=None):
    # Create the pybamm model
    model = pybamm.lithium_ion.SPMe(
        options={
            "calculate heat source for isothermal models": "true",
            "cell geometry": "arbitrary",
            "dimensionality": 0,
            "thermal": "isothermal",
        }
    )

    # Add events to the model
    model = lp.add_events_to_model(model)

    # Set up parameter values
    if parameter_values is None:
        parameter_values = pybamm.ParameterValues("Chen2020")
    else:
        parameter_values = parameter_values.copy()
    # Change the ambient temperature to be an input controlled by the
    # external circuit

    # Set up solver and simulation
    solver = pybamm.CasadiSolver(mode="fast")
    sim = pybamm.Simulation(
        model=model,
        parameter_values=parameter_values,
        solver=solver,
    )
    return sim

def thermal_simulation(parameter_values=None):
    """
    Create a PyBaMM simulation set up for integration with liionpack

    Args:
        parameter_values (pybamm.ParameterValues):
            The default is None.

    Returns:
        sim (pybamm.Simulation):
            A simulation that can be solved individually or passed into the
            liionpack solve method

    """
    # Create the pybamm model
    model = pybamm.lithium_ion.SPMe(
        options={
            "thermal": "lumped",
        }
    )

    # Add events to the model
    model = lp.add_events_to_model(model)

    # Set up parameter values
    if parameter_values is None:
        parameter_values = pybamm.ParameterValues("Chen2020")


    # Set up solver and simulation
    solver = pybamm.CasadiSolver(mode="safe")
    sim = pybamm.Simulation(
        model=model,
        parameter_values=parameter_values,
        solver=solver,
    )
    return sim

def create_drivecycle3(degradation=True, charge_cnt=120):
    loc = "SPME" if degradation else "SPM"
    df_initial = pd.read_csv(os.path.join("data", "load", "unit", loc, "initial_unit.csv"))
    df_discharge = pd.read_csv(os.path.join("data", "load", "unit", loc, "discharge_unit.csv"))
    df_charge = pd.read_csv(os.path.join("data", "load", "unit", loc, "charge_unit.csv"))
    df_relax = pd.read_csv(os.path.join("data", "load", "unit", "relaxation_unit.csv"))
    for _ in range(charge_cnt):
        df_initial = pd.concat([df_initial, df_charge, df_discharge], ignore_index=True)
    df_initial = pd.concat([df_discharge.iloc[:1300], df_relax], ignore_index=True)
    df = pd.concat([df_initial] * 20, ignore_index=True)
    return df

def create_drivecycle2(degradation=True, charge_cnt=120):
    loc = "SPME" if degradation else "SPM"
    df_initial = pd.read_csv(os.path.join("data", "load", "unit", loc, "initial_unit.csv"))
    df_discharge = pd.read_csv(os.path.join("data", "load", "unit", loc, "discharge_unit.csv"))
    df_charge = pd.read_csv(os.path.join("data", "load", "unit", loc, "charge_unit.csv"))
    df_relax = pd.read_csv(os.path.join("data", "load", "unit", "relaxation_unit.csv"))
    for _ in range(charge_cnt):
        df_initial = pd.concat([df_initial, df_charge, df_discharge], ignore_index=True)
    df_initial = pd.concat([df_relax, df_charge[:6000], df_relax.iloc[:10000], df_discharge.iloc[:1500], df_relax], ignore_index=True)
    df = pd.concat([df_initial] * 20, ignore_index=True)
    return df
