# builtin library
import os

# local library
import util

# third party library
import pybamm
import numpy as np
import liionpack as lp


if __name__ == "__main__":
    # Battery mode preset
    RELAX = "RLX"
    CHARGE = "CHG"
    DISCHARGE = "DIS"

    #physical constants
    HOUR_TO_SEC = 3600                  # [s] 1 hour to seconds conversion factor
    AMBIENT_TEMPERATURE = 298.15        # [K] Ambient temperature for the simulation

    # BMS parameters
    CAP_PERCENTAGE = 1.0                # [0-1] Battery capacity percentage for SOH calculation
    Q_NOMINAL = 5.0 * HOUR_TO_SEC       # [A.s] Nominal battery capacity
    SOC_INIT = 0.85                     # [0-1] Initial state of charge
    SOP_INIT = 200
    DEG_RATE = 0.998                    # [0-1] Battery degradation rate per cycle

    # current threshold preset
    CURRENT_RELAX = 0.05                # [A]    Current threshold for relaxation mode
    CURRENT_CHARGE = 0.1                # [A]    Current threshold for charge mode
    CURRENT_DISCHARGE = -0.1            # [A]    Current threshold for discharge mode
    CHARGE_CONTROL_THRESHOLD = 4.1      # [V]    Voltage threshold for charge control (to prevent overcharging)

    # voltage hysteresis threshold
    HYSTERESIS_CURRENT = 0.1            # [A] Current threshold for voltage hysteresis control
    HYSTERESIS_VOLTAGE = 0.1            # [V] Voltage hysteresis for OCV measurement

    # multiple cell configuration
    BAT_SERIAL = 1                      # Number of battery cells in series
    BAT_PARALLEL = 1                    # Number of battery cells in parallel
    BAT_NUM = BAT_SERIAL * BAT_PARALLEL # Total number of battery cells

    # need to load initial data
    #drive_cycle = util.create_drivecycle(degradation=True, charge_cnt=0)

    # load data for Battery Management System (BMS)
    soc_ocv = util.load_data("ocv_soc.csv", "table")                             # Load SOC-OCV mapping data
    battery_resistances = util.load_data("soc_r.csv", "table")                   # Load battery resistances
    resistance_base = util.load_data("resistance_base.csv", "table")             # Load base resistance for resistance tracking
    temp_coeff_table = util.load_data("thermal_coefficient.csv", "table")        # Load temperature coefficient for resistance tracking
    ocv_soc_temp_table = util.create_ocv_model()

    # Set up the battery model and simulation parameters
    battery_parameters = pybamm.ParameterValues("Chen2020")
    battery_parameters.update({"Electrode width [m]": 1.58 * CAP_PERCENTAGE, 
                               "Initial temperature [K]": AMBIENT_TEMPERATURE,
                               "Ambient temperature [K]": AMBIENT_TEMPERATURE,
                               "Nominal cell capacity [A.h]": 5.0 * CAP_PERCENTAGE}, check_already_exists=False)
    battery_parameters["Current function [A]"] = "[input]"

    simulation_function = util.degradation_simulation
    netlist = lp.setup_circuit(Np=BAT_PARALLEL, Ns=BAT_SERIAL, Rb=1.5e-3, Rc=1e-2, Ri=5e-2, V=4.0, I=5.0)

    lp_solver = lp.CasadiManager()
    lp_solver.dt = 0.1
    lp_solver.global_step = 0
    lp_solver.terminations = [[]]
    lp_solver.step_types = ["current"]
    
    drive_cycle2 = util.create_drivecycle2(degradation=True, charge_cnt=1)
    drive_cycle3 = util.create_drivecycle3(degradation=True, charge_cnt=1)
    drive_cycle = np.concatenate([np.repeat(drive_cycle3["current_A"].to_numpy(dtype=np.float32) * 5, 10),
                                np.repeat(drive_cycle2["current_A"].to_numpy(dtype=np.float32) * 50, 15)])
    
    lp_solver.protocol_steps = [drive_cycle]
    lp_solver.solve(netlist, sim_func=simulation_function, parameter_values=battery_parameters, inputs=None, output_variables=None, initial_soc=SOC_INIT, nproc=24, setup_only=True)

    bms_logging_variables = ['Time', 
                             'SOC', 
                             'SOH', 
                             'alpha', 
                             'OCV', 
                             'resistance', 
                             'current', 
                             'voltage', 
                             'res_n', 
                             'res_o']

    simulation_logging_variables   = [ 'C-rate',
                                        'Power [W]',
                                        'Terminal power [W]',
                                        'Current [A]',
                                        'Voltage [V]',
                                        'Discharge capacity [A.h]',
                                        'Discharge energy [W.h]',
                                        'Battery voltage [V]',
                                        'Surface open-circuit voltage [V]',
                                        'Battery open-circuit voltage [V]',
                                        'Resistance [Ohm]',
                                        'Ambient temperature [K]',
                                        'X-averaged cell temperature [K]',
                                        'Volume-averaged cell temperature [K]',
                                        'Volume-averaged ambient temperature [K]',
                                        'Total lithium capacity [A.h]',
                                        "Total lithium lost [mol]"]

    #Initialize battery state variables
    time = 1                                                                # [s]       Current timestep
    dt = np.zeros((BAT_NUM), dtype=np.int32)                                # [s]       Previous timestep
    cap_time = np.zeros((BAT_NUM), dtype=np.int32)                          # [s]       Duration time in current mode
    transition_time = np.zeros((BAT_NUM), dtype=np.int32)                   # [s]       Mode transition time for time based hysteresis control

    soc_1 = np.full((BAT_NUM), SOC_INIT, dtype=np.float32)                  # [0-1]     Previous step state of charge
    soc_0 = np.full((BAT_NUM), SOC_INIT, dtype=np.float32)                  # [0-1]     OCV estimated state of charge

    mode = np.full((BAT_NUM), CHARGE, dtype=object)                         # Current step battery mode
    mode_prev = np.full((BAT_NUM), CHARGE, dtype=object)                    # Previous step battery mode


    #Input of the BMS, need to be updated according to the drive cycle and measurement noise
    current_acc = np.zeros((BAT_NUM), dtype=np.float32)                     # [A]       Accumulated current for integration
    voltage_acc = np.zeros((BAT_NUM), dtype=np.float32)                     # [V]       Accumulated voltage for integration
    temperature_acc = np.zeros((BAT_NUM), dtype=np.float32)                 # [K]       Accumulated temperature for integration

    current = np.zeros((BAT_NUM), dtype=np.float32)                         # [A]       Current step integrated current value
    voltage = np.zeros((BAT_NUM), dtype=np.float32)                         # [V]       Current step integrated voltage value
    temperature = np.full((BAT_NUM), AMBIENT_TEMPERATURE, dtype=np.float32) # [K]       Current step integrated temperature in Kelvin (initialized to ambient temperature)
    current_prev = np.zeros((BAT_NUM), dtype=np.float32)                    # [A]       Previous step integrated current value
    voltage_prev = np.zeros((BAT_NUM), dtype=np.float32)                    # [V]       Previous step integrated voltage value
    voltage_hysteresis = np.zeros((BAT_NUM), dtype=np.float32)              # [V]       Voltage at mode transition for hysteresis
    
    duration_discharge = np.zeros((BAT_NUM), dtype=np.int16)                # [s]       Duration of discharging
    duration_relaxation = np.zeros((BAT_NUM), dtype=np.int16)               # [s]       Duration of relaxation
    
    resistance = np.zeros((BAT_NUM), dtype=np.float32)                      # [Ohm]     Current battery resistance
    resistance_acc = np.zeros((BAT_NUM), dtype=np.float32)                  # [Ohm]     Accumulated resistance for Averaging resistance
    resistance_new = np.zeros((BAT_NUM), dtype=np.float32)                  # [Ohm]     Resistance from resistance tracking
    resistance_old = np.zeros((BAT_NUM), dtype=np.float32)                  # [Ohm]     Resistance from the base table

    ocv = np.zeros((BAT_NUM), dtype=np.float32)                             # [V]       Open circuit voltage (Estimated from voltage and current)

    Q_acc = np.zeros((BAT_NUM), dtype=np.float32)                           # [A.s]      Accumulated battery capacity for Averaging Q_max estimation values
    passed_Q = np.zeros((BAT_NUM), dtype=np.float32)                        # [A.s]      Current passed charge amount
    used_Q = np.zeros((BAT_NUM), dtype=np.float32)                          # [A.s]      Current used charge amount
    charged_Q = np.zeros((BAT_NUM), dtype=np.float32)                       # [A.s]      Current charged charge amount

    battery_cycle_cnt = np.zeros((BAT_NUM), dtype=np.int16)                 # [count]    Battery charging cycle count
    Qmax_calibration_step_cnt = np.zeros((BAT_NUM), dtype=np.int16)         # [count]    Counter for averaging Q_max 
    resistance_calibration_step_cnt = np.zeros((BAT_NUM), dtype=np.int16)   # [count]    Resistance averaging counter

    Qmax_update_flag = np.full((BAT_NUM), False, dtype=np.bool_)            #[bool] Flag to enable/disable Q_max update
    ocv_based_update_flag = np.full((BAT_NUM), False, dtype=np.bool_)       #[bool] Flag to enable/disable OCV Based update (Is stable enough for OCV measurement)

    # output variables
    soc = np.full((BAT_NUM), SOC_INIT, dtype=np.float32)                        # [0-1]     Current state of charge  (SOC)
    Q_max = np.full((BAT_NUM), Q_NOMINAL, dtype=np.float32)                     # [A.s]     Maximum battery capacity (SOH)
    resistance_calibration_factor = np.full((BAT_NUM), 1.0, dtype=np.float32)   # [0-1]     coefficient for internal resistance calibration, initialized to 1.0
    solution = None

    #Initialize result log csv file
    print("=" * 70)
    print("Initialize log file.")

    #Initialize SOC, SOH log
    for idx in range(BAT_NUM):
        SIMULATION_DATA_LOG = os.path.join("./", "tmp/rt", f"cell_{idx+1}_log_RMC_F.csv")
        BMS_RESULT_LOG = os.path.join("./", "tmp/rt", f"result_battery_{idx+1}_RMC_F.csv")
        if not os.path.exists(BMS_RESULT_LOG):
            with open(BMS_RESULT_LOG, "w+") as log:
                log.write("" + ",".join(bms_logging_variables) + "\n")
        if not os.path.exists(SIMULATION_DATA_LOG):
            with open(SIMULATION_DATA_LOG, "w+") as log:
                log.write("Time," + ",".join(simulation_logging_variables) + ",SOC\n")

    print("=" * 70)
    print("Initialize log file done.")

    print("=" * 70)
    print("Fuel Gauge Start.")

    soc_error = 0.0
    result_logs = []
    data_logs = []
    for idx in range(BAT_NUM):
        SIMULATION_DATA_LOG = os.path.join("./", "tmp/rt", f"cell_{idx+1}_log_RMC_F.csv")
        BMS_RESULT_LOG = os.path.join("./", "tmp/rt", f"result_battery_{idx+1}_RMC_F.csv")
        data_log = open(SIMULATION_DATA_LOG, "a+")
        result_log = open(BMS_RESULT_LOG, "a+")
        data_logs.append(data_log)
        result_logs.append(result_log)

    vlims_ok = True
    skip_vcheck = True
    for load in lp_solver.protocol_steps[0]:
        lp_solver.protocol_steps[0][time - 1] = util.get_cccv(load, voltage_acc[0], current_acc[0])
        vlims_ok = lp_solver._step(time - 1, lp_solver.protocol_steps[0], 0.0, "current", None, skip_vcheck)
        
        skip_vcheck = False
        if vlims_ok:
            lp_solver.global_step += 1
        else:
            break

        solutions = lp_solver.actors[0].step_solutions
        for idx, solution in enumerate(solutions):
            # add noise to the measurement
            current_acc[idx] = -util.add_noise(solution["Current [A]"].entries[-1], noise_level=0.01)
            voltage_acc[idx] = util.add_noise(solution["Voltage [V]"].entries[-1], noise_level=0.01)
            temperature_acc[idx] = util.add_noise(solution["X-averaged cell temperature [K]"].entries[-1], noise_level=0.01)

            # current_tmp[idx] = -solution["Current [A]"].entries[-1]
            # voltage_tmp[idx] = solution["Voltage [V]"].entries[-1]
            # temperature_tmp[idx] = solution["X-averaged cell temperature [K]"].entries[-1]
            
            voltage[idx] += voltage_acc[idx]
            current[idx] += current_acc[idx]
            temperature[idx] += temperature_acc[idx]
            # # quantize ADC input
            # current[idx] = util.quantize(current[idx], -4.5, 8.5, 12)
            # voltage[idx] = util.quantize(voltage[idx], 2.33, 4.37, 12)
            # temperature[idx] = util.quantize(temperature[idx], 224.15, 332.15, 12)

            # # dequantize ADC output
            # current[idx] = util.dequantize(current[idx], -4.5, 8.5, 12)
            # voltage[idx] = util.dequantize(voltage[idx], 2.33, 4.37, 12)
            # temperature[idx] = util.dequantize(temperature[idx], 224.15, 332.15, 12)

            # current[idx] = -solution["Current [A]"].entries[-1]
            # voltage[idx] = solution["Voltage [V]"].entries[-1]
            # temperature[idx] = solution["X-averaged cell temperature [K]"].entries[-1]

            # ======================================================================== BMS start ========================================================================

            # mode check and update
            if mode[idx] == RELAX :
                integrate_num = 100
            else:
                integrate_num = 10
            if time % integrate_num == 0:
                current[idx] = current[idx] / integrate_num
                voltage[idx] = voltage[idx] / integrate_num
                temperature[idx] = temperature[idx] / integrate_num
                if mode[idx] == RELAX:
                    hysteresis_condition = abs(voltage[idx] - voltage_hysteresis[idx]) > HYSTERESIS_VOLTAGE and transition_time[idx] > 30
                    if abs(current[idx]) < CURRENT_RELAX:
                        ocv_based_update_flag[idx] = True
                        mode[idx] = RELAX
                    elif current[idx] > CURRENT_CHARGE:
                        if hysteresis_condition:
                            mode[idx] = CHARGE
                        else:
                            ocv_based_update_flag[idx] = False
                            mode[idx] = RELAX
                    elif current[idx] < CURRENT_DISCHARGE:
                        if hysteresis_condition:
                            mode[idx] = DISCHARGE
                        else :
                            ocv_based_update_flag[idx] = False
                            mode[idx] = RELAX
                else:
                    if abs(current[idx]) < CURRENT_RELAX:
                        voltage_hysteresis[idx] = voltage[idx]
                        ocv_based_update_flag[idx] = True
                        mode[idx] = RELAX
                    elif current[idx] > CURRENT_CHARGE:
                        mode[idx] = CHARGE
                    elif current[idx] < CURRENT_DISCHARGE:
                        mode[idx] = DISCHARGE
                if mode[idx] != mode_prev[idx]:
                    transition_time[idx] = 0
                else:
                    transition_time[idx] += 10
                    
                # control divergence according to mode
                if mode[idx] == RELAX:
                    if time == 312990:
                        print(f"Relax mode: Time {time / 10}s, SOC: {soc[idx]:.2f}, Voltage: {voltage[idx]:.2f}V, Current: {current[idx]:.2f}A")
                    if mode_prev[idx] == RELAX :
                        duration_relaxation[idx] += 1
                    else :
                        duration_relaxation[idx] = 0

                    dVdt = voltage[idx] - voltage_prev[idx]

                    # ocv measurement
                    if dVdt < 4e-6  and duration_relaxation[idx] > 30 * 60 and ocv_based_update_flag[idx]:
                        
                        ocv_tmp = voltage[idx]
                        soc_tmp = util.interpolate_table(soc_ocv, ocv_tmp, 0, 1)
                        temp_int = (util.interpolate_table(resistance_base, soc_tmp, 0.103, 0.0416)) * (temperature[idx] - 273.15)
                        resistance[idx] = (util.interpolate_table(resistance_base, soc_tmp, 0.103, 0.0416)) * np.exp(temp_int)
                        ocv[idx] = voltage[idx] - resistance[idx] * current[idx] * resistance_calibration_factor[idx]
                        #- (soc[idx] * 0.0027 + 0.002)
                        # ocv based soc update
                        soc_0[idx] = util.interpolate_table(soc_ocv, ocv[idx], 0, 1)
                        passed_Q[idx] = 0.0
                        
                        # SOH update
                        deepRLX = dVdt < 4e-6 or duration_relaxation[idx] > 5.5 * 60 * 60
                        if  313.15 > temperature[idx] > 283.15 and (voltage[idx] > 3.8 or voltage[idx] < 3.737) and deepRLX:
                            if Qmax_update_flag[idx]:
                                dt[idx] = time // 10 - cap_time[idx]
                                dSOC = soc_1[idx] - soc_0[idx]
                                if dSOC > 0.37:
                                    Q_acc[idx] += used_Q[idx] / -dSOC
                                    Qmax_calibration_step_cnt[idx] += 1
                                    if Qmax_calibration_step_cnt[idx] == 60:
                                        Qmax_calibration_step_cnt[idx] = 0
                                        alpha_ema = min(0.12, dt[idx] * 1e-6)
                                        Q_acc[idx] = Q_acc[idx] / 60
                                        Q_max[idx] = Q_max[idx] * (1 - alpha_ema) + Q_acc[idx] * alpha_ema
                                        Q_acc[idx] = 0.0
                                        cap_time[idx] = time // 10
                            else:
                                soc_1[idx] = soc_0[idx]
                                used_Q[idx] = 0.0
                                Qmax_update_flag[idx] = True

                elif mode[idx] == CHARGE:
                    # check battery charge cycle
                    if soc[idx] >= 0.8:
                        Qmax_update_flag[idx] = False
                    charged_Q[idx] += current[idx]

                    if charged_Q[idx] > Q_NOMINAL and voltage[idx] >= CHARGE_CONTROL_THRESHOLD and voltage_prev[idx] < CHARGE_CONTROL_THRESHOLD:
                        battery_cycle_cnt[idx] += 1
                        charged_Q[idx] = 0.0
                        Q_max[idx] = Q_max[idx] * DEG_RATE

                elif mode[idx] == DISCHARGE:
                    if mode_prev[idx] == DISCHARGE :
                        duration_discharge[idx] += 1
                    else :
                        duration_discharge[idx] = 0

                    if 0.81 >= soc[idx] >= 0.19 and duration_discharge[idx] > 300:
                        dV = voltage[idx] - ocv_soc_temp_table(temperature[idx], soc[idx])
                        resistance_acc[idx] += dV / current[idx]
                        resistance_calibration_step_cnt[idx] += 1
                        if (int(soc[idx] * 100) % 10) == 0 and resistance_calibration_step_cnt[idx] == 50:
                            resistance_acc[idx] /= resistance_calibration_step_cnt[idx]
                            resistance_new[0] = resistance_acc[idx] / np.exp(util.interpolate_table(temp_coeff_table, soc[idx], 0.0, 0.0) * temperature[idx])
                            resistance_old[0] = util.interpolate_table(resistance_base, soc[idx], 0.103, 0.0416)
                            resistance_new[0] = np.clip(resistance_new[0], resistance_old[0] * 0.5, resistance_old[0] * 5)
                            resistance_calibration_factor[idx] = resistance_new[0] / resistance_old[0]
                        elif (int(soc[idx] * 100) % 10) != 0:
                            resistance_calibration_step_cnt[idx] = 0
                            resistance_acc[idx] = 0.0
                    else:
                        resistance_calibration_step_cnt[idx] = 0
                        resistance_acc[idx] = 0.0
                else:
                    print ("Invalid mode: ", mode[idx])
                    break

                used_Q[idx] += current[idx]
                passed_Q[idx] += current[idx]
                soc[idx] = soc_0[idx] + passed_Q[idx] / Q_max[idx]
                voltage_prev[idx] = voltage[idx]
                current_prev[idx] = current[idx]
                mode_prev[idx] = mode[idx]
                temperature[idx] = 0.0
                current[idx] = 0.0
                voltage[idx] = 0.0

            # ======================================================================== BMS end ========================================================================

                # Update the battery model with the new parameters
                log_row = []
                for var in simulation_logging_variables:
                    log_row.append(f"{solution[var].data[0]}")
                soc_true = SOC_INIT - solution['Discharge capacity [A.h]'].data[0] * HOUR_TO_SEC / (Q_NOMINAL * CAP_PERCENTAGE)
                
                # logging SOC and SOH
                result_logs[idx].write(f"{time},{soc[idx]},{Q_max[idx] / Q_NOMINAL},{resistance_calibration_factor[idx]},{ocv[idx]},{resistance[idx]},{current_prev[idx]},{voltage_prev[idx]},{resistance_new[0]}, {resistance_old[0]}\n")
                data_logs[idx].write(f"{time}, {','.join(log_row)},{soc_true}\n")

                soc_error += (soc[idx] - soc_true) ** 2
                result_logs[idx].flush()
                data_logs[idx].flush()
        time += 1
    print("=" * 70)
    print("Fuel Gauge Done.")
    print(f"SOC_ERR_MSE: {soc_error / len(drive_cycle)}")

    for data_log, result_log in zip(data_logs, result_logs):
        data_log.close()
        result_log.close()