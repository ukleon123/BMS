# builtin library
import os

# local library
import util

# third party library
import numpy as np
import pandas as pd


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
    SOP_INIT = 200                      # [W]   Initial state of power
    DEG_RATE = 0.998                    # [0-1] Battery degradation rate per cycle

    # current threshold preset
    CURRENT_RELAX = 0.05                # [A]    Current threshold for relaxation mode
    CURRENT_CHARGE = 0.1                # [A]    Current threshold for charge mode
    CURRENT_DISCHARGE = -0.1            # [A]    Current threshold for discharge mode
    CHARGE_CONTROL_THRESHOLD = 4.1      # [V]    Voltage threshold for charge control (to prevent overcharging)

    # voltage hysteresis threshold
    HYSTERESIS_CURRENT = 0.1            # [A] Current threshold for voltage hysteresis control
    HYSTERESIS_VOLTAGE = 0.1            # [V] Voltage hysteresis for OCV measurement

    VOLTAGE_MIN = 3.0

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
    soc_ocv_25C_table = util.load_data("298.15.csv", "table/temperature")
    ocv_soc_temp_table = util.create_ocv_model()

    # Set up the battery model and simulation parameters

    bms_logging_variables = ['Time', 
                             'SOC', 
                             'SOH', 
                             'alpha', 
                             'OCV', 
                             'resistance', 
                             'current', 
                             'voltage', 
                             'res_n', 
                             'res_o',
                             'SOP']
    #Initialize battery state variables
    time = 1                                                                # [s]       Current timestep
    dt = 0                                # [s]       Previous timestep
    cap_time = 0                          # [s]       Duration time in current mode
    transition_time = 0                   # [s]       Mode transition time for time based hysteresis control

    soc_1 = SOC_INIT                  # [0-1]     Previous step state of charge
    soc_0 = SOC_INIT                  # [0-1]     OCV estimated state of charge

    mode = CHARGE                         # Current step battery mode
    mode_prev = CHARGE                    # Previous step battery mode


    #Input of the BMS, need to be updated according to the drive cycle and measurement noise
    current_acc = 0                     # [A]       Accumulated current for integration
    voltage_acc = 0                     # [V]       Accumulated voltage for integration
    temperature_acc = 0                 # [K]       Accumulated temperature for integration

    current = 0                         # [A]       Current step integrated current value
    voltage = 0                         # [V]       Current step integrated voltage value
    temperature = AMBIENT_TEMPERATURE # [K]       Current step integrated temperature in Kelvin (initialized to ambient temperature)
    current_prev = 0                    # [A]       Previous step integrated current value
    voltage_prev = 0                    # [V]       Previous step integrated voltage value
    voltage_hysteresis = 0              # [V]       Voltage at mode transition for hysteresis
    
    duration_discharge = 0                # [s]       Duration of discharging
    duration_relaxation = 0               # [s]       Duration of relaxation
    
    resistance = 0.028                     # [Ohm]     Current battery resistance
    resistance_acc = 0                  # [Ohm]     Accumulated resistance for Averaging resistance
    resistance_new = 0                  # [Ohm]     Resistance from resistance tracking
    resistance_old = 0                  # [Ohm]     Resistance from the base table

    ocv = 0                             # [V]       Open circuit voltage (Estimated from voltage and current)
    ocv_acc = 0

    Q_acc = 0                           # [A.s]      Accumulated battery capacity for Averaging Q_max estimation values
    passed_Q = 0                        # [A.s]      Current passed charge amount
    used_Q = 0                          # [A.s]      Current used charge amount
    charged_Q = 0                       # [A.s]      Current charged charge amount

    battery_cycle_cnt = 0                 # [count]    Battery charging cycle count
    ocv_measurement_cnt = 0              # [count]    Counter for averaging OCV measurement
    Qmax_calibration_step_cnt = 0         # [count]    Counter for averaging Q_max 
    resistance_calibration_step_cnt = 0   # [count]    Resistance averaging counter

    Qmax_update_flag = False            #[bool] Flag to enable/disable Q_max update
    ocv_based_update_flag = False       #[bool] Flag to enable/disable OCV Based update (Is stable enough for OCV measurement)

    # output variables
    soc = SOC_INIT                        # [0-1]     Current state of charge  (SOC)
    sop = SOP_INIT                        # [W]       Current State of power   (SOP)
    Q_max = Q_NOMINAL                     # [A.s]     Maximum battery capacity (SOH)
    resistance_calibration_factor = 1.0   # [0-1]     coefficient for internal resistance calibration, initialized to 1.0

    solution = None

    #Initialize simulation log csv file
    sim_data_log = os.path.join("./", "outputs", "cell_1_log_RMC_F.csv")
    sim_data = pd.read_csv(sim_data_log)
    sim_data = sim_data.loc[sim_data.index.repeat(10)].reset_index(drop=True)

    print("=" * 70)
    print("Initialize log file.")

    #Initialize SOC, SOH log
    for idx in range(BAT_NUM):
        BMS_RESULT_LOG = os.path.join("./", "outputs", "log_based_result.csv")
        if not os.path.exists(BMS_RESULT_LOG):
            with open(BMS_RESULT_LOG, "w+") as log:
                log.write("" + ",".join(bms_logging_variables) + "\n")

    print("=" * 70)
    print("Initialize log file done.")

    print("=" * 70)
    print("Fuel Gauge Start.")

    soc_error = 0.0

    BMS_RESULT_LOG = os.path.join("./", "outputs", "log_based_result.csv")
    result_log = open(BMS_RESULT_LOG, "a+")

    for index, solution in sim_data.iterrows():
        # add noise to the measurement
        # current_acc = -util.add_noise(solution["Current [A]"], noise_level=0.01)
        # voltage_acc = util.add_noise(solution["Voltage [V]"], noise_level=0.01)
        # temperature_acc = util.add_noise(solution["X-averaged cell temperature [K]"], noise_level=0.01)

        current_acc = -solution["Current [A]"]
        voltage_acc = solution["Voltage [V]"]
        temperature_acc = solution["X-averaged cell temperature [K]"]
        
        voltage += voltage_acc
        current += current_acc
        temperature += temperature_acc
        # # quantize ADC input
        # current = util.quantize(current, -4.5, 8.5, 12)
        # voltage = util.quantize(voltage, 2.33, 4.37, 12)
        # temperature = util.quantize(temperature, 224.15, 332.15, 12)

        # # dequantize ADC output
        # current = util.dequantize(current, -4.5, 8.5, 12)
        # voltage = util.dequantize(voltage, 2.33, 4.37, 12)
        # temperature = util.dequantize(temperature, 224.15, 332.15, 12)

        # current = -solution["Current [A]"].entries[-1]
        # voltage = solution["Voltage [V]"].entries[-1]
        # temperature = solution["X-averaged cell temperature [K]"].entries[-1]

        # ======================================================================== BMS start ========================================================================

        # mode check and update

        integrate_num = 10
        if time % integrate_num == 0:
            current = current / integrate_num
            voltage = voltage / integrate_num
            temperature = temperature / integrate_num
            if mode == RELAX:
                hysteresis_condition = abs(voltage - voltage_hysteresis) > HYSTERESIS_VOLTAGE and transition_time > 30
                if abs(current) < CURRENT_RELAX:
                    ocv_based_update_flag = True
                    mode = RELAX
                elif current > CURRENT_CHARGE:
                    if hysteresis_condition:
                        mode = CHARGE
                    else:
                        ocv_based_update_flag = False
                        mode = RELAX
                elif current < CURRENT_DISCHARGE:
                    if hysteresis_condition:
                        mode = DISCHARGE
                    else :
                        ocv_based_update_flag = False
                        mode = RELAX
            else:
                if abs(current) < CURRENT_RELAX:
                    voltage_hysteresis = voltage
                    ocv_based_update_flag = True
                    mode = RELAX
                elif current > CURRENT_CHARGE:
                    mode = CHARGE
                elif current < CURRENT_DISCHARGE:
                    mode = DISCHARGE
            if mode != mode_prev:
                transition_time = 0
            else:
                transition_time += integrate_num
                
            # control divergence according to mode
            if mode == RELAX:
                if mode_prev == RELAX :
                    duration_relaxation += 1
                else :
                    duration_relaxation = 0

                dVdt = voltage - voltage_prev

                # ocv measurement
                if dVdt < 4e-6  and duration_relaxation > 30 * 60 and ocv_based_update_flag:
                    
                    ocv_tmp = voltage
                    soc_tmp = util.interpolate_table(soc_ocv, ocv_tmp, 0, 1)
                    temp_int = (util.interpolate_table(resistance_base, soc_tmp, 0.103, 0.0416)) * (temperature - 273.15)
                    resistance = (util.interpolate_table(resistance_base, soc_tmp, 0.103, 0.0416)) * np.exp(temp_int)
                    ocv = voltage - resistance * current * resistance_calibration_factor
                    soc_0 = util.interpolate_table(soc_ocv, ocv, 0, 1)
                    passed_Q = 0.0
                    #- (soc * 0.0027 + 0.002)
                    # ocv based soc update
                    # SOH update
                    deepRLX = dVdt < 4e-6 or duration_relaxation > 5.5 * 60 * 60
                    if  313.15 > temperature > 283.15 and (voltage > 3.8 or voltage < 3.737) and deepRLX:
                        if Qmax_update_flag:
                            dt = time // 10 - cap_time
                            dSOC = soc_1 - soc_0
                            if dSOC > 0.37:
                                Q_acc += used_Q / -dSOC
                                Qmax_calibration_step_cnt += 1
                                if Qmax_calibration_step_cnt == 60:
                                    Qmax_calibration_step_cnt = 0
                                    alpha_ema = min(0.12, dt * 1e-6)
                                    Q_acc = Q_acc / 60
                                    Q_max = Q_max * (1 - alpha_ema) + Q_acc * alpha_ema
                                    Q_acc = 0.0
                                    cap_time = time // 10
                        else:
                            soc_1 = soc_0
                            used_Q = 0.0
                            Qmax_update_flag = True

            elif mode == CHARGE:
                # check battery charge cycle
                if soc >= 0.8:
                    Qmax_update_flag = False
                charged_Q += current

                if charged_Q > Q_NOMINAL and voltage >= CHARGE_CONTROL_THRESHOLD and voltage_prev < CHARGE_CONTROL_THRESHOLD:
                    battery_cycle_cnt += 1
                    charged_Q = 0.0
                    Q_max = Q_max * DEG_RATE

            elif mode == DISCHARGE:
                if mode_prev == DISCHARGE :
                    duration_discharge += 1
                else :
                    duration_discharge = 0

                if 0.80 >= soc >= 0.20 and duration_discharge > 300:
                    dV = voltage - util.interpolate_table(soc_ocv_25C_table, soc, 2.5, 4.2)
                    resistance_acc += dV / current
                    resistance_calibration_step_cnt += 1
                    if (int(soc * 100) % 10) == 0 and resistance_calibration_step_cnt == 50:
                        resistance_acc /= resistance_calibration_step_cnt
                        resistance_new = resistance_acc / np.exp(util.interpolate_table(temp_coeff_table, soc, 0.0, 0.0) * temperature)
                        resistance_old = util.interpolate_table(resistance_base, soc, 0.103, 0.0416)
                        resistance_new = np.clip(resistance_new, resistance_old * 0.5, resistance_old * 5)
                        resistance_calibration_factor = resistance_new / resistance_old
                    elif (int(soc * 100) % 10) != 0:
                        resistance_calibration_step_cnt = 0
                        resistance_acc = 0.0
                else:
                    resistance_calibration_step_cnt = 0
                    resistance_acc = 0.0
            else:
                print ("Invalid mode: ", mode)
                break

            used_Q += current
            passed_Q += current
            soc = soc_0 + passed_Q / Q_max

            soc_tmp = util.interpolate_table(soc_ocv, voltage, 0, 1)
            temp_int = (util.interpolate_table(resistance_base, soc_tmp, 0.103, 0.0416)) * (temperature - 273.15)
            resistance = (util.interpolate_table(resistance_base, soc_tmp, 0.103, 0.0416)) * np.exp(temp_int)
            sop = VOLTAGE_MIN * ((voltage - VOLTAGE_MIN) / (resistance * resistance_calibration_factor) - current)

            voltage_prev = voltage
            current_prev = current
            mode_prev = mode
            temperature = 0.0
            current = 0.0
            voltage = 0.0

        # ======================================================================== BMS end ========================================================================
            result_log.write(f"{time},{soc},{Q_max / Q_NOMINAL},{resistance_calibration_factor},{ocv},{resistance},{current_prev},{voltage_prev},{resistance_new}, {resistance_old}, {sop}\n")
            result_log.flush()
        time += integrate_num // 10
    print("=" * 70)
    print("Fuel Gauge Done.")


    result_log.close()