import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt

# 数据读取模块
def read_imu_data(input_file):
    return pd.read_excel(input_file)

# 坐标转换模块（仅转换加速度，从局部到全局）
def local_to_global_acceleration(x_acc, y_acc, z_acc, roll, pitch, yaw):
    roll_rad = np.radians(roll)
    pitch_rad = np.radians(pitch)
    yaw_rad = np.radians(yaw)
    R_x = np.array([[1, 0, 0],
                    [0, np.cos(roll_rad), -np.sin(roll_rad)],
                    [0, np.sin(roll_rad), np.cos(roll_rad)]])
    R_y = np.array([[np.cos(pitch_rad), 0, np.sin(pitch_rad)],
                    [0, 1, 0],
                    [-np.sin(pitch_rad), 0, np.cos(pitch_rad)]])
    R_z = np.array([[np.cos(yaw_rad), -np.sin(yaw_rad), 0],
                    [np.sin(yaw_rad), np.cos(yaw_rad), 0],
                    [0, 0, 1]])
    R = np.dot(R_z, np.dot(R_y, R_x))
    acc_local = np.array([x_acc, y_acc, z_acc])
    acc_global = np.dot(R, acc_local)
    return acc_global

# 数据处理模块
def apply_coordinate_conversion(df):
    df[['g_acc_x', 'g_acc_y', 'g_acc_z']] = df.apply(
        lambda row: local_to_global_acceleration(
            row['Acceleration X(g)'], row['Acceleration Y(g)'], row['Acceleration Z(g)'],
            row['Angle X(°)'], row['Angle Y(°)'], row['Angle Z(°)']
        ), axis=1, result_type='expand'
    )
    df['g_ang_vel_x'] = df['Angular velocity X(°/s)']
    df['g_ang_vel_y'] = df['Angular velocity Y(°/s)']
    df['g_ang_vel_z'] = df['Angular velocity Z(°/s)']
    return df

# 角速度滤波模块
def apply_gyro_butter_lowpass_filter(data, cutoff, fs, order=3):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

# 加速度滤波模块
def apply_accel_butter_lowpass_filter(data, cutoff, fs, order=3):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

# 结果计算模块
def compute_resultant_acc(df):
    df['resultant_acc'] = np.sqrt(
        (df['g_acc_x'] * 9.81) ** 2 + 
        (df['g_acc_y'] * 9.81) ** 2 + 
        ((df['g_acc_z'] - 0.981) * 9.81) ** 2
    )
    return df

# # 图形显示模块
# def visualize_two_filtered_signals(df):
#     # 创建包含三个子图的画布，3行1列，共享x轴
#     fig, (ax1, ax2,) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
#     # 第一个子图：展示 g_ang_vel_y 信号的滤波前后对比
#     ax1.plot(df['g_ang_vel_y'], label='Original Signal', alpha=0.7)
#     ax1.plot(df['newfilterg_gyro_y'], label='Filtered Signal', linestyle='--')
#     ax1.set_ylabel('Value')
#     ax1.set_title('Butterworth Low-Pass Filter on g_ang_vel_y')
#     ax1.legend(loc='upper right')
#     ax1.grid(True)
    
#     # 第二个子图：展示 resultant_acc 信号的滤波前后对比
#     ax2.plot(df['resultant_acc'], label='Original Signal', alpha=0.7)
#     ax2.plot(df['newfilter_resultant_acc'], label='Filtered Signal', linestyle='--')
#     ax2.set_xlabel('Sample')
#     ax2.set_ylabel('Value')
#     ax2.set_title('Butterworth Low-Pass Filter on resultant_acc')
#     ax2.legend(loc='upper right')
#     ax2.grid(True)
    
#     plt.tight_layout()
#     plt.show()

def save_to_excel(df, output_file):
    output_df = df[['Time (s)', 'q0', 'q1', 'q2', 'q3','mag_x', 'mag_y', 'mag_z','Angle X(°)', 'Angle Y(°)', 'Angle Z(°)', 'Acceleration X(g)', 'Acceleration Y(g)', 'Acceleration Z(g)',
                    'acc_x_f', 'acc_y_f', 'acc_z_f', 'g_acc_x', 'g_acc_y', 'g_acc_z',
                    'gyro_x_f', 'gyro_y_f', 'gyro_z_f', 'g_ang_vel_x','g_ang_vel_y','g_ang_vel_z',
                    'newfilterg_gyro_y', 'resultant_gyro', 'newfilter_resultant_gyro','resultant_acc','newfilter_resultant_acc']]
    output_df.to_excel(output_file, index=False)

# 主流程函数
def process_imu_data(input_file, output_file):
    # 读取数据
    df = read_imu_data(input_file)
    
    # 强制转换关键列为数值类型
    numeric_columns = [
        "Acceleration X(g)", "Acceleration Y(g)", "Acceleration Z(g)",
        "Angular velocity X(°/s)", "Angular velocity Y(°/s)", "Angular velocity Z(°/s)","Angle X(°)", "Angle Y(°)", "Angle Z(°)",
        "Magnetic field X(ʯt)", "Magnetic field Y(ʯt)", "Magnetic field Z(ʯt)" ,
        "Quaternions 0()", "Quaternions 1()", "Quaternions 2()", "Quaternions 3()"
    ]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        else:
            print(f"【警告】缺少列 {col}。")
    df.fillna(0.0, inplace=True)

    # 重命名四元数列名
    df.rename(columns={
        "Quaternions 0()": "q0",
        "Quaternions 1()": "q1",
        "Quaternions 2()": "q2",
        "Quaternions 3()": "q3",
        "Magnetic field X(ʯt)": "mag_x",
        "Magnetic field Y(ʯt)": "mag_y", 
        "Magnetic field Z(ʯt)": "mag_z",
    }, inplace=True)

    # 添加 Time (s) 列（采样频率为100Hz）
    df.insert(0, 'Time (s)', np.arange(1, len(df) + 1) / 100.0)
    
    # 转换局部加速度数据到全局坐标系
    df = apply_coordinate_conversion(df)
    
    # 对于 g_acc_z，先减去重力0.981再转换
    df['g_acc_x_m'] = df['g_acc_x'] * 9.81
    df['g_acc_y_m'] = df['g_acc_y'] * 9.81
    df['g_acc_z_m'] = (df['g_acc_z'] - 0.981) * 9.81
    
    # 角速度滤波参数
    gyro_fs = 100.0
    gyro_cutoff = 3
    accel_fs = 100.0
    accel_cutoff = 3

    # 新增：计算三轴角速度的模 resultant_gyro
    df['resultant_gyro'] = np.sqrt(df['g_ang_vel_x']**2 + df['g_ang_vel_y']**2 + df['g_ang_vel_z']**2)
    # 对 resultant_gyro 进行低通滤波，得到 newfilter_resultant_gyro
    df['newfilter_resultant_gyro'] = apply_gyro_butter_lowpass_filter(df['resultant_gyro'], gyro_cutoff, gyro_fs)
    
    # 转换单位并滤波得到信号
    df['acc_x_f'] = apply_accel_butter_lowpass_filter(df['g_acc_x_m'], accel_cutoff, accel_fs)
    df['acc_y_f'] = apply_accel_butter_lowpass_filter(df['g_acc_y_m'], accel_cutoff, accel_fs)
    df['acc_z_f'] = apply_accel_butter_lowpass_filter(df['g_acc_z_m'], accel_cutoff, accel_fs)
    df['gyro_x_f'] = apply_accel_butter_lowpass_filter(df['g_ang_vel_x'], gyro_cutoff, gyro_fs)
    df['gyro_y_f'] = apply_accel_butter_lowpass_filter(df['g_ang_vel_y'], gyro_cutoff, gyro_fs)
    df['gyro_z_f'] = apply_accel_butter_lowpass_filter(df['g_ang_vel_z'], gyro_cutoff, gyro_fs)
    df['newfilterg_gyro_y'] = apply_gyro_butter_lowpass_filter(df['g_ang_vel_y'], gyro_cutoff, gyro_fs)
    df = compute_resultant_acc(df)
    df['newfilter_resultant_acc'] = apply_accel_butter_lowpass_filter(df['resultant_acc'], accel_cutoff, accel_fs)
    
    # visualize_two_filtered_signals(df)

    save_to_excel(df, output_file)

if __name__ == "__main__":
    input_file = "Blue IMU input.xlsx"
    output_file = "Blue result.xlsx"
    process_imu_data(input_file, output_file)