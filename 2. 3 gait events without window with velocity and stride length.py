import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
from scipy.signal import butter, filtfilt

def detect_events_with_grouping(newfilterg_gyro_y, newfilter_resultant_acc, time, threshold, threshold2, threshold3):
    mid_swing_points = []
    toes_off_points = []
    heel_strike_points = []

    # Mid-Swing:
    above_threshold = newfilterg_gyro_y > threshold
    group_start = None
    group_peak_candidates = []  # 用于存储每个分组内的峰值候选者

    for i in range(len(newfilterg_gyro_y)):
        if above_threshold[i]:
            if group_start is None:
                group_start = i  # 开始一个新的分组
            # 检测局部极大值作为候选者
            if i > 0 and i < len(newfilterg_gyro_y) - 1:
                if newfilterg_gyro_y[i] > newfilterg_gyro_y[i - 1] and newfilterg_gyro_y[i] > newfilterg_gyro_y[i + 1]:
                    group_peak_candidates.append((i, newfilterg_gyro_y[i]))  # 存储索引和值
        else:
            if group_start is not None:  # 分组结束
                if group_peak_candidates:
                    # 选出分组内最大值作为最终的峰值点
                    global_max_index, global_max_value = max(group_peak_candidates, key=lambda x: x[1])
                    mid_swing_points.append({
                        'Mid-Swing Number': len(mid_swing_points) + 1,
                        'Time (s)': time[global_max_index],
                        'newfilterg_gyro_y Value': global_max_value,
                        'Row Index': global_max_index + 2
                    })
                # 重置分组和候选者列表
                group_start = None
                group_peak_candidates = []

    # Toes-Off:
    below_threshold = newfilterg_gyro_y < threshold2
    group_start = None
    group_min_candidates = []

    for i in range(len(newfilterg_gyro_y)):
        if below_threshold[i]:
            if group_start is None:
                group_start = i
            if i > 0 and i < len(newfilterg_gyro_y) - 1:
                if newfilterg_gyro_y[i] < newfilterg_gyro_y[i - 1] and newfilterg_gyro_y[i] < newfilterg_gyro_y[i + 1]:
                    group_min_candidates.append((i, newfilterg_gyro_y[i]))
        else:
            if group_start is not None:
                if group_min_candidates:
                    global_min_index, global_min_value = min(group_min_candidates, key=lambda x: x[1])
                    toes_off_points.append({
                        'Toes-Off Number': len(toes_off_points) + 1,
                        'Time (s)': time[global_min_index],
                        'newfilterg_gyro_y Value': global_min_value,
                        'Row Index': global_min_index + 2
                    })
                group_start = None
                group_min_candidates = []

    # Heel-Strike:
    above_threshold3 = newfilter_resultant_acc > threshold3
    group_start = None
    group_acc_peak_candidates = []

    # 遍历 newfilter_resultant_acc 信号
    for i in range(len(newfilter_resultant_acc)):
        if above_threshold3[i]:
            if group_start is None:
                group_start = i  # 新的连续区间开始
            # 检查局部极大值（候选点）
            if i > 0 and i < len(newfilter_resultant_acc) - 1:
                if newfilter_resultant_acc[i] > newfilter_resultant_acc[i - 1] and newfilter_resultant_acc[i] > newfilter_resultant_acc[i + 1]:
                    group_acc_peak_candidates.append((i, newfilter_resultant_acc[i]))
        else:
            if group_start is not None:
                group_start_time = time[group_start]
                group_end_time = time[i - 1]
                
                relevant_event_time = None
                for event in mid_swing_points + toes_off_points:
                    event_time = event['Time (s)']
                    if group_start_time <= event_time <= group_end_time:
                        if (relevant_event_time is None) or (event_time > relevant_event_time):
                            relevant_event_time = event_time
                
                candidate_index = None
                if relevant_event_time is not None:
                    candidate_candidates = [(idx, val) for (idx, val) in group_acc_peak_candidates if time[idx] > relevant_event_time]
                    if candidate_candidates:
                        candidate_index, candidate_value = min(candidate_candidates, key=lambda x: time[x[0]])
                    else:
                        candidate_index, candidate_value = max(group_acc_peak_candidates, key=lambda x: x[1])
                else:
                    if group_acc_peak_candidates:
                        candidate_index, candidate_value = max(group_acc_peak_candidates, key=lambda x: x[1])
                    else:
                        candidate_index = None

                if candidate_index is not None:
                    # 当 newfilter_resultant_acc 信号的值低于 10 时，不检测 Heel Strike 事件
                    if newfilter_resultant_acc[candidate_index] >= 10:
                        heel_strike_points.append({
                            'Heel-Strike Number': len(heel_strike_points) + 1,
                            'Time (s)': time[candidate_index],
                            'newfilter_resultant_acc Value': newfilter_resultant_acc[candidate_index],
                            'Row Index': candidate_index + 2
                        })
                group_start = None
                group_acc_peak_candidates = []

    # 新增：过滤事件，仅保留在首个 Toes-Off 与最后一个 Heel-Strike之间的事件
    if toes_off_points and heel_strike_points:
        start_time = toes_off_points[0]['Time (s)']
        end_time = heel_strike_points[-1]['Time (s)']
        mid_swing_points = [e for e in mid_swing_points if start_time <= e['Time (s)'] <= end_time]
        toes_off_points = [e for e in toes_off_points if start_time <= e['Time (s)'] <= end_time]
        heel_strike_points = [e for e in heel_strike_points if start_time <= e['Time (s)'] <= end_time]

    mid_swing_df = pd.DataFrame(mid_swing_points)
    toes_off_df = pd.DataFrame(toes_off_points)
    heel_strike_df = pd.DataFrame(heel_strike_points)

    return mid_swing_df, toes_off_df, heel_strike_df

def calculate_stance_times(heel_strike_info, toes_off_info):
    stance_times = []
    for heel_strike in heel_strike_info.itertuples():
        matching_toes_off = toes_off_info[toes_off_info['Time (s)'] > heel_strike._2]
        if not matching_toes_off.empty:
            first_toes_off = matching_toes_off.iloc[0]
            stance_duration = first_toes_off['Time (s)'] - heel_strike._2
            stance_times.append({
                'Stance Number': len(stance_times) + 1,
                'Heel Strike Time (s)': heel_strike._2,
                'Toes Off Time (s)': first_toes_off['Time (s)'],
                'Stance Duration (s)': stance_duration
            })
    return pd.DataFrame(stance_times)

def calculate_swing_durations(heel_strike_info, toes_off_info):
    swing_durations = []
    # 遍历每个 Toes-Off 事件
    for toes_off in toes_off_info.itertuples():
        matching_heel_strikes = heel_strike_info[heel_strike_info['Time (s)'] > toes_off._2]
        if not matching_heel_strikes.empty:
            next_heel_strike = matching_heel_strikes.iloc[0]
            swing_duration = next_heel_strike['Time (s)'] - toes_off._2
            swing_durations.append({
                'Swing Number': len(swing_durations) + 1,
                'Toes Off Time (s)': toes_off._2,
                'Heel Strike Time (s)': next_heel_strike['Time (s)'],
                'Swing Duration (s)': swing_duration
            })
    return pd.DataFrame(swing_durations)

def calculate_stride_durations(stance_time_info, swing_duration_info):
    stride_durations = []
    for i in range(min(len(stance_time_info), len(swing_duration_info))):
        stance = stance_time_info.iloc[i]
        swing = swing_duration_info.iloc[i]
        stride_duration = stance['Stance Duration (s)'] + swing['Swing Duration (s)']
        stride_durations.append({
            'Stride Number': len(stride_durations) + 1,
            'Heel Strike Time (s)': stance['Heel Strike Time (s)'],
            'Toes Off Time (s)': stance['Toes Off Time (s)'],
            'Stance Duration (s)': stance['Stance Duration (s)'],
            'Swing Duration (s)': swing['Swing Duration (s)'],
            'Stride Duration (s)': stride_duration
        })
    return pd.DataFrame(stride_durations)

# 新增：识别 mid-stance phase 的功能
def calculate_mid_stance_phases(newfilter_resultant_acc, newfilter_resultant_gyro, time, ha=0.1, T_min=0.1):

    N = len(time)
    # 固定阈值
    acc_th = 8
    gyro_th = 100

    # 初始化状态数组
    acc_rest = np.zeros(N, dtype=int)
    gyro_rest = np.zeros(N, dtype=int)

    # 根据公式3和4的思路，对 resultant_acc 进行前向滞后阈值判断：
    # 当信号低于 (1 - ha)*acc_th 时，认为进入静止状态（1）；当高于 (1 + ha)*acc_th 时认为处于运动状态（0）
    for i in range(N):
        if newfilter_resultant_acc[i] < (1 - ha) * acc_th:
            acc_rest[i] = 1
        elif newfilter_resultant_acc[i] > (1 + ha) * acc_th:
            acc_rest[i] = 0
        else:
            acc_rest[i] = acc_rest[i - 1] if i > 0 else 0

    # 对 resultant_gyro 同样处理：
    for i in range(N):
        if newfilter_resultant_gyro[i] < (1 - ha) * gyro_th:
            gyro_rest[i] = 1
        elif newfilter_resultant_gyro[i] > (1 + ha) * gyro_th:
            gyro_rest[i] = 0
        else:
            gyro_rest[i] = gyro_rest[i - 1] if i > 0 else 0

    # 当两信号均处于“静止”状态（状态值均为1）时认为处于 mid-stance phase
    combined = (acc_rest == 1) & (gyro_rest == 1)

    # 找出连续为 True 的区间
    segments = []
    in_segment = False
    start_idx = 0
    for i in range(N):
        if combined[i] and not in_segment:
            in_segment = True
            start_idx = i
        elif not combined[i] and in_segment:
            in_segment = False
            end_idx = i - 1
            segments.append((start_idx, end_idx))
    if in_segment:
        segments.append((start_idx, N - 1))

    # 过滤掉持续时间过短的区间，并构建结果 DataFrame
    mid_stance_phases = []
    for (s, e) in segments:
        duration = time[e] - time[s]
        mid_time = (time[e] + time[s])/2
        if duration >= T_min:
            mid_stance_phases.append({
                'Mid-Stance Start (s)': time[s],
                'Mid-Stance End (s)': time[e],
                'Mid Stance Duration (s)': duration,
                'Mid-time (s)': mid_time
            })
    
    return pd.DataFrame(mid_stance_phases)

def calculate_velocity_kf(file_path, heel_strike_info, toes_off_info, mid_stance_phases):

    # 读取数据
    df = pd.read_excel(file_path)
    time = df['Time (s)'].values
    acc_x = df['acc_x_f'].values
    acc_y = df['acc_y_f'].values
    acc_z = df['acc_z_f'].values
    n = len(time)

    x_filt = np.zeros((6, n))
    P_filt = np.zeros((6, 6, n))
    x_pred = np.zeros((6, n))
    P_pred = np.zeros((6, 6, n))
    F_list = np.zeros((n, 6, 6))

    # 扩展状态向量 x = [v_x, v_y, v_z, b_ax, b_ay, b_az]，初始均设为0
    x_filt[:, 0] = np.zeros(6)

    # 初始化6x6状态协方差矩阵 P
    P = np.diag([1e-5, 1e-5, 1e-5, 100, 100, 100])

    # 初始过程噪声协方差 Q（6x6），其中前3项为速度过程噪声，后3项为加速度偏置过程噪声
    Q_v_initial = 0.001   # 速度过程噪声初始值
    Q_b_initial = 1e-3  # 偏置过程噪声初始值
    Q = np.diag([Q_v_initial, Q_v_initial, Q_v_initial, Q_b_initial, Q_b_initial, Q_b_initial])

    # 初始测量噪声 R（3x3），后续将自适应更新
    R_initial = 1e-4
    R = np.diag([R_initial, R_initial, R_initial])

    # 初始化自适应更新用的变量：
    # 用于测量更新的创新残差（针对速度部分）的指数加权平均
    innov_avg = np.zeros(3)      # 用于自适应更新 R
    innov_state = np.zeros(3)    # 用于自适应更新 Q（速度部分）
    alpha_innov = 0.98           # 忘记因子，取值范围建议在0.95~0.99之间
    R_min_val = 1e-4             # 测量噪声下界
    Q_v_min = 0               # 速度过程噪声下界

    # 用于保存速度输出
    vx = np.zeros(n)
    vy = np.zeros(n)
    vz = np.zeros(n)
    R_record = np.zeros((n, 3))
    Q_record = np.zeros((n, 3))

    # 根据第一个 Toes-Off 和最后一个 Heel-Strike 确定积分区间
    start_time = toes_off_info['Time (s)'].iloc[0]
    end_time = heel_strike_info['Time (s)'].iloc[-1]
    i0 = np.searchsorted(time, start_time, side='left')
    i1 = np.searchsorted(time, end_time, side='right') - 1
    if i0 < 1:
        i0 = 1
    if i1 >= n:
        i1 = n - 1

    # 主循环：对每个采样点进行状态预测与更新
    for i in range(i0, i1 + 1):
        dt = time[i] - time[i - 1]

        # 构造状态转移矩阵 F 和输入矩阵 B
        # 模型： v_k = v_{k-1} + (a_k - b_{k-1}) * dt,   b_k = b_{k-1}
        F = np.array([
            [1, 0, 0, -dt, 0,   0],
            [0, 1, 0, 0,  -dt, 0],
            [0, 0, 1, 0,   0, -dt],
            [0, 0, 0, 1,   0,  0],
            [0, 0, 0, 0,   1,  0],
            [0, 0, 0, 0,   0,  1]
        ])
        B = np.array([
            [dt,  0,  0],
            [0,  dt,  0],
            [0,   0, dt],
            [0,   0,  0],
            [0,   0,  0],
            [0,   0,  0]
        ])

        # 当前时刻的加速度测量向量
        a_k = np.array([acc_x[i], acc_y[i], acc_z[i]])

        # 预测步骤：状态预测
        x_prior = F.dot(x_filt[:, i-1]) + B.dot(a_k)
        # P = F.dot(P).dot(F.T) + Q * dt  # 预测协方差更新
        P_prior = F.dot(P).dot(F.T) + Q

        x_pred[:, i] = x_prior
        P_pred[:, :, i] = P_prior
        F_list[i] = F

        # 判断当前是否处于 mid-stance 阶段（用于零速测量更新）
        in_mid_stance = False
        for _, phase in mid_stance_phases.iterrows():
            if phase['Mid-Stance Start (s)'] <= time[i] <= phase['Mid-Stance End (s)']:
                in_mid_stance = True
                break

        if in_mid_stance:
            # 测量模型：在 mid-stance 假定速度为0，故测量值 z = [0, 0, 0]
            z = np.zeros(3)
            # 测量矩阵 H：提取状态中速度部分（前3个分量）
            H = np.hstack((np.eye(3), np.zeros((3, 3))))  # 3x6矩阵
            # 根据先验估计值计算先验测量误差: r = z - H * x_prior
            r = z - H.dot(x_prior)

            # 自适应更新测量噪声 R（利用创新残差的平方进行指数加权平均）
            innov_avg = alpha_innov * innov_avg + (1 - alpha_innov) * (r ** 2)
            S_prior = H.dot(P).dot(H.T)  # 预测的测量协方差
            for j in range(3):
                # R[j, j] = max(R_min_val, innov_avg[j] - S_prior[j, j])
                R[j, j] = max(R_min_val, innov_avg[j])
                # R[j, j] = max(R_min_val, (r ** 2)[j])

            # 卡尔曼增益计算
            S = H.dot(P_prior).dot(H.T) + R
            K = P_prior.dot(H.T).dot(np.linalg.inv(S))

            # 后验更新并且更新后验估计的协方差误差矩阵
            x_post = x_prior + K.dot(r)
            P = (np.eye(6) - K.dot(H)).dot(P_prior)

            # 计算状态更新产生的创新（仅针对速度部分），用于自适应更新 Q
            e_state = x_post[0:3] - x_prior[0:3]
            # 更新速度创新的指数加权平均
            innov_state = alpha_innov * innov_state + (1 - alpha_innov) * (e_state ** 2)
            # 自适应更新 Q 的速度部分（对每个轴分别更新）
            for j in range(3):
                # Q[j, j] = max(Q_v_min, innov_state[j] / dt)
                Q[j, j] = max(Q_v_min, innov_state[j])
        else:
            # 非 mid-stance 阶段不进行测量更新，直接采用预测值
            x_post = x_prior
            P = P_prior

        # 保存更新后的状态
        x_filt[:, i] = x_post
        P_filt[:, :, i] = P
        vx[i] = x_post[0]
        vy[i] = x_post[1]
        vz[i] = x_post[2]
        R_record[i] = np.diag(R)
        Q_record[i] = [Q[0, 0], Q[1, 1], Q[2, 2]]

    x_rts = x_filt.copy()
    P_rts = P_filt.copy()

    for k in range(i1 - 1, i0 - 1, -1):
        F_kp1 = F_list[k + 1]          # F_{k+1}
        P_filt_k = P_filt[:, :, k]
        P_pred_kp1 = P_pred[:, :, k + 1]

        Ck = P_filt_k.dot(F_kp1.T).dot(np.linalg.inv(P_pred_kp1))
        x_rts[:, k] = x_filt[:, k] + Ck.dot(x_rts[:, k + 1] - x_pred[:, k + 1])
        P_rts[:, :, k] = P_filt_k + Ck.dot(P_rts[:, :, k + 1] - P_pred_kp1).dot(Ck.T)

    # 平滑速度
    vx_rts = np.zeros(n)
    vy_rts = np.zeros(n)
    vz_rts = np.zeros(n)
    vx_rts[i0:i1 + 1] = x_rts[0, i0:i1 + 1]
    vy_rts[i0:i1 + 1] = x_rts[1, i0:i1 + 1]
    vz_rts[i0:i1 + 1] = x_rts[2, i0:i1 + 1]

    # 积分区间之外的速度置零
    vx[:i0] = 0
    vy[:i0] = 0
    vz[:i0] = 0
    vx[i1+1:] = 0
    vy[i1+1:] = 0
    vz[i1+1:] = 0

    #计算三轴速度的模
    velocity_rts = np.sqrt(vx_rts**2 + vy_rts**2 + vz_rts**2)
    df['v_x_f (m/s)'] = vx_rts
    df['v_y_f (m/s)'] = vy_rts
    df['v_z_f (m/s)'] = vz_rts
    df['Velocity (m/s)'] = velocity_rts

    # velocity_rts = np.sqrt(vx**2 + vy**2 + vz**2)
    # df['v_x_f (m/s)'] = vx
    # df['v_y_f (m/s)'] = vy
    # df['v_z_f (m/s)'] = vz
    # df['Velocity (m/s)'] = velocity_rts

    rq_df = pd.DataFrame({
    'Time (s)': time,
    'R_x': R_record[:, 0],
    'R_y': R_record[:, 1],
    'R_z': R_record[:, 2],
    'Q_vx': Q_record[:, 0],
    'Q_vy': Q_record[:, 1],
    'Q_vz': Q_record[:, 2],
    })

    return df, rq_df

def calculate_position_kf(df, mid_stance_phases):

    time = df['Time (s)'].values
    v_x = df['v_x_f (m/s)'].values
    v_y = df['v_y_f (m/s)'].values
    v_z = df['v_z_f (m/s)'].values
    n = len(time)

    x_filt = np.zeros((6, n))
    P_filt = np.zeros((6, 6, n))
    x_pred = np.zeros((6, n))
    P_pred = np.zeros((6, 6, n))
    F_list = np.zeros((n, 6, 6))

    # 扩展状态向量 x = [v_x, v_y, v_z, b_ax, b_ay, b_az]，初始均设为0
    x_filt[:, 0] = np.zeros(6)

    # 初始化6x6状态协方差矩阵 P
    P = np.diag([1e-5, 1e-5, 1e-5, 100, 100, 100])

    # 初始过程噪声协方差 Q（6x6），其中前3项为速度过程噪声，后3项为加速度偏置过程噪声
    Q_v_initial = 0.001   # 速度过程噪声初始值
    Q_b_initial = 1e-3  # 偏置过程噪声初始值
    Q = np.diag([Q_v_initial, Q_v_initial, Q_v_initial, Q_b_initial, Q_b_initial, Q_b_initial])

    # 初始测量噪声 R（3x3），后续将自适应更新
    R_initial = 1e-4
    R = np.diag([R_initial, R_initial, R_initial])

    # 初始化自适应更新用的变量：
    # 用于测量更新的创新残差（针对速度部分）的指数加权平均
    innov_avg = np.zeros(3)      # 用于自适应更新 R
    innov_state = np.zeros(3)    # 用于自适应更新 Q（速度部分）
    alpha_innov = 0.98           # 忘记因子，取值范围建议在0.95~0.99之间
    R_min_val = 1e-4             # 测量噪声下界
    Q_v_min = 0               # 速度过程噪声下界

    # 用于保存位置输出
    px = np.zeros(n)
    py = np.zeros(n)
    pz = np.zeros(n)
    R_record = np.zeros((n, 3))
    Q_record = np.zeros((n, 3))

    # 根据第一个 Toes-Off 和最后一个 Heel-Strike 确定积分区间
    start_time = toes_off_info['Time (s)'].iloc[0]
    end_time = heel_strike_info['Time (s)'].iloc[-1]
    i0 = np.searchsorted(time, start_time, side='left')
    i1 = np.searchsorted(time, end_time, side='right') - 1
    if i0 < 1:
        i0 = 1
    if i1 >= n:
        i1 = n - 1

    # 主循环：对每个采样点进行状态预测与更新
    for i in range(i0, i1 + 1):
        dt = time[i] - time[i - 1]

        # 构造状态转移矩阵 F 和输入矩阵 B
        # 模型： p_k = v_{k-1} + (v_k - b_{k-1}) * dt,   b_k = b_{k-1}
        F = np.array([
            [1, 0, 0, -dt, 0,   0],
            [0, 1, 0, 0,  -dt, 0],
            [0, 0, 1, 0,   0, -dt],
            [0, 0, 0, 1,   0,  0],
            [0, 0, 0, 0,   1,  0],
            [0, 0, 0, 0,   0,  1]
        ])
        B = np.array([
            [dt,  0,  0],
            [0,  dt,  0],
            [0,   0, dt],
            [0,   0,  0],
            [0,   0,  0],
            [0,   0,  0]
        ])

        # 当前时刻的速度测量向量
        v_k = np.array([v_x[i], v_y[i], v_z[i]])

        # 预测步骤：状态预测
        x_prior = F.dot(x_filt[:, i-1]) + B.dot(v_k)
        # P = F.dot(P).dot(F.T) + Q * dt  # 预测协方差更新
        P_prior = F.dot(P).dot(F.T) + Q

        x_pred[:, i] = x_prior
        P_pred[:, :, i] = P_prior
        F_list[i] = F

        # 判断当前是否处于 mid-stance 阶段（用于零速测量更新）
        in_mid_stance = False
        for _, phase in mid_stance_phases.iterrows():
            if phase['Mid-Stance Start (s)'] <= time[i] <= phase['Mid-Stance End (s)']:
                in_mid_stance = True
                break

        if in_mid_stance:
            v_prior = x_prior[0:3]  
            z = np.array([v_prior[0], v_prior[1], 0.0])     
            # 测量模型：在 mid-stance 假定速度为0，故测量值 z = [0, 0, 0]
            # z = np.zeros(3)
            # 测量矩阵 H：提取状态中速度部分（前3个分量）
            H = np.hstack((np.eye(3), np.zeros((3, 3))))  # 3x6矩阵
            # 根据先验估计值计算先验测量误差: r = z - H * x_prior
            r = z - H.dot(x_prior)

            # 自适应更新测量噪声 R（利用创新残差的平方进行指数加权平均）
            innov_avg = alpha_innov * innov_avg + (1 - alpha_innov) * (r ** 2)
            S_prior = H.dot(P).dot(H.T)  # 预测的测量协方差
            for j in range(3):
                # R[j, j] = max(R_min_val, innov_avg[j] - S_prior[j, j])
                R[j, j] = max(R_min_val, innov_avg[j])
                # R[j, j] = max(R_min_val, (r ** 2)[j])

            # 卡尔曼增益计算
            S = H.dot(P_prior).dot(H.T) + R
            K = P_prior.dot(H.T).dot(np.linalg.inv(S))

            # 后验更新并且更新后验估计的协方差误差矩阵
            x_post = x_prior + K.dot(r)
            P = (np.eye(6) - K.dot(H)).dot(P_prior)

            # 计算状态更新产生的创新（仅针对速度部分），用于自适应更新 Q
            e_state = x_post[0:3] - x_prior[0:3]
            # 更新速度创新的指数加权平均
            innov_state = alpha_innov * innov_state + (1 - alpha_innov) * (e_state ** 2)
            # 自适应更新 Q 的速度部分（对每个轴分别更新）
            for j in range(3):
                # Q[j, j] = max(Q_v_min, innov_state[j] / dt)
                Q[j, j] = max(Q_v_min, innov_state[j])
        else:
            # 非 mid-stance 阶段不进行测量更新，直接采用预测值
            x_post = x_prior
            P = P_prior

        # 保存更新后的状态
        x_filt[:, i] = x_post
        P_filt[:, :, i] = P
        px[i] = x_post[0]
        py[i] = x_post[1]
        pz[i] = x_post[2]
        R_record[i] = np.diag(R)
        Q_record[i] = [Q[0, 0], Q[1, 1], Q[2, 2]]

    x_rts = x_filt.copy()
    P_rts = P_filt.copy()

    for k in range(i1 - 1, i0 - 1, -1):
        F_kp1 = F_list[k + 1]          # F_{k+1}
        P_filt_k = P_filt[:, :, k]
        P_pred_kp1 = P_pred[:, :, k + 1]

        Ck = P_filt_k.dot(F_kp1.T).dot(np.linalg.inv(P_pred_kp1))
        x_rts[:, k] = x_filt[:, k] + Ck.dot(x_rts[:, k + 1] - x_pred[:, k + 1])
        P_rts[:, :, k] = P_filt_k + Ck.dot(P_rts[:, :, k + 1] - P_pred_kp1).dot(Ck.T)

    # 平滑速度
    px_rts = np.zeros(n)
    py_rts = np.zeros(n)
    pz_rts = np.zeros(n)
    px_rts[i0:i1 + 1] = x_rts[0, i0:i1 + 1]
    py_rts[i0:i1 + 1] = x_rts[1, i0:i1 + 1]
    pz_rts[i0:i1 + 1] = x_rts[2, i0:i1 + 1]

    # 积分区间之外的速度置零
    px[:i0] = 0
    py[:i0] = 0
    pz[:i0] = 0
    px[i1+1:] = 0
    py[i1+1:] = 0
    pz[i1+1:] = 0

    # 计算三轴速度的模
    position_for = np.sqrt(px_rts**2 + py_rts**2)
    df['p_x_f (m)'] = px_rts
    df['p_y_f (m)'] = py_rts
    df['p_z_f (m)'] = pz_rts
    df['Position (m)'] = position_for

    rq_df = pd.DataFrame({
    'Time (s)': time,
    'R_x': R_record[:, 0],
    'R_y': R_record[:, 1],
    'R_z': R_record[:, 2],
    'Q_vx': Q_record[:, 0],
    'Q_vy': Q_record[:, 1],
    'Q_vz': Q_record[:, 2],
    })

    return df, rq_df

def calculate_stride_lengths(df, stride_duration_info):
    stride_lengths = []

    # 从 df 中提取时间与位置信息
    time_series = df['Time (s)'].values
    x_series = df['p_x_f (m)'].values
    y_series = df['p_y_f (m)'].values
    z_series = df['p_z_f (m)'].values

    # 遍历 stride_duration_info 的相邻行，用于获取相邻两次 Heel Strike 的时间点
    for i in range(len(stride_duration_info) - 1):
        # 当前步态周期的 Toes Off 时间
        t_m = stride_duration_info.iloc[i]['Toes Off Time (s)']
        # 下一步态周期的 Toes Off 时间
        t_m_next = stride_duration_info.iloc[i + 1]['Toes Off Time (s)']

        # 插值得到这两个时间点在 df 中对应的 X、Y、Z 位置
        x_m = np.interp(t_m, time_series, x_series)
        y_m = np.interp(t_m, time_series, y_series)
        z_m = np.interp(t_m, time_series, z_series)
        x_m_next = np.interp(t_m_next, time_series, x_series)
        y_m_next = np.interp(t_m_next, time_series, y_series)
        z_m_next = np.interp(t_m_next, time_series, z_series)

        # 按照公式计算步长
        SL_m = np.sqrt((y_m_next - y_m) ** 2 + (x_m_next - x_m) ** 2 + (z_m_next - z_m) ** 2)

        stride_lengths.append({
            'Stride Number': i + 1,
            'Stride Length (m)': SL_m
        })

    stride_length_df = pd.DataFrame(stride_lengths)
    return stride_length_df

def madgwick_update(q, gyro, acc, beta, dt):

    # 将角速度从 °/s 转换为 rad/s
    gyro = np.deg2rad(gyro)
    q0, q1, q2, q3 = q

    norm_acc = np.linalg.norm(acc)
    if norm_acc == 0:
        return q
    acc = acc / norm_acc

    # 构造目标函数误差：期望加速度方向为[0,0,1]
    f1 = 2*(q1*q3 - q0*q2) - acc[0]
    f2 = 2*(q0*q1 + q2*q3) - acc[1]
    f3 = 2*(0.5 - q1**2 - q2**2) - acc[2]

    grad0 = -2*q2 * f1 + 2*q1 * f2
    grad1 =  2*q3 * f1 + 2*q0 * f2 - 4*q1 * f3
    grad2 = -2*q0 * f1 + 2*q3 * f2 - 4*q2 * f3
    grad3 =  2*q1 * f1 + 2*q2 * f2
    grad = np.array([grad0, grad1, grad2, grad3])
    grad_norm = np.linalg.norm(grad)
    if grad_norm != 0:
        grad = grad / grad_norm

    gx, gy, gz = gyro
    q_dot = 0.5 * np.array([
        -q1 * gx - q2 * gy - q3 * gz,
         q0 * gx + q2 * gz - q3 * gy,
         q0 * gy - q1 * gz + q3 * gx,
         q0 * gz + q1 * gy - q2 * gx
    ])
    q_dot = q_dot - beta * grad
    q_new = q + q_dot * dt
    q_new = q_new / np.linalg.norm(q_new)
    return q_new

def calculate_q_madgwick(df, beta=0.01):

    n = len(df)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    q_list = [q.copy()]
    time_values = df['Time (s)'].values

    for i in range(1, n):
        dt = time_values[i] - time_values[i - 1]
        # 将加速度从 g 转换为 m/s²
        acc = np.array([
            df['g_acc_x'].iloc[i] * 9.81,
            df['g_acc_y'].iloc[i] * 9.81,
            df['g_acc_z'].iloc[i] * 9.81
        ])
        gyro = np.array([
            df['g_ang_vel_x'].iloc[i],
            df['g_ang_vel_y'].iloc[i],
            df['g_ang_vel_z'].iloc[i]
        ])
        q = madgwick_update(q, gyro, acc, beta, dt)
        q_list.append(q.copy())

    q_array = np.vstack(q_list)
    df['q0_madgwick'] = q_array[:, 0]
    df['q1_madgwick'] = q_array[:, 1]
    df['q2_madgwick'] = q_array[:, 2]
    df['q3_madgwick'] = q_array[:, 3]
    return df

def quaternion_to_euler_zxy(q):

    q0, q1, q2, q3 = q
    R12 = 2*(q1*q2 - q0*q3)
    R22 = 1 - 2*(q1**2 + q3**2)
    R31 = 2*(q1*q3 - q0*q2)
    R32 = 2*(q2*q3 + q0*q1)
    R33 = 1 - 2*(q1**2 + q2**2)
    roll = np.arcsin(R32)
    pitch = np.arctan2(-R31, R33)
    yaw = np.arctan2(-R12, R22)
    return roll, pitch, yaw

def calculate_euler_angles_from_q(df):

    rolls, pitches, yaws = [], [], []
    for i, row in df.iterrows():
        q = np.array([row['q0_madgwick'], row['q1_madgwick'], row['q2_madgwick'], row['q3_madgwick']])
        roll, pitch, yaw = quaternion_to_euler_zxy(q)
        rolls.append(np.degrees(roll))
        pitches.append(np.degrees(pitch))
        yaws.append(np.degrees(yaw))
    df['roll_madgwick'] = rolls
    df['pitch_madgwick'] = pitches
    df['yaw_madgwick'] = yaws
    return df

def correct_euler_drift(df, mid_stance_df):
    # 先复制一份作为“校正后”列
    df['roll_corrected']  = df['roll_madgwick'].copy()
    df['pitch_corrected'] = df['pitch_madgwick'].copy()
    df['yaw_corrected']   = df['yaw_madgwick'].copy()

    # 对每个 mid-stance 段进行校正
    for _, seg in mid_stance_df.iterrows():
        t_start = seg['Mid-Stance Start (s)']
        t_end   = seg['Mid-Stance End (s)']
        # 选取该段内的数据
        mask_seg = (df['Time (s)'] >= t_start) & (df['Time (s)'] <= t_end)

        # 计算该段内的平均偏置
        bias_roll  = df.loc[mask_seg, 'roll_corrected'].mean()
        bias_pitch = df.loc[mask_seg, 'pitch_corrected'].mean()
        bias_yaw   = df.loc[mask_seg, 'yaw_corrected'].mean()

        # 从该段开始，对后续所有时刻进行减偏置操作
        mask_after = df['Time (s)'] >= t_start
        df.loc[mask_after, 'roll_corrected']  -= bias_roll
        df.loc[mask_after, 'pitch_corrected'] -= bias_pitch
        df.loc[mask_after, 'yaw_corrected']   -= bias_yaw

    return df

def butter_lowpass(cutoff, fs, order=3):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low')
    return b, a

def butter_lowpass_filter(data, cutoff, fs, order=3):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = filtfilt(b, a, data)
    return y

def filter_euler_angles_lowpass(df, fs=100.0, cutoff=3, order=3):

    df['roll_madgwick_filtered'] = butter_lowpass_filter(df['roll_corrected'].values, cutoff, fs, order)
    df['pitch_madgwick_filtered'] = butter_lowpass_filter(df['pitch_corrected'].values, cutoff, fs, order)
    df['yaw_madgwick_filtered'] = butter_lowpass_filter(df['yaw_corrected'].values, cutoff, fs, order)
    return df

def process_event_angles(df, mid_swing_info, toes_off_info, heel_strike_info):

    df['roll(Nc)'] = df['roll_madgwick_filtered']
    df['pitch(Nc)'] = df['pitch_madgwick_filtered']
    df['yaw(Nc)'] = df['yaw_madgwick_filtered']
    
    # 提取事件对应时刻的 roll(Nc)、pitch(Nc) 和 yaw(Nc) 值
    def extract_event_angles(event_df, event_label):
        event_angles = []
        time_series = df['Time (s)'].values
        roll_nc = df['roll(Nc)'].values
        pitch_nc = df['pitch(Nc)'].values
        yaw_nc = df['yaw(Nc)'].values
        for row in event_df.itertuples():
            event_time = row._2  # 假定 Time (s) 在第二列
            roll_val = np.interp(event_time, time_series, roll_nc)
            pitch_val = np.interp(event_time, time_series, pitch_nc)
            yaw_val = np.interp(event_time, time_series, yaw_nc)
            event_angles.append({
                'Event Type': event_label,
                'Event Number': row[1],
                'Time (s)': event_time,
                'roll(Nc)': roll_val,
                'pitch(Nc)': pitch_val,
                'yaw(Nc)': yaw_val
            })
        return pd.DataFrame(event_angles)
    
    mid_swing_angles = extract_event_angles(mid_swing_info, 'Mid-Swing')
    toes_off_angles = extract_event_angles(toes_off_info, 'Toes-Off')
    heel_strike_angles = extract_event_angles(heel_strike_info, 'Heel-Strike')
    
    # 分别计算各事件的平均角度值
    avg_mid_swing = {
        'roll': mid_swing_angles['roll(Nc)'].mean(),
        'pitch': mid_swing_angles['pitch(Nc)'].mean(),
        'yaw': mid_swing_angles['yaw(Nc)'].mean()
    }
    avg_toes_off = {
        'roll': toes_off_angles['roll(Nc)'].mean(),
        'pitch': toes_off_angles['pitch(Nc)'].mean(),
        'yaw': toes_off_angles['yaw(Nc)'].mean()
    }
    avg_heel_strike = {
        'roll': heel_strike_angles['roll(Nc)'].mean(),
        'pitch': heel_strike_angles['pitch(Nc)'].mean(),
        'yaw': heel_strike_angles['yaw(Nc)'].mean()
    }
    
    # 合并所有事件的角度数据
    event_angles_all = pd.concat([mid_swing_angles, toes_off_angles, heel_strike_angles], ignore_index=True)
    
    return df, event_angles_all, avg_mid_swing, avg_toes_off, avg_heel_strike

def extract_20th_stride_angles(df, stride_duration_info):

    file_path = 'Blue result with angles.xlsx'
    
    # 新增：检查是否存在至少21个步态周期以提取跨 stride 的角度数据
    if len(stride_duration_info) < 10:
        print("步态周期数量不足21,无法提取从第20个 stride 到第21个 stride 的角度数据。")
    else:
        # 提取从第20个 stride 的 Heel Strike 到第21个 stride 的 Heel Strike 之间的时间区间
        transition_start_time = stride_duration_info.iloc[10]['Heel Strike Time (s)'] 
        transition_end_time = stride_duration_info.iloc[11]['Heel Strike Time (s)']
        transition_angles = df[(df['Time (s)'] >= transition_start_time) & (df['Time (s)'] <= transition_end_time)][['Time (s)', 'roll(Nc)', 'pitch(Nc)', 'yaw(Nc)','gyro_x_f', 'gyro_y_f', 'gyro_z_f','p_z_f (m)', 'Position (m)']]
        try:
            with pd.ExcelWriter(file_path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
                transition_angles.to_excel(writer, sheet_name='20th to 21st Heel Strike Angles', index=False)
            print("从第20个 stride 的 Heel Strike 到第21个 stride 的 Heel Strike 角度数据已成功提取并保存。")
        except Exception as e:
            print(f"保存跨 stride 角度数据时发生错误：{e}")

#新增：在可视化中标出 mid-stance phase
def visualize_events_with_mid_stance(file_path, mid_swing_info, toes_off_info, heel_strike_info, mid_stance_df):
    df = pd.read_excel(file_path)
    time = df['Time (s)'].values
    newfilterg_gyro_y = df['newfilterg_gyro_y'].values
    newfilter_resultant_acc = df['newfilter_resultant_acc'].values

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    ax1.plot(time, newfilterg_gyro_y, label='Sagittal angular velocity', color='tab:blue')
    ax1.scatter(mid_swing_info['Time (s)'], mid_swing_info['newfilterg_gyro_y Value'],
                color='green', label='Mid-swing')
    ax1.scatter(toes_off_info['Time (s)'], toes_off_info['newfilterg_gyro_y Value'],
                color='red', label='Toe off')
    ax1.set_ylabel('Filtered sagittal angular velocity (degree/second)')
    ax1.set_title('Sagittal angular velocity signal')
    ax1.legend(loc='upper right')
    
    # 绘制 newfilter_resultant_acc 信号
    ax2.plot(time, newfilter_resultant_acc, label='Norm of acceleration', color='tab:orange', alpha=0.6)
    ax2.scatter(heel_strike_info['Time (s)'], heel_strike_info['newfilter_resultant_acc Value'],
                color='blue', label='Heel strike')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Filtered norm acceleration (m/s^2)')
    ax2.set_title('Norm acceleration signal')
    ax2.legend(loc='upper right')
   
    ha = 0.1
    acc_th = 2
    gyro_th = 100
    lower_acc = (1 - ha) * acc_th
    upper_acc = (1 + ha) * acc_th
    lower_gyro = (1 - ha) * gyro_th
    upper_gyro = (1 + ha) * gyro_th

    fig2, (ax3, ax4) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
       # 绘制 resultant_acc 信号及其阈值
    ax3.plot(time, newfilter_resultant_acc, label='Resultant Acc', color='tab:blue')
    ax3.axhline(lower_acc, color='green', linestyle='--', label=f'Acc Lower ({lower_acc:.2f})')
    ax3.axhline(upper_acc, color='red', linestyle='--', label=f'Acc Upper ({upper_acc:.2f})')
    # 将 mid-stance 区域用阴影标记
    for i, row in mid_stance_df.iterrows():
        ax3.axvspan(row['Mid-Stance Start (s)'], row['Mid-Stance End (s)'], color='grey', alpha=0.3, 
                    label='Mid-Stance' if i == 0 else "")
    ax3.set_ylabel('Norm of acc')
    ax3.set_title('Resultant Acc with Thresholds and Mid-Stance Regions')
    ax3.legend(loc='upper right')
    
    # 绘制 resultant_gyro 信号及其阈值
    ax4.plot(time, newfilter_resultant_gyro, label='Resultant Gyro', color='tab:orange')
    ax4.axhline(lower_gyro, color='green', linestyle='--', label=f'Gyro Lower ({lower_gyro:.2f})')
    ax4.axhline(upper_gyro, color='red', linestyle='--', label=f'Gyro Upper ({upper_gyro:.2f})')
    for i, row in mid_stance_df.iterrows():
        ax4.axvspan(row['Mid-Stance Start (s)'], row['Mid-Stance End (s)'], color='grey', alpha=0.3, 
                    label='Mid-Stance' if i == 0 else "")
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Resultant Gyro')
    ax4.set_title('Resultant Gyro with Thresholds and Mid-Stance Regions')
    ax4.legend(loc='upper right')
    
    plt.tight_layout()
    plt.show()

# 主程序调用
file_path = 'Blue result.xlsx'  # 替换为你的文件路径
df = pd.read_excel(file_path)
newfilterg_gyro_y = df['newfilterg_gyro_y'].values
newfilter_resultant_acc = df['newfilter_resultant_acc'].values
newfilter_resultant_gyro = df['newfilter_resultant_gyro'].values
resultant_acc = df['resultant_acc'].values
resultant_gyro = df['resultant_gyro'].values
time = df['Time (s)'].values

# 初始使用固定 threshold3 = 4 进行事件检测
initial_threshold3 = 4
mid_swing_info, toes_off_info, heel_strike_info = detect_events_with_grouping(
    newfilterg_gyro_y, newfilter_resultant_acc, time, threshold=100, threshold2=100, threshold3=initial_threshold3)

# 计算站立相、摆动相和步态周期
stance_time_info = calculate_stance_times(heel_strike_info, toes_off_info)
swing_duration_info = calculate_swing_durations(heel_strike_info, toes_off_info)
stride_duration_info = calculate_stride_durations(stance_time_info, swing_duration_info)

# 检查是否满足条件：Swing Count == Stance Count + 1 == Stride Count + 1
if len(swing_duration_info) == len(stance_time_info) + 1 and len(swing_duration_info) == len(stride_duration_info) + 1:
    final_threshold3 = initial_threshold3
else:
    # 动态调整 threshold3：重置为 1，以 0.1 为间隔逐步增加
    final_threshold3 = 1
    max_threshold3 = 10  # 设置一个最大值，避免无限循环
    condition_met = False
    while final_threshold3 <= max_threshold3:
        mid_swing_info, toes_off_info, heel_strike_info = detect_events_with_grouping(newfilterg_gyro_y, newfilter_resultant_acc, time, threshold=150, threshold2=-150, threshold3=final_threshold3)
        stance_time_info = calculate_stance_times(heel_strike_info, toes_off_info)
        swing_duration_info = calculate_swing_durations(heel_strike_info, toes_off_info)
        stride_duration_info = calculate_stride_durations(stance_time_info, swing_duration_info)
        if len(swing_duration_info) == len(stance_time_info) + 1 and len(swing_duration_info) == len(stride_duration_info) + 1:
            condition_met = True
            break
        final_threshold3 += 0.1

    if not condition_met:
        print("动态 threshold3 调整未能满足条件，程序结束。")
        exit()

# 调用新版本函数，固定阈值分别为5和20
mid_stance_df = calculate_mid_stance_phases(newfilter_resultant_acc, newfilter_resultant_gyro, time, ha=0.1, T_min=0.1)
first_heel_strike_time = heel_strike_info['Time (s)'].iloc[0]
last_heel_strike_time = heel_strike_info['Time (s)'].iloc[-1]
mid_stance_df = mid_stance_df[(mid_stance_df['Mid-Stance Start (s)'] >= first_heel_strike_time) & (mid_stance_df['Mid-Stance End (s)'] <= last_heel_strike_time)]


# 计算速度、步长、角度等时空参数
df_with_velocity, rq_df = calculate_velocity_kf(file_path, heel_strike_info, toes_off_info, mid_stance_df)
start_time = toes_off_info['Time (s)'].iloc[0]
end_time   = heel_strike_info['Time (s)'].iloc[-1]
mask = (df_with_velocity['Time (s)'] >= start_time) & (df_with_velocity['Time (s)'] <= end_time)
avg_velocity = df_with_velocity.loc[mask, 'Velocity (m/s)'].mean()

df_with_position, rq_df = calculate_position_kf(df_with_velocity, mid_stance_df)
df[['p_z_f (m)', 'Position (m)']] = df_with_position[['p_z_f (m)', 'Position (m)']] 

stride_length_df = calculate_stride_lengths(df_with_position, stride_duration_info)

if {'g_acc_x', 'g_acc_y', 'g_acc_z', 'g_ang_vel_x', 'g_ang_vel_y', 'g_ang_vel_z'}.issubset(df.columns):
    df = calculate_q_madgwick(df, beta=0.1)
    df = calculate_euler_angles_from_q(df)
    df = correct_euler_drift(df, mid_stance_df)
    df = filter_euler_angles_lowpass(df, fs=100.0, cutoff=3, order=3)
df, event_angles_all, avg_mid_swing, avg_toes_off, avg_heel_strike = process_event_angles(df, mid_swing_info, toes_off_info, heel_strike_info)

if not mid_stance_df.empty:
    mid_times = mid_stance_df['Mid-time (s)'].values
    t = df['Time (s)'].values
    roll_nc  = df['roll(Nc)'].values
    pitch_nc = df['pitch(Nc)'].values
    yaw_nc   = df['yaw(Nc)'].values
    mid_time_angles = pd.DataFrame({
        'Event':    ['Mid-Time'] * len(mid_times),
        'Time (s)': mid_times,
        'roll(Nc)':  np.interp(mid_times, t, roll_nc),
        'pitch(Nc)': np.interp(mid_times, t, pitch_nc),
        'yaw(Nc)':   np.interp(mid_times, t, yaw_nc),
    })
    avg_mid_time_roll  = mid_time_angles['roll(Nc)'].mean()
    avg_mid_time_pitch = mid_time_angles['pitch(Nc)'].mean()
    avg_mid_time_yaw   = mid_time_angles['yaw(Nc)'].mean()

avg_stance_duration = stance_time_info['Stance Duration (s)'].mean()
avg_swing_duration = swing_duration_info['Swing Duration (s)'].mean()
avg_stride_duration = stride_duration_info['Stride Duration (s)'].mean()
avg_stride_length = stride_length_df['Stride Length (m)'].mean()
avg_mid_stance = mid_stance_df['Mid Stance Duration (s)'].mean()

experiment_time = (len(df) - 1) * 0.01
walking_time = heel_strike_info['Time (s)'].iloc[-1] - toes_off_info['Time (s)'].iloc[0]
step_cadence = 2 * 60 / avg_stride_duration

averages_df = pd.DataFrame({
    'Metric': [
        'Stance Duration (s)', 'Swing Duration (s)', 'Stride Duration (s)', 'Stride Length (m)','Average Velocity (m/s)',
        'Step Cadence (step/min)','Mid Stance Duration (s)', 
        'Toes-Off roll(Nc) (°)','Toes-Off pitch(Nc) (°)','Toes-Off yaw(Nc) (°)',
        'Heel-Strike roll(Nc) (°)','Heel-Strike pitch(Nc) (°)','Heel-Strike yaw(Nc) (°)',
        'Mid-Time roll(Nc) (°)','Mid-Time pitch(Nc) (°)','Mid-Time yaw(Nc) (°)',
        'Stance Count', 'Swing Count', 'Stride Count',
        'Experiment Time (s)', 'Walking Time (s)', 'Final threshold3'
    ],
    'Average': [
        avg_stance_duration, avg_swing_duration, avg_stride_duration, avg_stride_length, avg_velocity, 
        step_cadence, avg_mid_stance,
        avg_toes_off['roll'], avg_toes_off['pitch'], avg_toes_off['yaw'],
        avg_heel_strike['roll'], avg_heel_strike['pitch'], avg_heel_strike['yaw'],
        avg_mid_time_roll, avg_mid_time_pitch, avg_mid_time_yaw,
        len(stance_time_info), len(swing_duration_info), len(stride_duration_info),
        experiment_time, walking_time, final_threshold3, 
    ]
})

print(averages_df)

# 输出 Excel 文件，新增 mid-stance phase 的 sheet
with pd.ExcelWriter('Blue result gait SP.xlsx') as writer:
    mid_swing_info.to_excel(writer, sheet_name='Mid Swing', index=False)
    toes_off_info.to_excel(writer, sheet_name='Toes Off', index=False)
    heel_strike_info.to_excel(writer, sheet_name='Heel Strike', index=False)
    stance_time_info.to_excel(writer, sheet_name='Stance Time', index=False)
    swing_duration_info.to_excel(writer, sheet_name='Swing Duration', index=False)
    stride_duration_info.to_excel(writer, sheet_name='Stride Duration', index=False)
    mid_stance_df.to_excel(writer, sheet_name='Mid Stance', index=False)
    stride_length_df.to_excel(writer, sheet_name='Stride Length', index=False)
    df_with_velocity.to_excel(writer, sheet_name='Velocity', index=False)
    df_with_velocity,rq_df.to_excel(writer, sheet_name='Velocity RQ', index=False)
    df_with_position.to_excel(writer, sheet_name='Position', index=False)
    df_with_position,rq_df.to_excel(writer, sheet_name='Position QR', index=False)
    event_angles_all.to_excel(writer, sheet_name='Event Angles', index=False)
    mid_time_angles.to_excel(writer, sheet_name='Mid-Time Angles', index=False)
    averages_df.to_excel(writer, sheet_name='Averages', index=False)

df.to_excel('Blue result with angles.xlsx', index=False)
# extract_20th_stride_angles(df, stride_duration_info, swing_duration_info)
extract_20th_stride_angles(df, stride_duration_info)

#可视化：标出 mid-stance phase
visualize_events_with_mid_stance(file_path, mid_swing_info, toes_off_info, heel_strike_info, mid_stance_df)