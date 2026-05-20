import sys, os
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# ---------- 核心归一化函数 ----------
def normalize_gait_cycle(df,time_col="Time (s)",angle_cols=("roll(Nc)", "pitch(Nc)", "yaw(Nc)", "gyro_x_f", "gyro_y_f", "gyro_z_f", "p_z_f (m)", "Position (m)"),n_points=100):
    """
    将一个 HS→HS 区间归一化采样。
    最终返回 0,1,2,...,100 共 101 点。
    """
    # ① 原始时间标准化到 0–1
    t = df[time_col].values
    t_norm = (t - t[0]) / (t[-1] - t[0])

    # ② 目标采样点：0, 1/n_points, 2/n_points, …, 1
    target_t = np.linspace(0.0, 1.0, n_points + 1)     # 含 0

    # ③ 线性插值
    out = pd.DataFrame({"Gait Cycle(%)": np.arange(0, n_points + 1)})
    for col in angle_cols:
        f = interp1d(t_norm, df[col].values,
                     kind="linear", fill_value="extrapolate")
        out[col] = f(target_t)
    return out

# ---------- 主程序 ----------
def main():
    invert = "--invert" in sys.argv
    infile  = "gait angle.xlsx"
    outfile = "gait angle result.xlsx"

    if not os.path.exists(infile):
        raise FileNotFoundError(f"未找到 {infile}")

    df = pd.read_excel(infile)
    req = ["Time (s)", "roll(Nc)", "pitch(Nc)", "yaw(Nc)","gyro_x_f", "gyro_y_f", "gyro_z_f", "p_z_f (m)", "Position (m)"]
    miss = [c for c in req if c not in df.columns]
    if miss:
        raise ValueError(f"缺少列: {miss}")

    df[req] = df[req].apply(pd.to_numeric, errors="coerce")

    # 归一化
    res = normalize_gait_cycle(df)

    # 若需反向（SP02 情况）
    if invert:
        res["roll(Nc)"] *= -1
        res["yaw(Nc)"]  *= -1
        res["gyro_x_f"] *= -1
        res["gyro_z_f"] *= -1

    res.to_excel(outfile, index=False)
    print("✓ gait angle result.xlsx 已生成，含 0–100% 共 101 点")

if __name__ == "__main__":
    main()
