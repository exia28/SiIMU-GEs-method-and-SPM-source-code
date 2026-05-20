import os
import sys
import subprocess
import shutil
import pandas as pd
import csv

# ──────────── 公用工具 ────────────
def create_symlink(src, link_name):
    """Windows 创建符号链接；权限不足时返回 False"""
    try:
        if os.path.exists(link_name):
            os.remove(link_name)
        os.symlink(src, link_name)
        return True
    except Exception as e:
        print(f"【警告】创建符号链接失败: {e}")
        return False


# ──────────── 处理单个 CSV（WT01 / WT02）────────────
def process_single_file(data_path, file_tag, sp_folder,
                        auto_dir, script1, script2, norm_script,
                        invert_flag=False):
    """处理 WT01 或 WT02，并把结果移入指定 SP 文件夹"""
    csv_name = next((f for f in os.listdir(data_path) if file_tag in f), None)
    if not csv_name:
        print(f"【提示】{data_path} 中无 {file_tag}，跳过。")
        return

    src_csv = os.path.join(data_path, csv_name)
    imu_xlsx = os.path.join(auto_dir, "Blue IMU input.xlsx")   # 临时文件

    # ---------- A. CSV → Excel（删除空列 + 数值化） ----------
    try:
        with open(src_csv, newline='', encoding='utf-8') as f:
            rows = list(csv.reader(f))
        if not rows:
            raise ValueError("CSV 空文件")

        # 1. 删整列空列
        head = rows[0]
        empty_idx = [
            j for j in range(len(head))
            if all(len(r) <= j or not r[j].strip() for r in rows[1:])
        ]
        rows = [[v for j, v in enumerate(r) if j not in empty_idx] for r in rows]

        # 2. 行列数一致
        exp = len(rows[0])
        for i, r in enumerate(rows):
            if len(r) > exp:
                rows[i] = r[:exp]
            elif len(r) < exp:
                rows[i] += [""] * (exp - len(r))

        df = pd.DataFrame(rows[1:], columns=rows[0])

        # 3. 数值化九列，最后只保留它们
        need_cols = [
            "Acceleration X(g)", "Acceleration Y(g)", "Acceleration Z(g)",
            "Angular velocity X(°/s)", "Angular velocity Y(°/s)", "Angular velocity Z(°/s)",
            "Angle X(°)", "Angle Y(°)", "Angle Z(°)",
            "Magnetic field X(ʯt)", "Magnetic field Y(ʯt)", "Magnetic field Z(ʯt)" ,
            "Quaternions 0()", "Quaternions 1()", "Quaternions 2()", "Quaternions 3()"
        ]
        for c in need_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df[[c for c in need_cols if c in df.columns]]

        df.to_excel(imu_xlsx, index=False)
        print(f"✓ 生成 {imu_xlsx}")
    except Exception as e:
        print(f"【错误】CSV→Excel 失败: {e}")
        return

    # ---------- B. 放到数据目录 (链接或复制) ----------
    link = os.path.join(data_path, "Blue IMU input.xlsx")
    if not create_symlink(imu_xlsx, link):
        shutil.copy(imu_xlsx, link)

    # ---------- C. 运行两个外部脚本 ----------
    try:
        subprocess.run([sys.executable, script1], cwd=data_path, check=True)
        subprocess.run([sys.executable, script2], cwd=data_path, check=True)
    except subprocess.CalledProcessError as e:
        print(f"【错误】外部脚本失败: {e}")
        os.remove(link)
        return

    # ---------- D. 把角度工作表提取为 gait angle.xlsx ----------
    angles_xlsx = os.path.join(data_path, "Blue result with angles.xlsx")
    if os.path.exists(angles_xlsx):
        try:
            df_ang = pd.read_excel(
                angles_xlsx, sheet_name="20th to 21st Heel Strike Angles"
            )
            cols_need = ["Time (s)", "roll(Nc)", "pitch(Nc)", "yaw(Nc)","gyro_x_f", "gyro_y_f", "gyro_z_f", "p_z_f (m)", "Position (m)"]
            df_ang = df_ang[[c for c in cols_need if c in df_ang.columns]]
            gait_xlsx = os.path.join(data_path, "gait angle.xlsx")
            df_ang.to_excel(gait_xlsx, index=False)
            
            # 调用归一化脚本；若是 WT02 / SP02 需要 --invert
            cmd = [sys.executable, norm_script]
            if invert_flag:
                cmd.append("--invert")
            subprocess.run(cmd, cwd=data_path, check=True)
        except Exception as e:
            print(f"【警告】归一化失败: {e}")

    # ---------- E. 清理临时文件 ----------
    for p in (link, imu_xlsx):
        if os.path.exists(p):
            os.remove(p)

    # ---------- F. 移动结果到 SP 文件夹 ----------
    sp_dir = os.path.join(data_path, sp_folder)
    os.makedirs(sp_dir, exist_ok=True)
    for f in os.listdir(data_path):
        if f.lower().endswith(".xlsx") and f != "Blue IMU input.xlsx":
            shutil.move(os.path.join(data_path, f), os.path.join(sp_dir, f))
    print(f"✓ {file_tag} 完成，结果在 {sp_dir}")


# ──────────── 遍历整体文件夹 ────────────
def main():
    base = os.path.dirname(os.path.abspath(__file__))
    imu_root = os.path.join(base, "IMU test")
    script1 = os.path.join(base, "1. Blue IMU coordinate conversion with angle calcualtion.py")
    script2 = os.path.join(base, "2. 3 gait events without window with velocity and stride length.py")
    norm_script = os.path.join(base, "normalization time with angle.py")

    valid = ["01","02","03","04","05","06","01b","02b","03b","04b","05b","06b"]

    for subj in os.listdir(imu_root):
        subj_path = os.path.join(imu_root, subj)
        if not (os.path.isdir(subj_path) and subj[0].isdigit()):
            continue
        print(f"\n== 被试 {subj} ==")
        for folder in os.listdir(subj_path):
            if folder not in valid:
                continue
            dp = os.path.join(subj_path, folder)
            if not os.path.isdir(dp):
                continue

            # ⬇️ 计算本数据夹属于哪一组
            first_group  = folder in {"01","02","03","01b","02b","03b"}
            second_group = folder in {"04","05","06","04b","05b","06b"}

            # 处理 WT01 → SP01
            invert_flag_wt01 = second_group          # 第二组才需要对 SP01 取反
            process_single_file(dp, "WT01", "SP01",
                                base, script1, script2, norm_script,
                                invert_flag=invert_flag_wt01)

            # 处理 WT02 → SP02
            invert_flag_wt02 = first_group           # 第一组才需要对 SP02 取反
            process_single_file(dp, "WT02", "SP02",
                                base, script1, script2, norm_script,
                                invert_flag=invert_flag_wt02)

if __name__ == "__main__":
    main()