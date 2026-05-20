import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import spm1d


# 设置全局字体为 Times New Roman
mpl.rcParams['font.family'] = 'Times New Roman'
mpl.rcParams['font.size'] = 12  # 可根据需要调整字号

# =========================
# 1) 读取Excel数据
# =========================
# angleSL.xlsx：穿鞋（Shoe）的左脚数据
# angleBL.xlsx：不穿鞋（Bare）的左脚数据
file_shoe = "angleOL.xlsx"
file_bare = "angleTL.xlsx"

df_shoe = pd.read_excel(file_shoe)
df_bare = pd.read_excel(file_bare)

# -------------------------
# 数据格式说明：
# 第1列：Time(s) —— 0~100% 时间轴（长度 = Ntime）
# 第2列开始：1,2,3,...,126 —— 每一列是一个人的左脚曲线（共126人）
# 原始表格维度：(Ntime, 1+126)
# spm1d输入需要：(Nsubjects, Ntime)
# 因此需要转置
# -------------------------
time_shoe = df_shoe.iloc[:, 0].to_numpy()
time_bare = df_bare.iloc[:, 0].to_numpy()

Y_shoe = df_shoe.iloc[:, 1:].to_numpy().T   # (126, Ntime)
Y_bare = df_bare.iloc[:, 1:].to_numpy().T   # (126, Ntime)

# =========================
# 2) 基本一致性检查
# =========================
if len(time_shoe) != len(time_bare):
    raise ValueError("两份Excel的时间轴长度不一致(Time(s)行数不同)")

if not np.allclose(time_shoe, time_bare, atol=1e-8, rtol=1e-6):
    raise ValueError("两份Excel的Time(s)数值不一致，请确认时间轴完全相同。")

if Y_shoe.shape[0] != Y_bare.shape[0]:
    raise ValueError("两份Excel的受试者数量不一致(数据列数不同)")

if Y_shoe.shape[1] != Y_bare.shape[1]:
    raise ValueError("两份Excel的时间点数不一致(行数/时间点不同)")

# =========================
# 3) 缺失值处理（若存在NaN会导致统计失败）
# =========================
# 这里采用：对每个受试者曲线进行线性插值填补NaN
def interp_nan_per_row(Y: np.ndarray) -> np.ndarray:
    Y2 = Y.copy()
    x = np.arange(Y2.shape[1])
    for i in range(Y2.shape[0]):
        yi = Y2[i, :]
        mask = np.isfinite(yi)
        if mask.sum() == 0:
            raise ValueError(f"第{i+1}个受试者全为NaN，无法插值。")
        if mask.sum() < len(yi):
            Y2[i, ~mask] = np.interp(x[~mask], x[mask], yi[mask])
    return Y2

Y_shoe = interp_nan_per_row(Y_shoe)
Y_bare = interp_nan_per_row(Y_bare)

# =========================
# 4) 统计：配对t检验（同一批人：穿鞋 vs 不穿鞋）
# =========================
# 同一侧（左脚）同一批受试者的两种条件对比 -> 配对t检验
spm_t = spm1d.stats.ttest_paired(Y_shoe, Y_bare)

# RFT推断
spm_ti = spm_t.inference(alpha=0.05)

# =========================
# 5) 绘图：均值曲线 + SPM结果
# =========================
mean_shoe = Y_shoe.mean(axis=0)
mean_bare = Y_bare.mean(axis=0)

plt.figure(figsize=(8, 5))
plt.plot(time_shoe, mean_shoe, label="Mean Shoe condition")
plt.plot(time_bare, mean_bare, label="Barefoot condition")
plt.xlabel("Gait phases(%)")
plt.ylabel("Angle (degree)")
plt.title("Mean difference bewteen two conditions")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# ----------------------------------
# 图2：SPM{t} 结果（单独一个窗口）
# ----------------------------------
plt.figure(figsize=(8,5))
ax = plt.gca()
spm_ti.plot(ax=ax)
x = np.arange(len(time_shoe))

if spm_ti.h0reject:
    for c in spm_ti.clusters:
        e0, e1 = c.endpoints
        center = (e0 + e1) / 2.0
        t_center = np.interp(center, x, spm_ti.z)
        if c.p < 0.001:
            p_text = "p < 0.001"
        else:
            p_text = f"p = {c.p:.3f}"
        annotation = ax.annotate(p_text, xy=(center, t_center), xytext=(center, t_center + 0.3), fontsize=15, ha='center', arrowprops=dict(arrowstyle='-'))
        annotation.draggable(True)

percent_ticks = np.arange(0, 101, 10)  # 0,10,...,100
tick_positions = np.interp(percent_ticks, time_shoe, x)
ax.set_xticks(tick_positions)
ax.set_xticklabels([f"{int(p)}" for p in percent_ticks])
ax.set_xlabel("Gait phases(%)", fontsize=20)
ax.set_ylabel("SPM{t}", fontsize=20)
#ax.set_title("SPM{t}")
ax.text(0.02, 0.95, "K",transform=ax.transAxes,fontsize=30, fontweight='bold',va='top',ha='left')
plt.grid(True, alpha=0.3)
plt.show()

# plt.figure(figsize=(10, 7))

# # (A) 上图：两条件均值曲线（横轴用Time(s)的0-100%）
# ax1 = plt.subplot(2, 1, 1)
# ax1.plot(time_shoe, mean_shoe, label="Mean Shoe condition")
# ax1.plot(time_bare, mean_bare, label="Barefoot condition")
# ax1.set_xlabel("Gait phases(%)")
# ax1.set_ylabel("Angle (degree)")
# ax1.legend()
# ax1.grid(True, alpha=0.3)

# # (B) 下图：SPM{t}结果
# ax2 = plt.subplot(2, 1, 2)
# spm_ti.plot(ax=ax2)
# ax2.set_xlabel("Gait phases(%)")
# ax2.set_ylabel("SPM{t}")
# ax2.grid(True, alpha=0.3)

# plt.tight_layout()
# plt.show()

# =========================
# 6) 控制台输出：显著性结果摘要
# =========================
print("========= SPM 推断摘要 =========")
print(f"alpha = {spm_ti.alpha}")
print(f"z* (临界阈值) = {spm_ti.zstar:.4f}")
x = np.arange(time_shoe.size)

if spm_ti.h0reject:
    print("结论:存在显著差异(至少一个显著cluster)")
    for k, c in enumerate(spm_ti.clusters, start=1):

        # endpoints 可能是浮点数，表示连续域上的端点“位置”
        e0, e1 = c.endpoints

        # 将端点位置映射到真实时间轴（0-100%）
        t0 = np.interp(e0, x, time_shoe)
        t1 = np.interp(e1, x, time_shoe)

        print(f"- Cluster {k}: p={c.p:.4g}, 时间区间≈[{t0:.2f}, {t1:.2f}]")
else:
    print("结论:未发现显著差异(无显著cluster)")