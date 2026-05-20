import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 读取 Excel 文件
data = pd.read_excel("Blue result.xlsx")

# 提取需要的两列数据
resultant_acc = data['resultant_acc'].values
g_ang_vel_y = data['g_ang_vel_y'].values

# 采样间隔（例如 100 Hz 采样率）
d = 0.01

# ===== resultant_acc FFT =====
fft_resultant_acc = np.fft.fft(resultant_acc)
n_r = len(resultant_acc)
freq_r = np.fft.fftfreq(n_r, d=d)

mask_r = freq_r > 0
freq_r = freq_r[mask_r]
amp_r = np.abs(fft_resultant_acc)[mask_r]

# ===== g_ang_vel_y FFT =====
fft_g_ang_vel_y = np.fft.fft(g_ang_vel_y)
n_g = len(g_ang_vel_y)
freq_g = np.fft.fftfreq(n_g, d=d)

mask_g = freq_g > 0
freq_g = freq_g[mask_g]
amp_g = np.abs(fft_g_ang_vel_y)[mask_g]

# ===== 绘图 =====
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.plot(freq_r, amp_r)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.title("Frequency Spectrum of resultant acc")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(freq_g, amp_g)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.title("Frequency Spectrum of angular velocity (Y) in sagittal plane")
plt.grid(True)

plt.tight_layout()
plt.show()