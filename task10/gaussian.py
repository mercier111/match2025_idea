import cv2
import time

import matplotlib.pyplot as plt

base_img = 'img/gaus.png'
noise_img = 'img/gaus_with_noise.png'

# 读取图片
base = cv2.imread(base_img)
noise = cv2.imread(noise_img)

# 转换为 RGB 格式（因为 OpenCV 默认是 BGR）
base = cv2.cvtColor(base, cv2.COLOR_BGR2RGB)
noise = cv2.cvtColor(noise, cv2.COLOR_BGR2RGB)
noise = cv2.resize(noise, (base.shape[1], base.shape[0]))

print(f"Base image shape: {base.shape}")
print(f"Noise image shape: {noise.shape}")

base = base[10:-10, 10:-10]  # 裁剪边缘
noise = noise[10:-10, 10:-10]  # 裁剪边缘

# 创建图形并显示两张图片
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(base)
plt.title('Base Image')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(noise)
plt.title('Noise Image')
plt.axis('off')

plt.tight_layout()
plt.show()

# 对noise边缘提取并展示
edges = cv2.Canny(noise, 20, 25)
plt.imsave('img/gaus_with_noise_edges.png', edges, cmap='gray')
plt.figure(figsize=(5, 5))
plt.imshow(edges, cmap='gray')
plt.title('Canny Edges of Noise Image')
plt.axis('off')
plt.show()

# 获取edge内的边缘点的个数
num_edges = cv2.countNonZero(edges)
print(f"Number of edge points in the noise image: {num_edges}")


# 对base边缘提取并展示
edges = cv2.Canny(base, 20, 25)
plt.imsave('img/gaus_edges.png', edges, cmap='gray')
plt.figure(figsize=(5, 5))
plt.imshow(edges, cmap='gray')
plt.title('Canny Edges of Base Image')
plt.axis('off')
plt.show()

# 获取edge内的边缘点的个数
num_edges = cv2.countNonZero(edges)
print(f"Number of edge points in the base image: {num_edges}")