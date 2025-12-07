import cv2
import numpy as np

path1 = '3.png'

img1 = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)

# 获取图像的宽度和高度
height, width = img1.shape


# 使用canny边缘检测
edges = cv2.Canny(img1, 100, 200)
cv2.imwrite('edges_output.png', edges)

# 膨胀这个边缘检测
kernel = np.ones((5, 5), np.uint8)
dilated_edges = cv2.dilate(edges, kernel, iterations=1)

# 保存膨胀后的边缘检测结果
cv2.imwrite('dilated_edges_output.png', dilated_edges)

print(dilated_edges.shape)

#计算全变分
def total_variation(image):
    # 计算图像的梯度
    grad_x = np.diff(image, axis=1)
    grad_y = np.diff(image, axis=0)

    # 计算总变分
    tv = np.sum(np.abs(grad_x)) + np.sum(np.abs(grad_y))
    return tv

# 计算膨胀后的边缘检测的总变分
tv_value = total_variation(dilated_edges)
print(f'Total Variation of dilated edges: {tv_value}')

# 归一化全变分
normalized_tv = tv_value / (height * width)
print(f'Normalized Total Variation: {normalized_tv}')