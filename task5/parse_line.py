import cv2
import matplotlib.pyplot as plt
import time 

# 加载图像
img_path = 'img/line.png'
image = cv2.imread(img_path)

# 转换为灰度图像
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

start = time.time()
# 使用 Canny 边缘检测
edges = cv2.Canny(gray, 150, 200)
print(f"Canny 边缘检测耗时: {time.time() - start:.10f} 秒")

# 查找轮廓
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 可视化结果
output_image = image.copy()
for contour in contours:
    # 绘制轮廓
    cv2.drawContours(output_image, [contour], -1, (0, 255, 0), 1)

# 转换为 RGB 格式以便使用 matplotlib 显示
cv2.imwrite('img/line_canny.png', output_image)
output_image = cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB)


# 显示图像
plt.figure(figsize=(10, 10))
plt.imshow(output_image)
plt.axis('off')
plt.show()