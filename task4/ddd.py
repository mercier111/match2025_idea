import cv2
import matplotlib.pyplot as plt
import numpy as np

# 图像路径
img_path = 'img/test.png'

# 读取图像
img = cv2.imread(img_path)
print(img.shape)
# 创建 ObjectnessBING 检测器
sa = cv2.saliency.ObjectnessBING_create()

# 加载预训练模型
sa.setTrainingPath('model')

# 检测目标

success, sa_map = sa.computeSaliency(img)

sa_map = sa_map[:100]

output = img.copy()

for i in range(0, 20):
	# extract the bounding box coordinates
	(startX, startY, endX, endY) = sa_map[i].flatten()
	
	# randomly generate a color for the object and draw it on the image

	color = np.random.randint(0, 255, size=(3,))
	color = [int(c) for c in color]
	cv2.rectangle(output, (startX, startY), (endX, endY), color, 2)
	# show the output image
cv2.imshow("Image", output)
cv2.waitKey(0)