import cv2

img_path = 'assert/case2.png'

# 读取图像
image = cv2.imread(img_path)

# 创建显著性检测器
saliency = cv2.saliency.StaticSaliencyFineGrained_create()

# 计算显著性图
success, saliency_map = saliency.computeSaliency(image)

if success:
    # 将显著性图转换为 0-255 范围
    saliency_map = (saliency_map * 255).astype("uint8")

    # 显示显著性图
    cv2.imshow("Saliency Map", saliency_map)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 保存显著性图
    cv2.imwrite("assert/saliency_map2.png", saliency_map)
else:
    print("显著性检测失败")


#将显著性图二值化
_, binary_saliency_map = cv2.threshold(saliency_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
# 显示二值化后的显著性图
cv2.imwrite("assert/binary_saliency_map2.png", binary_saliency_map)
cv2.imshow("Binary Saliency Map", binary_saliency_map)
cv2.waitKey(0)  
cv2.destroyAllWindows()

# 骨架细化
skeleton = cv2.ximgproc.thinning(binary_saliency_map)
# 显示骨架细化后的显著性图
cv2.imwrite("assert/skeleton_saliency_map2.png", skeleton)
cv2.imshow("Skeleton Saliency Map", skeleton)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 使用map过滤base里的像素
image[skeleton == 0] = [255, 255, 255]  # 将map中值为0的区域对应的base像素置为白色

# 可视化过滤后的base
cv2.imwrite("assert/filtered_base2.png", image)
cv2.imshow("Filtered Base Visualization", image)
cv2.waitKey(0)
cv2.destroyAllWindows()


