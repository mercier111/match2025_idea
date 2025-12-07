import cv2
import time
import numpy as np

img_path = 'img/test.png'

# 灰度化读进来
img = cv2.imread(img_path)
img_original = img.copy()
img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

cv2.imshow('img', img)
cv2.waitKey(0)
cv2.destroyAllWindows()

if np.mean(img) > 127:
    img = cv2.bitwise_not(img)



# 模板读入
# 第四个通道是alpha值
template_star = cv2.imread('star.png', cv2.IMREAD_UNCHANGED)  
template_circle = cv2.imread('circle.png', cv2.IMREAD_UNCHANGED)
template_gear = cv2.imread('gear.png', cv2.IMREAD_UNCHANGED)

mask_star = template_star[:, :, 3]  # 获取alpha通道作为mask
mask_circle = template_circle[:, :, 3]  # 获取alpha通道作为mask
mask_gear = template_gear[:, :, 3]  # 获取alpha通道作为mask
print(mask_star)
print(np.max(mask_star))
cv2.imshow('mask_star', mask_star)
cv2.imshow('mask_circle', mask_circle)
cv2.imshow('mask_gear', mask_gear)
cv2.waitKey(0)
cv2.destroyAllWindows()

_, mask_star = cv2.threshold(mask_star, 180, 255, cv2.THRESH_BINARY)
_, mask_circle = cv2.threshold(mask_circle, 180, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
_, mask_gear = cv2.threshold(mask_gear, 180, 255, cv2.THRESH_BINARY)

cv2.imshow('mask_star', mask_star)
cv2.imshow('mask_circle', mask_circle)
cv2.imshow('mask_gear', mask_gear)
cv2.waitKey(0)
cv2.destroyAllWindows()


# 将模板转换为灰度图
template_star = cv2.cvtColor(template_star, cv2.COLOR_BGRA2GRAY)
template_circle = cv2.cvtColor(template_circle, cv2.COLOR_BGRA2GRAY)
template_gear = cv2.cvtColor(template_gear, cv2.COLOR_BGRA2GRAY)



# 模板类
class_dict = {0:'Star' , 1:'Circle', 2:'Gear'}


# 模板匹配
def match_template(img, template, mask):
    result = cv2.matchTemplate(img, template, cv2.TM_CCORR_NORMED, mask=mask)
    threshold = 0.9
    print(result)
    yloc, xloc = np.where(result >= threshold)
    return xloc, yloc, result



# 使用template_gear进行模板匹配
xloc_gear, yloc_gear, result = match_template(img, template_gear, mask_gear)

cv2.imshow('Detected Gear result', result)
cv2.waitKey(0)
cv2.destroyAllWindows()

# xloc_star, yloc_star, result_star = match_template(img, template_star, mask_star)
# xloc_circle, yloc_circle, result_circle = match_template(img, template_circle, mask_circle)


# 在原图上绘制匹配结果
# for (x, y) in zip(xloc_gear, yloc_gear):
#     cv2.rectangle(img_original, (x, y), (x + template_gear.shape[1], y + template_gear.shape[0]), (0, 255, 0), 2)

# for (x, y) in zip(xloc_star, yloc_star):
#     cv2.rectangle(img_original, (x, y), (x + template_star.shape[1], y + template_star.shape[0]), (255, 0, 0), 2)

# for (x, y) in zip(xloc_circle, yloc_circle):
#     cv2.rectangle(img_original, (x, y), (x + template_circle.shape[1], y + template_circle.shape[0]), (0, 0, 255), 2)

# 显示结果
cv2.imshow('Detected Gear', img_original)
cv2.waitKey(0)
cv2.destroyAllWindows()