![alt text](image.png)

1. 题目分析
这类图像主要是将曲线直接贴到原图上，为了保护真人验证的成功率，一般线条颜色都和图像里的其他线条会有一个明显区分。我们这里就想着利用这个特点，用显著性检测来试试把这个曲线分开。
2. 显著性检测
这种经典问题`opencv`一般都提供了现成的工具。我们拿来试一下，效果其实还不错。
![alt text](assert/saliency_map2.png)
然后就是常规操作，先二值化。
![alt text](assert/binary_saliency_map2.png)
然后做一个骨架提取
![alt text](assert/skeleton_saliency_map2.png)
最后回到彩图上来找线条，利用这个曲线颜色均匀的性质来聚类也好，用动量真的走一下也好，当然也可以按像素直接分一下。
![alt text](assert/filtered_base2.png)