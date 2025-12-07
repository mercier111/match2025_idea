![alt text](./img/image-1.png)
1. 题目分析
- 本题的验证码是通过扩散模型stabele diffusion生成的，虽然无法获得生成图片所用的权重，但可以大致猜出生成图片的过程使用了Controlnet。
- 思路是使用预训练的control net微调出一个区分性较好的特征向量。
2. 解决方案
[参考](https://github.com/mercier111/yuanrenxue_Instruct_clip)微调后的controlnet

