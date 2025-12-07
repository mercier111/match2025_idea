import paddlehub as hub
import cv2

ocr = hub.Module(name="ch_pp-ocrv3", enable_mkldnn=True)       # mkldnn加速仅在CPU下有效

img = cv2.imread('image-1.png')
i
result = ocr.recognize_text(images=[cv2.imread('image-1.png')])
                            
print(result)