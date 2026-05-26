import cv2
import math
import random
#BGR BLUE GREEN RED
# flag is the second and the optional parameter to be passed and it usually takes three types of values: 
#   cv2.IMREAD_COLOR 
#   cv2.IMREAD_GRAYSCALE 
#   cv2.IMREAD_UNCHANGED 
# By default, the value of this flag parameter is cv2.IMREAD_COLOR or 1.

img = cv2.imread("image_classific/assets/trees/tree1.jpg",  cv2.IMREAD_COLOR)

#img = cv2.resize(img, (400, 400))
# print(img.shape)
# img = cv2.resize(img, (0, 0), fx=0.5, fy=0.25)
# print(img.shape)
# img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
#cv2.imwrite to save img


for i in range(50, math.floor(img.shape[0]/2)):
    for j in range(150, math.floor(img.shape[1]/2)):
        img[i][j] = [random.randint(0,255),  random.randint(0,255), random.randint(0,255)]
        
        
cv2.imshow("Tree", img)
cv2.waitKey(0)
cv2.destroyAllWindows()