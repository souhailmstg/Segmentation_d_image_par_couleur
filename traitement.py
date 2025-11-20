import cv2
import numpy as np

def in_range_manual(img, lower, upper):
    mask = ((img[:,:,0] >= lower[0]) & (img[:,:,0] <= upper[0]) &
            (img[:,:,1] >= lower[1]) & (img[:,:,1] <= upper[1]) &
            (img[:,:,2] >= lower[2]) & (img[:,:,2] <= upper[2]))
    return mask.astype(np.uint8) * 255

def apply_mask_manual(img, mask):
    result = img.copy()
    result[mask == 0] = 0
    return result

def traiter_image(filepath, lower_hsv, upper_hsv, lower_lab, upper_lab):
    img_bgr = cv2.imread(filepath)
    if img_bgr is None:
        raise ValueError("Image non trouvée !")
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    mask_hsv = in_range_manual(hsv, lower_hsv, upper_hsv)
    result_hsv = apply_mask_manual(img_rgb, mask_hsv)

    mask_lab = in_range_manual(lab, lower_lab, upper_lab)
    result_lab = apply_mask_manual(img_rgb, mask_lab)

    return img_rgb, hsv, lab, mask_hsv, result_hsv, mask_lab, result_lab
