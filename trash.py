import numpy as np
from utils.io import read_H9

gt_path = "/media/yejin/Hello/RGBT_Dataset/LLVIP/infrared_homo_noisy/test_gt/190006.txt"

H_in2out = read_H9(gt_path)          # origin -> noisy
H_noisy2clean = np.linalg.inv(H_in2out)

print("H_in2out (clean->noisy):\n", H_in2out)
print("H_noisy2clean:\n", H_noisy2clean)