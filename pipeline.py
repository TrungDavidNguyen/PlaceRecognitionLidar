import descriptor
import datamanager
import numpy as np

if __name__ == '__main__':
    lidar_scan = datamanager.load_lidar(r"C:\Users\david\Desktop\PlaceRecognitionLidar\dataset\2012-01-08\velodyne_sync\1326030975726043.bin")
    A = descriptor.M2DP(lidar_scan)
    print(A.shape)