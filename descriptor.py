import numpy as np
from scipy.linalg import svd
from sklearn.decomposition import PCA

def M2DP(data):
    """
    Multiview 2D projection (M2DP) descriptor.

    Input:
        data : n*3 ndarray
            Point cloud. Each row is [x, y, z]
    Output:
        desM2DP : 192*1 ndarray
            M2DP descriptor of the input cloud data
        A : 64*128 ndarray
            Signature matrix
    """

    # 1. Initialization
    numT = 16  # number of bins in theta
    numR = 8   # number of bins in rho
    numP = 4   # number of azimuth angles
    numQ = 16  # number of elevation angles

    # rotation invariant
    data = PCARotationInvariant(data)

    # azimuth and elevation lists
    azimuthList = np.linspace(-np.pi/2, np.pi/2, numP)
    elevationList = np.linspace(0, np.pi/2, numQ)

    # max distance
    rho2 = np.sum(data**2, axis=1)
    maxRho = np.sqrt(np.max(rho2))

    # signature matrix
    A = GetSignatureMatrix(azimuthList, elevationList, data, numT, numR, maxRho)

    # SVD and descriptor
    U, S, Vt = svd(A)
    desM2DP = np.concatenate([U[:, 0], Vt.T[:, 0]])

    return desM2DP


def GetSignatureMatrix(azimuthList, elevationList, data, numT, numR, maxRho):
    n_planes = len(azimuthList) * len(elevationList)
    A = np.zeros((n_planes, numT*numR))
    n = 0

    thetaList = np.linspace(-np.pi, np.pi, numT+1)
    rhoList = np.linspace(0, np.sqrt(maxRho), numR+1)**2
    rhoList[-1] += 1e-3  # make sure all points are included

    for azm in azimuthList:
        for elv in elevationList:
            # normal vector of the plane
            x, y, z = sph2cart(azm, elv, 1)
            vecN = np.array([x, y, z])

            # projection axes
            h = np.dot([1, 0, 0], vecN)
            c = h * vecN
            px = np.array([1, 0, 0]) - c
            py = np.cross(vecN, px)

            # project points onto plane
            pdata = np.stack([data @ px, data @ py], axis=1)

            # convert to polar coordinates
            theta, rho = cart2pol(pdata[:, 0], pdata[:, 1])

            # count points in bins
            bin_ = CountPoint(theta, thetaList, rho, rhoList)

            A[n, :] = bin_
            n += 1

    return A


def PCARotationInvariant(data):
    """
    Rotate point cloud so that x, y axes align with the first two principal components
    """
    mean_data = np.mean(data, axis=0)
    data_centered = data - mean_data

    pca = PCA(n_components=3)
    pca.fit(data_centered)
    pc = pca.components_

    X = data_centered @ pc[0, :].T
    Y = data_centered @ pc[1, :].T
    Z = data_centered @ pc[2, :].T

    return np.stack([X, Y, Z], axis=1)


def sph2cart(azimuth, elevation, r):
    """
    Convert spherical coordinates to Cartesian
    """
    x = r * np.cos(elevation) * np.cos(azimuth)
    y = r * np.cos(elevation) * np.sin(azimuth)
    z = r * np.sin(elevation)
    return x, y, z


def cart2pol(x, y):
    """
    Convert Cartesian to polar coordinates
    """
    theta = np.arctan2(y, x)
    rho = x**2 + y**2  # squared radius to match MATLAB code
    return theta, rho


def CountPoint(theta, thetaList, rho, rhoList):
    """
    Count points in 2D polar bins
    """
    bin_counts = np.zeros((len(thetaList)-1, len(rhoList)-1))
    for i in range(len(theta)-0):
        # find bin indices
        t_idx = np.searchsorted(thetaList, theta[i], side='right') - 1
        r_idx = np.searchsorted(rhoList, rho[i], side='right') - 1
        if 0 <= t_idx < len(thetaList)-1 and r_idx >= 0 and r_idx < len(rhoList)-1:
            bin_counts[t_idx, r_idx] += 1
    return bin_counts.flatten() / len(theta)  # normalize by number of points
