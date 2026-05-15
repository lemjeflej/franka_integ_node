'''
Define image class which read the image, extract chessboard corners find the homography
'''
import math

import cv2
import numpy as np


def zhang_calibrate(images):
    """Compute camera intrinsic matrix K from a list of Image objects (Zhang SVD).

    Args:
        images: list of Image instances with im_pts is not None
    Returns:
        np.ndarray: K (3×3)
    """
    V = np.vstack([im.construct_v() for im in images])
    _, _, Vt = np.linalg.svd(V)
    b = -Vt[-1]
    b11, b12, b22, b13, b23, b33 = b.tolist()
    v0    = (b12 * b13 - b11 * b23) / (b11 * b22 - b12**2)
    lam   = b33 - (b13**2 + v0 * (b12 * b13 - b11 * b23)) / b11
    alpha = math.sqrt(lam / b11)
    beta  = math.sqrt((lam * b11) / (b11 * b22 - b12**2))
    u0    = (b12 * v0 / b11) - (b13 / b11)
    c     = -b12 * alpha**2 * u0 / lam
    return np.array([[alpha, c, u0], [0, beta, v0], [0, 0, 1]])


def normalize_trans(points):
    """TODO: Compute a transformation which translates and scale the inputted points such that
        their center is at the origin and their average distance to the origin is sqrt(2) using Equation.(21)

    Args:
        points (np.ndarray): points to normalize, shape (n, 2)
    Return:
        np.ndarray: similarity transformation for normalizing these points, shape (3, 3)
    """
    #D'abord on extrait les x et les y
    Xs = points[:, 0]
    Ys = points[:, 1]
    
    #Ensuite on calcule les coord du barycentre
    u_bar = np.mean(Xs)
    v_bar = np.mean(Ys)
    barycentre = np.array([u_bar, v_bar])
    
    #Puis le facteur d'echelle
    distances = np.linalg.norm(points - barycentre, axis=1)
    s = np.sqrt(2)/np.mean(distances)
    
    #On construit Tp
    Tp = np.array([[s, 0, -s*u_bar],
				   [0, s, -s*v_bar], 
				   [0, 0, 1]])
    
    return Tp

def homogenize(points):
    """Convert points to homogeneous coordinate

    Args:
        points (np.ndarray): shape (n, 2)
    Return:
        np.ndarray: points in homogeneous coordinate (with 1 padded), shape (n, 3)
    """
    re = np.ones((points.shape[0], 3))  # shape (n, 3)
    re[:, :2] = points
    return re


class Image:
    """Provide operations on image necessary for calibration"""
    refine_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    def __init__(self, impath, square_size=0.02, debug=False):
        """
        Args:
            impath (str): path to image file
            square_size (float): size in meter of a square on the chessboard
        """
        self.im = cv2.imread(impath)
        self.square_size = 0.02
        self.rows = 7  # number of rows in the grid pattern to look for on the chessboard
        self.cols = 7  # number of columns in the grid pattern to look for on the chessboard
        self.im_pts = self.locate_landmark()  # pixel coordinate of chessboard's corners
        if self.im_pts is None:
            self.plane_pts = None
            self.H = None
            return
        # Canonical ordering: coin 0 = top-left, axis-1 goes right, axis-0 goes down.
        # A 7×7 square grid has 4-fold rotational ambiguity in findChessboardCorners.
        pts = self.im_pts.reshape(self.rows, self.cols, 2)
        # Step 1 — position: put coin 0 at the corner with min u+v (top-left in image)
        tl, tr, bl, br = pts[0, 0], pts[0, -1], pts[-1, 0], pts[-1, -1]
        case = int(np.argmin([tl[0]+tl[1], tr[0]+tr[1], bl[0]+bl[1], br[0]+br[1]]))
        if case == 1:    # top-right at [0,0] → flip columns
            pts = pts[:, ::-1]
        elif case == 2:  # bottom-left at [0,0] → flip rows
            pts = pts[::-1]
        elif case == 3:  # bottom-right at [0,0] → 180°
            pts = pts[::-1, ::-1]
        # Step 2 — major order: if axis-1 goes vertically (column-major), transpose
        if abs(pts[0, 1, 1] - pts[0, 0, 1]) > abs(pts[0, 1, 0] - pts[0, 0, 0]):
            pts = pts.transpose(1, 0, 2)
        self.im_pts = pts.reshape(-1, 2)
        self.plane_pts = self.get_landmark_world_coordinate()  # world coordinate of chessboard's corners
        self.H = self.find_homography()
        self.debug = debug
        self.im_name = impath[-5]

    def locate_landmark(self, draw_corners=False):
        """Identify corners on the chessboard such that they form a grid defined by inputted parameters

        Args:
            draw_corners (bool): to draw corners or not
        Return:
            np.ndarray: pixel coordinate of chessboard's corners, shape (self.rows * self.cols, 2)
        """
        # convert color image to gray scale
        gray = cv2.cvtColor(self.im, cv2.COLOR_BGR2GRAY)
        # find the chessboard corners
        ret, corners = cv2.findChessboardCorners(gray, (self.rows, self.cols), None)
        # if found, refine these corners' pixel coordinate & store them
        if ret:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), Image.refine_criteria)
            if draw_corners:
                cv2.drawChessboardCorners(self.im, (self.rows, self.cols), corners, ret)
                cv2.imshow('im', self.im)
                cv2.waitKey(0)
                cv2.destroyWindow('im')

        if corners is None:
            return None
        return corners.squeeze()

    def get_landmark_world_coordinate(self):
        """TODO: Compute 3D coordinate for each chessboard's corner. Assumption:

                * world origin is located at the 1st corner
                * x-axis is from corner 0 to corner 1 till corner 7,
                * y-axis is from corner 0 to corner 8 till corner 40,
                * distance between 2 adjacent corners is self.square_size
        Returns:
            np.ndarray: 3D coordinate of chessboard's corners, shape (self.rows * self.cols, 2)
        Pour ma culture-code: si tu veux eviter les boucles
		# Efficient grid coordinate generation using NumPy
		
		1. Automatically get index and (i, j) row-column pairs with np.ndindex:
		   for index, (i, j) in enumerate(np.ndindex(rows, cols)):
		
		2. Generate x and y coordinates for a grid:
		   - np.tile creates repeated x-coordinates for each row.
		   - np.repeat creates repeated y-coordinates for each column.
		   x_coords = np.tile(np.arange(cols) * square_size, rows)
		   y_coords = np.repeat(np.arange(rows) * square_size, cols)
		
		3. Combine x and y into a (rows * cols, 2) array with np.column_stack:
		   array = np.column_stack((x_coords, y_coords))
		
		# This approach avoids explicit loops, using NumPy's built-in functions for efficient coordinate generation.
        """
        world_corners = np.zeros((self.rows * self.cols, 2))  # shape (48, 2)
        index = 0 #pour rajouter les elements trouver dans l'array

        # Objectif: sachant que Z=0, on calcule X et Y pour construire plane_pts
        for i in range(self.cols):
            for j in range(self.rows):
                X = j * self.square_size
                Y = i * self.square_size  
                world_corners[index] = [X, Y]
                index += 1  
        return world_corners
         
    def find_homography(self):
        """TODO: Find the homography H that maps plane_pts to im_pts using Equation.(8)

        Return:
            np.ndarray: homography, shape (3, 3)
        """
        # get the normalize transformation
        T_norm_im = normalize_trans(self.im_pts)
        T_norm_plane = normalize_trans(self.plane_pts)
        
        
        # normalize image points and plane points
        norm_im_pts = (T_norm_im @ homogenize(self.im_pts).T).T  # shape (n, 3)
        norm_plane_pts = (T_norm_plane @ homogenize(self.plane_pts).T).T  # shape (n, 3)

        # DONE: construct linear equation to find normalized H using norm_im_pts and norm_plane_pts
        Q = []
        for i in range(len(norm_plane_pts)):
            X, Y = norm_plane_pts[i, 0], norm_plane_pts[i, 1]
            u, v = norm_im_pts[i, 0], norm_im_pts[i, 1]
            Q.append([-X, -Y, -1, 0, 0, 0, u * X, u * Y, u])
            Q.append([0, 0, 0, -X, -Y, -1, v * X, v * Y, v])
    
        Q = np.array(Q)
        
        # SVD TO SOLE Qh=0
        U, S, Vt = np.linalg.svd(Q)
        h = Vt[-1]  # The solution is the singular vector corresponding to the smallest singular value
        
        # DONE: find normalized H as the singular vector Q associated with the smallest singular value
        H_norm = h.reshape(3, 3)

        # DONE: de-normalize H_norm to get H
        H = np.linalg.inv(T_norm_im) @ H_norm @ T_norm_plane
        return H

    def construct_v(self):
        """TODO: Find the left-hand side of Equation.(16) in the lab subject

        Return:
            np.ndarray: shape (2, 6)
        """
        H = self.H
# Extraire (h1, h2, h3)
        h1 = H[:, 0]
        h2 = H[:, 1]
        h3 = H[:, 2]

# construire les vecteurs
        def v_ij(hi, hj):
                return np.array([
                    hi[0] * hj[0],  # h_i1 * h_j1
                    hi[0] * hj[1] + hi[1] * hj[0],  # h_i1 * h_j2 + h_i2 * h_j1
                    hi[1] * hj[1],  # h_i2 * h_j2
                    hi[2] * hj[0] + hi[0] * hj[2],  # h_i3 * h_j1 + h_i1 * h_j3
                    hi[2] * hj[1] + hi[1] * hj[2],  # h_i3 * h_j2 + h_i2 * h_j3
                    hi[2] * hj[2]   # h_i3 * h_j3
                ])

# Construct v12 and v11 - v22
        v12 = v_ij(h1, h2)
        v11 = v_ij(h1, h1)
        v22 = v_ij(h2, h2)

# Stacker les deux equations pour former v
        v = np.vstack([v12, v11 - v22])

        return v

    def find_extrinsic(self, K):
        """TODO: Find camera pose w.r.t the world frame defined by the chessboard using the homography and camera intrinsic
            matrix using Equation.(18)

        Arg:
            K (np.ndarray): camera intrinsic matrix, shape (3, 3)
        Returns:
            tuple[np.ndarray]: Rotation matrix (R) - shape (3, 3), translation vector (t) - shape (3,)
        """
        H = self.H  
        h1 = H[:, 0]
        h2 = H[:, 1]
        h3 = H[:, 2]

        # the scaling factor v (nu) = 1 / || K^-1 * h1 ||
        K_inv = np.linalg.inv(K)
        v = 1 / np.linalg.norm(K_inv @ h1)
    
        # rotation vectors r1, r2, and r3
        r1 = v * (K_inv @ h1)
        r2 = v * (K_inv @ h2)
        r3 = np.cross(r1, r2)  # Ensure orthonormality by computing cross product

        #  translation vector t
        t = v * (K_inv @ h3)

        # SVD sign is arbitrary: if tz < 0 the mire is "behind" the camera — flip.
        # Negating h flips r1, r2, t but leaves r3 = cross(r1, r2) unchanged.
        if t[2] < 0:
            r1, r2, t = -r1, -r2, -t

        # rotation matrix R
        R = np.column_stack((r1, r2, r3))  # Combine r1, r2, r3 as columns to form the 3x3 rotation matrix
    

        if self.debug:
            assert self.plane_pts is not None, "Finish function get_landmark_world_coordinate first"
            # create a matrix of size (npts, 4), each row stores [X, Y, 0, 1] which is the homogeneous 3d coordinate
            # of each corner of the chessboard
            points_3d = np.zeros((self.plane_pts.shape[0], 4))
            points_3d[:, :2] = self.plane_pts
            points_3d[:, -1] = 1.0
            # project those 3d points onto image plane using Equation.(1)
            points_2d = (K @ np.concatenate((R, t.reshape(3, 1)), axis=1) @ points_3d.T).T
            points_2d /= points_2d[:, -1].reshape(-1, 1)
            points_2d = np.floor(points_2d).astype(int)
            # draw a circle around each corner
            im_ = self.im.copy()
            for j in range(points_2d.shape[0]):
                cv2.circle(im_, (points_2d[j, 0], points_2d[j, 1]), 5, (0, 255, 0), -1)
            cv2.imshow(f"img{self.im_name}", im_)

        return R, t


if __name__ == '__main__':
    im_name = "img0.jpg"
    image = Image(f'imgs/{im_name}')
    image.locate_landmark(draw_corners=True)

    _plane_pts = image.get_landmark_world_coordinate()
    print(f"result of get_landmark_world_coordinate for {im_name}:\n{_plane_pts}")
    print("==============================================================\n")
    
    

    H = image.find_homography()
    print(f"result of find_homography for {im_name}:\nH = \n{H}")
    print("==============================================================\n")

    # test H
    print("Test the computed H using Equation.(7)")
    h = H.flatten()
    plane_pts = homogenize(image.plane_pts)
    residual_norm = []
    for i in range(image.im_pts.shape[0]):
        lhs = np.zeros((2, 9))  # initialize left-hand side of the Equation (7)
        lhs[0, :3] = plane_pts[i, :]
        lhs[0, -3:] = -image.im_pts[i, 0] * plane_pts[i, :]
        lhs[1, 3:6] = plane_pts[i, :]
        lhs[1, -3:] = -image.im_pts[i, 1] * plane_pts[i, :]

        residual = lhs @ h
        residual_norm.append(np.linalg.norm(residual))
        print('{}: res norm: '.format(i), residual_norm[i])

    print('---')
    print('res_norm min: ', min(residual_norm))
    print('res_norm max should be as close to 0 as possible: ', max(residual_norm))
    print("==============================================================")

    v = image.construct_v()
    print(f"result of construct_v for {im_name}")
    print('v.shape: ', v.shape)
    print("---")
    print(f"v = \n", v)
