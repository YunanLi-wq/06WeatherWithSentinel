import numpy as np

class Matrix:
    def __init__(self,number, X,y):
        self.number = number
        self.X = X
        self.y = y
        matrix = []
        for i in range(len(X)):
            eachrow = []
            for n in range(number + 1):  # [1,x,x^2,...x^n
                eachrow.append(X[i] ** n)
            matrix.append(eachrow)

        matrix = np.array(matrix)
        A_calculated, residuals, _, _ = np.linalg.lstsq(matrix, y, rcond=None)
        # print(np.linalg.inv(matrix.T @ matrix) @ matrix.T @ y)
        self.Xmatrix = matrix
        self.Amatrix = A_calculated
        y_pred = np.dot(matrix, A_calculated)
        self.y_pred = y_pred





