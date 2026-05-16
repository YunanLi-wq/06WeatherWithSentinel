from filefilder import finder
import pandas as pd
import numpy as np
from Matrix import Matrix
from sklearn.metrics import mean_squared_error
import math
from datetime import datetime



Parameters = ['NDVI', 'NDMI', 'GDVI', 'GVMI', 'NDRE', 'EVI', 'NDII', 'NMDI',
       'GNDVI']
for p in Parameters:
    orginaldir = './DailyFolder/'+p+'Daily/'
    filelist = finder().getfile_name(orginaldir)
    resultdir = './MatrixResult/'+p+'ModelPredictionResult/'
    finder().makedir(resultdir)
    # for f in range(1):

    for f in range(len(filelist)):
        print('*******',f,'************')
        if '.csv' in filelist[f]:
            file =  filelist[f].replace('.csv','')
            a =file.split('_')
            CFT = int(a[0])
            year = int(a[1])
            df = pd.read_csv(orginaldir+filelist[f],index_col=0)
            y = np.array(df[p])
            X = np.array(df['DaysAfterSowing'])
            result = pd.DataFrame()
            for n in range(1,21):
                matrixresult = Matrix(n, X, y)
                y_pred = matrixresult.y_pred
                result['Round'+str(n)] = y_pred
            result.to_csv(resultdir+filelist[f])
        # MSE = mean_squared_error(y, y_pred)
        # print(MSE)