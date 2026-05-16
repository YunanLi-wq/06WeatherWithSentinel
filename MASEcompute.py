from filefilder import finder
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

def mean_absolute_percentage_error(y_true, y_pred):

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100



resultdir = './MSEresult/'
finder().makedir(resultdir)

Parameters = ['NDVI', 'NDMI', 'GDVI', 'GVMI', 'NDRE', 'EVI', 'NMDI',
       'GNDVI']
for p in Parameters:
    orginaldir = './DailyFolder/'+p+'Daily/'

    filelist = finder().getfile_name(orginaldir)
    result = pd.DataFrame()
    comparedir = './MatrixResult/' + p + 'ModelPredictionResult/'
    key = []
    for n in range(1, 21):
        key.append('Round'+str(n))
    result['K'] = key
    # print(len(key))
    for f in range(len(filelist)):
        print('*******',f,'************')
        if '.csv' in filelist[f]:
            file =  filelist[f].replace('.csv','')
            a =file.split('_')
            CFT = int(a[0])
            year = int(a[1])
            df = pd.read_csv(orginaldir+filelist[f],index_col=0)
            dfpredict = pd.read_csv(comparedir+filelist[f],index_col=0)

            mselist = []
            for n in range(1, 21):
                y = df[p]
                y_pred = dfpredict['Round'+str(n)]
                MSE = mean_squared_error(y, y_pred)
                # MAPE = mean_absolute_percentage_error(y, y_pred)
                mselist.append(MSE)
            result[file] = mselist

    result.to_csv(resultdir+p+'CompareWithOwnMSE.csv')
