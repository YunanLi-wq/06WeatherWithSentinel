import pandas as pd
import os

class finder:
    def __init__(self):
        crops = pd.read_csv('/Users/liyunan/Data/01CNN/Field_information_winter_wheat.csv', index_col=0)
        Dirs = './2016_2020_Data_NDVI/'
        self.crops = crops

        self.Dirs = Dirs
    def getfile_name( self, file_dir):
        for root, dirs, files in os.walk(file_dir):
            #  print(root) #当前目录路径
            #  print(dirs) #当前路径下所有子目录
            #  print(files) #当前路径下所有非目录子文件
            return files

    def getdir_name(self, file_dir):
        for root, dirs, files in os.walk(file_dir):
            #  print(root) #当前目录路径
            #  print(dirs) #当前路径下所有子目录
            #  print(files) #当前路径下所有非目录子文件
            return dirs

    def makedir(self, pathname):
        if not os.path.exists(pathname):
            os.mkdir(pathname)