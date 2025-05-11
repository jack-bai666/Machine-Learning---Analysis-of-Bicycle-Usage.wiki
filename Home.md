以下是在上述WIKI文档基础上，更详细地补充了基模型和元模型相关信息后的版本，包括基模型和元模型的具体定义、参数设置，以及它们在不同模型融合策略中的作用等内容。

# 基于机器学习模型二次融合的单车使用量回归分析

## 1. 项目概述
本项目旨在通过机器学习模型对单车使用量进行回归分析，预测单车的租赁次数。通过对数据的预处理、特征工程以及多种机器学习模型的训练和比较，最终实现对单车使用量的准确预测，并对模型进行可解释性分析。

## 2. 数据预处理
### 2.1 数据导入与基本信息查看
从 `./data/data.csv` 文件中读取数据，并使用 `parse_dates` 参数将 `datetime` 列转换为日期格式。数据包含10,886行和12列，各列信息如下：
| 列名         | 非空值数量 | 数据类型   | 描述                                                                 |
|--------------|------------|------------|----------------------------------------------------------------------|
| `datetime`   | 10,886     | `object`   | 日期和时间戳（每小时）                                               |
| `season`     | 10,886     | `int64`    | 季节：1 = 春季, 2 = 夏季, 3 = 秋季, 4 = 冬季                          |
| `holiday`    | 10,886     | `int64`    | 是否为假日（1 = 是, 0 = 否）                                          |
| `workingday` | 10,886     | `int64`    | 是否为工作日（既不是周末也不是假日，1 = 是, 0 = 否）                  |
| `weather`    | 10,886     | `int64`    | 天气状况：<br>1: 晴天, 少云, 部分多云<br>2: 雾 + 多云, 雾 + 碎云, 雾 + 少云<br>3: 小雪, 小雨 + 雷阵雨 + 散云, 小雨 + 散云<br>4: 大雨 + 冰雹 + 雷阵雨 + 雾, 雪 + 雾 |
| `temp`       | 10,886     | `float64`  | 温度（摄氏度）                                                       |
| `atemp`      | 10,886     | `float64`  | 体感温度（摄氏度）                                                   |
| `humidity`   | 10,886     | `int64`    | 相对湿度                                                             |
| `windspeed`  | 10,886     | `float64`  | 风速                                                                
| `count`      | 10,886     | `int64`    | 总租赁次数                                                           |

### 2.2 特征工程
从 `datetime` 列中提取 `month`、`day`、`weekday` 和 `hour` 等时间相关信息，并删除 `date` 和 `datetime` 列。处理后的数据形状会相应改变。

### 2.3 描述性统计
绘制离散特征对标签（`count`）的箱线图，以及连续特征之间的相关性热力图。通过热力图发现 `temp` 和 `atemp` 之间有很强的相关性，为避免多重共线性，删除 `atemp` 特征。

### 2.4 数据划分
将数据按照8:2的比例划分为训练集和测试集，使用 `train_test_split` 函数，并设置 `random_state` 确保每次划分结果一致。

### 2.5 异常值处理
通过箱线图发现 `humidity` 特征存在异常值，使用四分位数间距（IQR）计算异常值的上下界，并删除训练集中的异常值样本，同步删除 `y_train` 中对应的样本。

## 3. 回归任务 - 机器学习建模
### 3.1 线性回归
初始化线性回归模型，使用训练集训练模型，并对测试集进行预测。计算均方根误差（RMSE）评估模型性能，测试集RMSE约为147.1889。

### 3.2 Lasso回归
初始化Lasso回归模型，设置 `alpha` 参数进行训练和预测，计算RMSE约为147.1871。

### 3.3 弹性网
初始化弹性网络模型，设置 `alpha` 和 `l1_ratio` 参数，训练模型并预测，测试集RMSE约为147.1813。

### 3.4 支持向量机（SVR）
对数据进行标准化处理，初始化SVR模型，使用径向基函数（RBF）核，训练并预测，测试集RMSE约为135.0300。使用 `GridSearchCV` 进行参数调优，输出最优参数并重新训练模型。

### 3.5 KNN
初始化KNN回归模型，使用默认参数训练和预测，测试集RMSE约为121.3863。

### 3.6 随机森林
初始化随机森林回归模型，设置 `n_estimators` 参数，训练并预测，测试集RMSE约为63.3671。
#### 3.6.1 第一次调参
使用 `GridSearchCV` 进行参数调优，参数网格包括 `n_estimators`、`max_depth`、`min_samples_split`、`min_samples_leaf`、`max_features` 等参数。执行网格搜索，输出最优参数并使用最优参数重新训练模型。
#### 3.6.2 第二次调参
在默认参数基础上，定义小范围参数网格，包括 `n_estimators`、`max_features`、`max_depth`、`min_samples_split`、`min_samples_leaf` 等参数。使用 `GridSearchCV` 进行二次调参，执行网格搜索，输出最优参数并使用最优参数重新训练模型。调参后测试集RMSE有所降低。

### 3.7 XGBoost
初始化XGBoost回归模型，使用默认参数训练和预测，测试集RMSE约为53.1942。打印默认参数，并使用 `GridSearchCV` 进行参数调优，参数网格包括 `n_estimators`、`max_depth`、`learning_rate`、`subsample`、`colsample_bytree`、`reg_alpha`、`reg_lambda` 等参数。
#### 3.7.1 第一次调参
执行网格搜索，输出最优参数并使用最优参数重新训练模型。
#### 3.7.2 第二次调参
在第一次调参结果基础上，进一步微调参数，如 `colsample_bytree`、`learning_rate`、`max_depth`、`n_estimators`、`reg_alpha`、`reg_lambda`、`subsample` 等。使用 `GridSearchCV` 进行二次调参，执行网格搜索，输出最优参数并使用最优参数重新训练模型。调参后测试集RMSE进一步降低。

### 3.8 LightGBM
初始化LightGBM回归模型，使用默认参数训练和预测，测试集RMSE约为55.3332。打印默认参数，并使用 `GridSearchCV` 进行参数调优，参数网格包括 `num_leaves`、`learning_rate`、`subsample`、`colsample_bytree` 等参数。
#### 3.8.1 第一次调参
执行网格搜索，输出最优参数并使用最优参数重新训练模型。
#### 3.8.2 第二次调参
在第一次调参结果基础上，微调参数，如 `colsample_bytree`、`learning_rate`、`num_leaves`、`subsample` 等。使用 `GridSearchCV` 进行二次调参，执行网格搜索，输出最优参数并使用最优参数重新训练模型。调参后测试集RMSE有所改善。

## 4. 模型融合
### 4.1 Stacking模型融合
#### 4.1.1 初始Stacking模型
定义基模型为：
- `knn`：KNeighborsRegressor()，即KNN回归模型，使用默认参数。
- `svr`：SVR()，即支持向量回归模型，使用默认参数。
- `linear`：LinearRegression()，即线性回归模型，使用默认参数。

定义元模型为：XGBRegressor(random_state = 42)，即XGBoost回归模型，设置随机种子为42。

创建Stacking回归器，使用5折交叉验证（cv = 5），使用所有CPU核心（n_jobs = 1）。训练Stacking模型，对测试集进行预测，测试集RMSE约为54.7550。由于基模型中可能存在表现较差的模型，尝试更换基模型和元模型进行改进。

#### 4.1.2 改进Stacking模型
定义新的基模型为：
- `rf`：RandomForestRegressor(max_depth = 20, max_features = 0.8, min_samples_leaf = 1, min_samples_split = 2, n_estimators = 120, random_state = 42)，即随机森林回归模型，使用调参后的最优参数。
- `xgb`：XGBRegressor(colsample_bytree = 1.0, learning_rate = 0.1, max_depth = 9, n_estimators = 150, reg_alpha = 0, reg_lambda = 1, subsample = 0.8, random_state = 42)，即XGBoost回归模型，使用调参后的最优参数。
- `lgbm`：LGBMRegressor(colsample_bytree = 1.0, learning_rate = 0.1, num_leaves = 100, subsample = 0.8, random_state = 42)，即LightGBM回归模型，使用调参后的最优参数。

定义新的元模型为：XGBRegressor(colsample_bytree = 0.9, learning_rate = 0.05, max_depth = 7, n_estimators = 200, reg_alpha = 0.1, reg_lambda = 0.5, subsample = 0.9, random_state = 42)，即XGBoost回归模型，微调参数。

创建新的Stacking回归器，使用所有CPU核心（n_jobs = -1）。训练新的Stacking模型，对测试集进行预测，测试集RMSE有所降低。

### 4.2 加权融合
定义基模型为：
- `rf`：RandomForestRegressor(max_depth = 20, max_features = 0.8, min_samples_leaf = 1, min_samples_split = 2, n_estimators = 120, random_state = 42)，即随机森林回归模型，使用调参后的最优参数。
- `xgb`：XGBRegressor(colsample_bytree = 1.0, learning_rate = 0.1, max_depth = 9, n_estimators = 150, reg_alpha = 0, reg_lambda = 1, subsample = 0.8, random_state = 42)，即XGBoost回归模型，使用调参后的最优参数。
- `lgbm`：LGBMRegressor(colsample_bytree = 1.0, learning_rate = 0.1, num_leaves = 100, subsample = 0.8, random_state = 42)，即LightGBM回归模型，使用调参后的最优参数。

训练基模型，获取每个模型的预测结果：
- `y_test_pred_rf`：随机森林模型对测试集的预测结果。
- `y_test_pred_xgb`：XGBoost模型对测试集的预测结果。
- `y_test_pred_lgbm`：LightGBM模型对测试集的预测结果。

定义权重搜索范围，通过网格搜索找到最优权重，加权平均预测结果，计算RMSE约为52.9433。

## 5. 可解释性分析
### 5.1 SHAP可解释性分析
初始化XGBoost回归模型并训练，使用SHAP库创建解释器，计算SHAP值。绘制SHAP汇总图（条形图和默认图），展示特征重要性和特征与SHAP值的关系。绘制依赖图，分析特征之间的交互效应，以及绘制单个样本的瀑布图，解释单个样本的预测结果。

### 5.2 PDPBox可解释性分析
使用 `pdpbox` 库计算部分依赖值（PDP），绘制部分依赖图，分析单个特征对预测结果的影响。计算两个特征的交互效应，绘制二维部分依赖图（contour图），展示两个特征之间的交互作用对预测结果的影响。

## 6. 总结
通过对多种机器学习模型的训练和比较，以及模型融合和可解释性分析，我们找到了表现较好的模型（加权融合模型），其测试集RMSE为52.9433。在模型训练过程中，通过多次调参，尤其是二次调参，各模型的性能都有不同程度的提升。同时，通过定义不同的基模型和元模型进行模型融合，进一步优化了模型的预测效果。通过SHAP和PDPBox进行可解释性分析，我们能够更好地理解模型的决策过程和特征的重要性，为进一步优化模型和业务决策提供了有力支持。在实际应用中，可以根据具体需求选择合适的模型，并结合可解释性分析结果进行调整和改进，以达到更好的预测效果。

希望这份更完善的WIKI文档能满足你的需求，若你还有其他意见或需要进一步修改的地方，请随时告诉我。 
