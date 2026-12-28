# 狗品種影像分類（120 類）

大二下「深度學習」期末專題，四人小組合作。題目是 Kaggle 競賽
[Dog Breed Identification](https://www.kaggle.com/competitions/dog-breed-identification)：
用 10,222 張訓練圖片分辨 120 個狗品種，評估指標為 log loss（越低越好）。

## 方法

以 ImageNet 預訓練模型做遷移學習，比較不同骨幹、優化器與學習率排程，再把多個模型的特徵融合後分類。

## 結果

分數是當時每次實驗記錄的 Kaggle log loss。

| Notebook | 模型 | Log loss |
|---|---|---|
| 01 | VGG16，10 epochs | 1.02141 |
| 02 | VGG16，50 epochs | 1.28592 |
| 03 | Xception + Mixup | 0.78365 |
| 04 | Xception，SGD，30 epochs | 0.68410 |
| 05 | Xception，SGD，50 epochs | 0.66227 |
| 06 | Xception，SGD + CosineAnnealingLR | 0.74982 |
| 07 | Xception，AdamW + ReduceLROnPlateau | 1.17641 |
| 08 | Xception + ResNet50，30 epochs | 0.6553 |
| 09 | Xception + ResNet50，50 epochs | 0.67056 |
| 10 | Xception + Inception-ResNet-v2 | 0.81449 |
| 11 | ResNet50 + Inception-ResNet-v2 | 0.80398 |
| 12 | 三模型融合 | **0.60968** |
| 13 | Xception + ResNet50，加入 Stanford Dogs | 0.17069（見下方說明） |

觀察：

- 同樣是 Xception，SGD 的結果明顯優於 AdamW 的設定。
- VGG16 與雙模型融合練更久都沒有進步，已經過擬合。
- 融合不一定更好，要看搭配的骨幹。

### 關於 0.17069

第 13 個實驗額外加入 Stanford Dogs 訓練。這個 Kaggle 競賽的圖片本身就取自 Stanford Dogs，
所以加入的資料很可能包含測試圖片，驗證集也可能有重複圖片。**這個分數不能和其他實驗直接比較**，
只用競賽資料的最佳成績是 0.60968。

## 執行方式

1. `pip install -r requirements.txt`
2. 到競賽頁面下載資料，解壓縮到 `dog-breed-identification/`
3. 建議使用有 GPU 的環境（原本在 Colab、Kaggle 執行），再開啟 `notebooks/`

Notebook 只保留訓練數據輸出；資料集、模型權重與提交檔沒有收錄。
