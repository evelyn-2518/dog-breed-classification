# 狗品種影像分類（120 類）

大二下「深度學習」期末專題，四人小組合作。以遷移學習分辨 120 個狗品種，並比較不同模型、優化器、學習率排程與多模型融合的效果。

題目來自 Kaggle 競賽 [Dog Breed Identification](https://www.kaggle.com/competitions/dog-breed-identification)，評估指標為 log loss（越低越好）。

**只使用競賽資料的最佳成績：log loss 0.60968（三模型融合）**

## 目錄

- [任務與資料](#任務與資料)
- [方法](#方法)
- [實驗結果](#實驗結果)
- [結果分析](#結果分析)
- [專案結構](#專案結構)
- [執行方式](#執行方式)
- [限制與改進](#限制與改進)

## 任務與資料

| 項目 | 內容 |
|---|---|
| 訓練圖片 | 10,222 張 |
| 類別 | 120 個品種 |
| 每類張數 | 66～126 張 |
| 平均尺寸 | 約 443 × 387 |
| 缺失標籤 | 無 |

主要難點是每類圖片少、品種之間外觀相近，而且類別數量不平均。log loss 不只看答對與否，也會懲罰「很有把握但答錯」的預測，因此機率的準確度很重要。

各品種的圖片數量：

![各品種圖片數量](docs/images/breed_distribution.png)

資料分析見 `notebooks/00_eda.ipynb`。

## 方法

**資料處理**
- 依標籤把圖片整理到各品種資料夾，80% 訓練、20% 驗證
- 資料增強：隨機裁切縮放、水平翻轉、色彩變化、旋轉
- 單模型與雙模型實驗使用 224 × 224；實驗 13 先用 224，第 6 個 epoch 起改用 320

**模型**
- 單一模型：ImageNet 預訓練的 VGG16、Xception
- 雙模型融合：兩個骨幹各自擷取特徵，融合後再分類
- 三模型融合：凍結 Xception、ResNet50、Inception-ResNet-v2，把全域平均池化後的特徵串接

**訓練設定比較**
- 優化器：Adam、AdamW、SGD（momentum 0.9）
- 學習率排程：CosineAnnealingLR、ReduceLROnPlateau、Warmup + Cosine
- 正則化：Label Smoothing、Mixup、Dropout、Early Stopping

## 實驗結果

Log loss 是當時每次實驗記錄的 Kaggle 成績；驗證準確率取自 notebook 輸出中最高的一次。

| # | 模型 | 訓練設定 | 最佳驗證準確率 | Log loss |
|---|---|---|---|---|
| 01 | VGG16 | Adam，10 epochs | 76.08% | 1.02141 |
| 02 | VGG16 | Adam，50 epochs | 76.13% | 1.28592 |
| 03 | Xception | SGD + Mixup | 80.77% | 0.78365 |
| 04 | Xception | SGD + Plateau，30 epochs | 82.93% | 0.68410 |
| 05 | Xception | SGD + Plateau，50 epochs | 82.53% | 0.66227 |
| 06 | Xception | SGD + Cosine | 81.65% | 0.74982 |
| 07 | Xception | AdamW + Plateau | 71.77% | 1.17641 |
| 08 | Xception + ResNet50 | SGD + Plateau，30 epochs | 83.02% | 0.6553 |
| 09 | Xception + ResNet50 | SGD + Plateau，50 epochs | 82.68% | 0.67056 |
| 10 | Xception + Inception-ResNet-v2 | SGD + Plateau | 80.33% | 0.81449 |
| 11 | ResNet50 + Inception-ResNet-v2 | SGD + Plateau | 未保留 | 0.80398 |
| 12 | 三模型融合 | SGD，骨幹凍結 | 未保留 | **0.60968** |
| 13 | Xception + ResNet50 + 額外資料 | AdamW + Warmup Cosine | 95.67% | 0.17069（不可直接比較） |

### 關於實驗 13 的 0.17069

這個實驗額外加入 Stanford Dogs 資料集。競賽圖片本身就取自 Stanford Dogs，因此加入的資料很可能包含測試圖片，驗證集也可能混入重複圖片。

所以這個分數**可能受到資料洩漏影響，不能代表模型真正的能力**，也不能和其他實驗比較。

## 結果分析

- **骨幹的影響很大**：從 VGG16 換成 Xception，log loss 由 1.02 降到約 0.66。
- **優化器設定很關鍵**：同樣是 Xception，AdamW（學習率 0.001）只有約 72%，SGD 則超過 82%。這裡的學習率不同，不代表 AdamW 一定較差。
- **練更久不一定更好**：VGG16 練到 50 epochs 時，訓練準確率達 99.9%，驗證仍停在 76%，log loss 反而變差，是明顯的過擬合。
- **融合要看組合**：Xception + ResNet50 只比單一 Xception 略好；搭配 Inception-ResNet-v2 的雙模型反而退步。
- **三模型融合效果最好**：凍結骨幹、只訓練後面的分類層，減少了小資料集上的過擬合。

## 專案結構

```
dog-breed-classification/
├── notebooks/
│   ├── 00_eda.ipynb          資料分析
│   ├── 01～02                VGG16
│   ├── 03～07                Xception 與訓練設定比較
│   ├── 08～11                雙模型融合
│   ├── 12                    三模型融合（TensorFlow / Keras）
│   └── 13                    加入 Stanford Dogs
└── requirements.txt
```

實驗 01～11、13 使用 PyTorch（Xception 等模型來自 `timm`），12 使用 TensorFlow / Keras。

## 執行方式

建議在有 GPU 的 Google Colab 或 Kaggle 執行。

1. 安裝套件

   ```bash
   pip install -r requirements.txt
   ```

2. 到[競賽頁面](https://www.kaggle.com/competitions/dog-breed-identification/data)同意規則並下載資料，解壓縮成：

   ```
   dog-breed-identification/
   ├── labels.csv
   ├── train/
   └── test/
   ```

3. 開啟想執行的 notebook，由上往下執行。最後會產生可提交到 Kaggle 的 CSV。

部分 notebook 會用 `kaggle.json` 下載資料。**請勿把 `kaggle.json` 或印出其內容的輸出上傳到 GitHub。**

資料集、模型權重和提交檔沒有收錄；notebook 只保留訓練數據與部分圖表。

## 限制與改進

- 驗證集沿用訓練的資料增強，驗證數字會有些波動；應改用固定的前處理
- 沒有固定隨機種子，各實驗的切分不同，小幅差距不一定有意義
- 實驗 13 的測試時增強（TTA）準確率只有 3.90%，應是前處理有誤，沒有採用
- 後續可改用 K-fold 交叉驗證，並在加入外部資料前先移除重複圖片
