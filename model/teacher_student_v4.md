# NAFNet V4 ｜ Encoder 4 的光學與特徵交互作用

## 訓練與推論

在已有資料與訓練環境的專案根目錄執行。若使用更新包，請在現有專案副本中依相對路徑合併檔案。包內沒有資料、預訓練權重或根目錄的 `config.py`。

```bash
python train.py --config-name NAFNet_V4 --dry-run
python train.py --config-name NAFNet_V4
```

啟動時會顯示 `[V4]`、`feature_pairs=9` 和 `extra student params=8,256`。預設從頭共同訓練 ONN、NAFNet Teacher 和 Student。單卡每批 40 張，累積 5 批。多卡可改用 `torchrun --nproc_per_node=2 train.py --config-name NAFNet_V4`，全域 batch 為 200，卡數須整除 200。

[設定檔](../config_lists/NAFNet_V4_config.py) 使用[相同的 ONN 與資料切分](../config_lists/NAFNet_TS_NAFNetT_ONN_v1_config.py)，沿用 V3 的 AdamW 與 500,000 步 cosine 排程，LR 從約 6.7082e-4 降至 1e-6。未套用歷史 V1 的中途重啟。以不同 `experiment_name` 區隔重跑的實驗。

- 權重與日誌位於 `checkpoints_weights/NAFNet_teacher_student_v4_NAFNetTeacher_ONN_v1/`。TensorBoard 可查看 `v4/gamma_abs_mean`、`train/PSNR` 和 `val/PSNR`。
- 續訓時將 V4 設定檔的 `resume_training` 設為 `True`，預設載入該實驗的 `last_checkpoint.pth`。不同版本的完整 checkpoint 不可混用。
- 訓練後以 `python test.py --config-name NAFNet_V4` 測試。實測相機強度可透過 `checkpoints.load_intensity_decoder` 載入 Student。保留訓練時的 `V4_CONFIG`，完整 checkpoint 會比對設定，純權重檔不含這些設定。

## 模型

[架構圖 PNG](../results/NAFNet_V4_architecture.png) · [向量圖 SVG](../results/NAFNet_V4_architecture.svg)

1. 100×100 強度圖在 NAFNet 反射補邊至 112×112。光學分支使用相同座標，將補邊遮掉。8×8 像素為一塊，14×14 個區塊對應 E4 的 196 個位置。每塊只用有效像素去均值和正規化。空間先驗 S 排除自身，依來源區塊的有效面積加權，再逐列正規化。
2. E4 第一個 NAFBlock 輸出 F。各位置沿通道做 LayerNorm，所得特徵投影為 V。計算特徵相似度前另減去各通道的空間平均。光學與特徵各自投影至 32 維，計算兩兩 cosine 相似度 Ci、Cf。
3. 設 m 為 `optical_mix`，預設 0.5。A 為 `S ⊙ exp((m Ci + (1 − m) Cf) / temperature)` 逐列正規化的結果。S、A 都是 196×196 矩陣。
4. 將 `F + γ ⊙ Linear((A − S) V)` 傳給 E4 第二個 NAFBlock。輸出接往同層 skip、下採樣及 E4 蒸餾。若各位置的 V 相同，修正理論上為零。γ 逐通道從零開始，其他 LIM 投影在 γ 離開零後才會收到非零梯度。
5. 預設 loss 為 Student MSE、Teacher MSE 與 0.05 倍的九組特徵 L1 平均之和。推論只使用強度圖，不需要 Teacher 或相位。
