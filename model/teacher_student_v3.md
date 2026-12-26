# V3 以平行分支補充 NAFNet 的重建特徵

## 開始實驗

在專案根目錄啟用原本的訓練環境，執行以下指令。[V3 設定檔](../config_lists/NAFNet_V3_config.py) 沿用[既有 NAFNet 實驗](../config_lists/NAFNet_TS_NAFNetT_ONN_v1_config.py) 的光學系統、資料切分與 Teacher 設定。同步到 server 時請保留這兩個檔案。使用 `--config-name` 時不必修改根目錄的 `config.py`。

```bash
python train.py --config-name NAFNet_V3 --dry-run
python train.py --config-name NAFNet_V3
python test.py --config-name NAFNet_V3
```

多卡訓練可將第二行改成 `torchrun --nproc_per_node=2 train.py --config-name NAFNet_V3`。預設按 `WORLD_SIZE` 切換，單卡每批 40 張、累積 5 批，多卡使用全域 batch 200、不累積。多卡數須整除 200。每輪最後一批可能較小。從頭訓練 500,000 次更新，AdamW 初始 LR 約 6.7082e-4，cosine 降至 1e-6。這是單次排程，和曾在第 336 輪重啟排程的 V1 有差異。比較架構時，建議以相同訓練設定重跑 V1，另換 `experiment_name` 保留歷史紀錄。

啟動時確認 `[V3]`、`teacher=NAFNet student=NAFNet feature_pairs=9` 和 `extra student params=30,984`。預設權重目錄為 `checkpoints_weights/NAFNet_teacher_student_v3_NAFNetTeacher_ONN_v1/`。續訓將 V3 設定檔的 `resume_training` 改為 `True`。首次訓練請設為 `False`。V1、V2 的完整 checkpoint 無法直接續訓 V3。

沿用自己的 server 設定時，在產生 `TRAIN_PATHS` 和 `TEST_PATHS` 前指定以下選項。沒有 `V3_CONFIG` 時會套用 [PatchConfig](latent_interaction.py) 預設值。凍結 ONN 與 Teacher 的兩階段流程沿用 [V1 的 Teacher-only 設定](baselines/README.md)。

```python
MODEL_CONFIG = dict(model_name="NAFNet", teacher_model_name="NAFNet",
                    training_mode="teacher_student_v3", fixed_teacher_and_onn=False,
                    experiment_name="ONN_v1")
```

## 融合與蒸餾

1. 主路徑直接接收相機強度。Teacher 使用強度、相位正弦與餘弦。兩者維持 V1 的四層 encoder、中間層與四層 decoder 共九組特徵蒸餾。
2. Student 的 LIM 從未補邊的 100×100 強度圖取 10×10 個 patch，計算區塊間的關係並聚合特徵。每個 32 維向量投影為 8×10×10，再還原成 8×100×100 的特徵圖。通道數跟隨 NAFNet 寬度。分支與主路徑共用相同的補邊位置，預設為 112×112。
3. 先取得最後的蒸餾特徵，再做 `F_fused = F_decoder1 + gamma * F_LIM`。最後經 `ending` 卷積，加回原始強度並裁切。Teacher 不使用 LIM。推論只需要強度圖，實測資料可用 `checkpoints.load_intensity_decoder` 載入。
4. 每個通道的 `gamma` 從零開始，分支投影採非零初始化。相同主幹權重下，第一次前向結果和 V1 一致。第一步先更新融合係數，係數離開零之後，重建梯度才能進入 LIM 內部。TensorBoard 的 `v3/gamma_abs_mean` 記錄各通道係數絕對值的平均。

預設聯合訓練使用 Student MSE、Teacher MSE 和 0.05 倍的平均特徵 L1。輸出蒸餾權重為零。V3 不讀取 `V2_CONFIG`，不使用光場或階段關係 loss。預設 Student 共有 489,873 個可訓練參數，包含 LIM 和融合係數，不含 ONN、Teacher 或蒸餾投影層。
