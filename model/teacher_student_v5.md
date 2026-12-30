# NAFNet V5 光學訓練實驗

## 切換實驗

在根目錄 `config.py` 的 `MODEL_CONFIG` 把 `training_mode` 改為其中一個短名稱，保留 `model_name="NAFNet"`、`teacher_model_name="auto"`、`fixed_teacher_and_onn=False`。第一次訓練請用 `resume_training=False`。

| 短名稱 | 實驗 | Teacher 回傳至 ONN 的梯度 | 局部 CNN | 獨立設定檔 |
|---|---|---|---|---|
| `v5_1` | A | 逐步降至 0 | 無 | [NAFNet_V5_1](../config_lists/NAFNet_V5_1_config.py) |
| `v5_2` | B | 維持 100% | 有 | [NAFNet_V5_2](../config_lists/NAFNet_V5_2_config.py) |
| `v5_3` | C | 逐步降至 0 | 有 | [NAFNet_V5_3](../config_lists/NAFNet_V5_3_config.py) |

```bash
python train.py --dry-run
python train.py
python test.py
```

也可直接用 `python train.py --config-name NAFNet_V5_2` 選獨立設定檔。此時調整該檔的設定，測試時也要傳相同名稱。多卡例子為 `torchrun --nproc_per_node=2 train.py --config-name NAFNet_V5_2`。單卡每批 40 張、累積 5 批。多卡按全域 batch 200 平分，卡數須整除 200。

更新包需合併至已有 V4 與資料的專案。包內包含根目錄 `config.py`，若 server 已有自訂設定，請先保留該檔並比對後合併。三份獨立設定檔共用 [V1 設定](../config_lists/NAFNet_TS_NAFNetT_ONN_v1_config.py) 的 ONN 與資料。根目錄 `V5_USE_V1_ONN=True` 時，僅 V5 會套用這份三層可訓練 ONN。要改用根目錄的自訂光路，請設成 `False` 並確認已啟用可訓練材料層。

## 預設與監控

- 三組從頭訓練，使用 V1 的 NAFNet Student 與 Teacher、兩個 MSE 和 0.05 倍的九組特徵 L1 平均。皆不含 LIM。模型初始化 `model_seed=42`，資料分割另由 `DATASET_CONFIG["seed"]` 控制。AdamW 初始 LR 約 6.7082e-4，500,000 步 cosine 衰減至 1e-6。
- A、C 的 `decay_start=0.2`、`decay_end=0.7`。以已完成的更新步數除以 `max_iterations` 計算進度。前 100,000 步保留 Teacher 對 ONN 的梯度，之後線性降低，完成 350,000 步後歸零。Teacher 本身仍訓練，特徵蒸餾維持原設定。
- B、C 額外加入 `local_weight × local_mse`。局部解碼器有三層 3×3 卷積、16 個隱藏通道，感受野 7×7。只有這個分支將相機強度乘以 `local_input_gain=100`。訓練與測試的主 PSNR 都以 Student 計算，推論不需要 Teacher 和局部解碼器。
- `local_weight=None` 時，在第 0 步與每 500 步的第一個小批次，依照 Student MSE 和局部 MSE 各自對 ONN 的梯度範數校準。權重為 `min(1, 0.075 × ||g_student|| / max(||g_local||, 1e-12))`。這是校準時的目標，非每一步的保證值。多卡先合併各卡梯度。可調 `local_grad_ratio`、`calibration_interval`、`max_local_weight`，或將 `local_weight` 設為固定正數以停用校準。
- 檢查啟動資訊的 `[V5]`、`feature_pairs=9` 和 `encoder: 49,152 total, 49,152 trainable`。CSV 和 TensorBoard 記錄每輪平均 `v5/teacher_alpha`，B、C 另有 `v5/local_mse`、`v5/local_weight`。
- 短名稱會展開為 `teacher_student_v5_1` 等完整名稱。三組各有獨立權重與日誌目錄。重跑同一組請修改 `experiment_name`。續訓設 `resume_training=True`，預設載入同一組的 `last_checkpoint.pth` 並繼續更新步數、排程與局部權重。避免續訓時更改 `max_iterations`，因為這會改變 Teacher 梯度排程的進度比例。
