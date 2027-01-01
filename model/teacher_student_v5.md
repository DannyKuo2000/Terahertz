# NAFNet V5 光學訓練實驗

## 切換實驗

在根目錄 `config.py` 的 `MODEL_CONFIG` 把 `training_mode` 改為其中一個短名稱，保留 `model_name="NAFNet"`、`teacher_model_name="auto"`、`fixed_teacher_and_onn=False`。第一次訓練請用 `resume_training=False`。

| 短名稱 | 實驗 | Teacher 回傳至 ONN 的梯度 | 局部 CNN | 獨立設定檔 |
|---|---|---|---|---|
| `v5_1` | A | 逐步降至 0 | 無 | [NAFNet_V5_1](../config_lists/NAFNet_V5_1_config.py) |
| `v5_2` | B | 維持 100% | 有 | [NAFNet_V5_2](../config_lists/NAFNet_V5_2_config.py) |
| `v5_3` | C | 逐步降至 0 | 有 | [NAFNet_V5_3](../config_lists/NAFNet_V5_3_config.py) |
| `v5_4` | D | 同 A，後期再調降特徵蒸餾 | 無 | [NAFNet_V5_4](../config_lists/NAFNet_V5_4_config.py) |

```bash
python train.py --dry-run
python train.py
python test.py
```

也可直接用 `python train.py --config-name NAFNet_V5_2` 選獨立設定檔。此時調整該檔的設定，測試時也要傳相同名稱。多卡例子為 `torchrun --nproc_per_node=2 train.py --config-name NAFNet_V5_2`。單卡每批 40 張、累積 5 批。多卡按全域 batch 200 平分，卡數須整除 200。

更新包需合併至已有 V5 與資料的專案。若 server 已有自訂設定，請先保留該檔並比對後合併。四份獨立設定檔共用 [V1 設定](../config_lists/NAFNet_TS_NAFNetT_ONN_v1_config.py) 的 ONN 與資料。根目錄 `V5_USE_V1_ONN=True` 時，僅 V5 會套用這份三層可訓練 ONN。要改用根目錄的自訂光路，請設成 `False` 並確認已啟用可訓練材料層。

## NAFNet 尺寸對照

在根目錄 `config.py` 保持 `training_mode="v5_4"`，首次訓練設 `resume_training=False`。下列兩項用來切換尺寸，`python train.py` 和 `python test.py` 共用設定。獨立的 `--config-name` 設定檔不會套用這兩項。

```python
NAFNET_SIZE = "SIDD32"
NAFNET_SCALE_TEACHER = False
```

| NAFNET_SIZE | 起始通道 | Encoder blocks | Middle | Decoder blocks | 單通道 Student 參數 |
|---|---:|---|---:|---|---:|
| small | 8 | 1, 2, 2, 2 | 2 | 1, 2, 1, 1 | 458,889 |
| [GoPro32](https://github.com/megvii-research/NAFNet/blob/main/options/train/GoPro/NAFNet-width32.yml) | 32 | 1, 1, 1, 28 | 1 | 1, 1, 1, 1 | 17,110,753 |
| [SIDD32](https://github.com/megvii-research/NAFNet/blob/main/options/train/SIDD/NAFNet-width32.yml) | 32 | 2, 2, 4, 8 | 12 | 2, 2, 2, 2 | 29,158,561 |
| [GoPro64](https://github.com/megvii-research/NAFNet/blob/main/options/train/GoPro/NAFNet-width64.yml) | 64 | 1, 1, 1, 28 | 1 | 1, 1, 1, 1 | 67,886,529 |
| [SIDD64](https://github.com/megvii-research/NAFNet/blob/main/options/train/SIDD/NAFNet-width64.yml) | 64 | 2, 2, 4, 8 | 12 | 2, 2, 2, 2 | 115,980,609 |

各組沿用 THz 的 100×100 輸入、112×112 補邊、全域平均池化及 V5 訓練設定。只採用官方通道數和區塊數。GoPro 官方使用的 NAFNetLocal 局部池化和原始 RGB 資料流程均未套用。

1. 用 `small` 作基準。將 `NAFNET_SIZE` 改為 `SIDD32`，保持 `NAFNET_SCALE_TEACHER=False`，觀察 Student 放大和對應投影層改變後的影響。Teacher 仍與 ONN 一起訓練。
2. 同一個尺寸改成 `NAFNET_SCALE_TEACHER=True`，觀察放大 Teacher 的額外效果。兩個分支的推論模型尺寸相同。
3. 新實驗的輸出目錄會自動加上 `_SIDD32_student` 或 `_SIDD32_both`。小模型的 checkpoint 無法用於大模型續訓。日後恢復同一分支請設 `resume_training=True` 並使用 `resume_checkpoint_path="last"`。
4. 比較相同更新步數的驗證 PSNR、最後 50 輪平均，以及各組最佳驗證權重的測試 PSNR。保留一致的資料切分和排程。若差距很小，建議換 seed 重跑確認。

大模型單卡預設寬 32 每批 20 張、累積 10 批，寬 64 每批 5 張、累積 40 批。有效 batch 均為 200。大模型保留 best 和 last 的模型與完整 checkpoint，省去每次進步時另存的歷史檔案。若要追蹤中間權重，請將 `save_best_history` 改為 `True`。

## V5_4 與 V5_1 的對照

根目錄 `config.py` 選 `v5_4` 後可直接執行 `python train.py`。預設從頭跑。若要節省前 70% 的計算量，可從 V5_1 的完整 checkpoint 分支。固定同一份資料、訓練步數、有效 batch 和 LR 排程。

| 已完成更新次數 | Teacher MSE 回傳到 ONN 的倍率 | Feature KD 權重 |
|---|---:|---:|
| 0–100,000 | 1 | 0.05 |
| 100,000–350,000 | 1 → 0 | 0.05 |
| 350,000–450,000 | 0 | 0.05 → 0 |
| 450,000–500,000 | 0 | 0 |

設定 `V5_CONFIG["kd_decay_start"]` 與 `kd_decay_end` 可改變線性衰減的起訖比例。倍率乘上 `TEACHER_CONFIG["feature_distillation_weight"]`，同步縮放特徵 loss 回傳給 Student、ONN 與投影層的梯度。梯度範數仍會隨資料和權重變化。Teacher 自己的 MSE 繼續訓練，預設影像蒸餾權重為 0。最後 10% 只有 Student 重建誤差影響 Student 和 ONN。CSV 的 `v5_kd_weight` 和 TensorBoard 的 `v5/kd_weight` 顯示每輪平均有效權重。

從 V5_1 分支時，建議取不晚於 350,000 步且最接近這個步數的完整 checkpoint，並讓 V5_1 照原排程跑完。每輪 536 步時，epoch 652 共 349,472 步。可在當時另存 `last_checkpoint.pth`，或使用較早的 `checkpoints/epoch*.pth`。在 `TRAINING_CONFIG` 內修改下列欄位，路徑換成選定檔案。

```python
"resume_training": True,
"resume_checkpoint_path": "./checkpoints_weights/NAFNet_teacher_student_v5_1_NAFNetTeacher_ONN_v1/last_checkpoint.pth",
"reset_scheduler_on_resume": False,
"resume_learning_rate": None,
```

先用 `python train.py --dry-run` 確認步數、LR 和輸出目錄，再執行 `python train.py`。分支繼承 optimizer、scheduler 和累計步數，單獨記錄 V5_4 的最佳模型。日後繼續 V5_4 時把路徑改回 `"last"`，以免再次讀取 V5_1。若 V5_1 仍在訓練，請用固定檔名的快照以免兩次啟動讀到不同進度。

## 預設與監控

- 四組使用 V1 的 NAFNet Student 與 Teacher、兩個 MSE 和九組特徵 L1 平均，初始蒸餾權重 0.05。皆不含 LIM。模型初始化 `model_seed=42`，資料分割另由 `DATASET_CONFIG["seed"]` 控制。獨立設定檔與根目錄 V5_4 使用有效 batch 200，AdamW 初始 LR 約 6.7082e-4，500,000 步 cosine 衰減至 1e-6。根目錄 V5_1–3 的小模型單卡設定為有效 batch 100。重跑對照時請對齊有效 batch 和 LR。
- A、C 的 `decay_start=0.2`、`decay_end=0.7`。以已完成的更新步數除以 `max_iterations` 計算進度。前 100,000 步保留 Teacher 對 ONN 的梯度，之後線性降低，完成 350,000 步後歸零。Teacher 本身仍訓練，特徵蒸餾維持原設定。
- B、C 額外加入 `local_weight × local_mse`。局部解碼器有三層 3×3 卷積、16 個隱藏通道，感受野 7×7。只有這個分支將相機強度乘以 `local_input_gain=100`。訓練與測試的主 PSNR 都以 Student 計算，推論不需要 Teacher 和局部解碼器。
- `local_weight=None` 時，在第 0 步與每 500 步的第一個小批次，依照 Student MSE 和局部 MSE 各自對 ONN 的梯度範數校準。權重為 `min(1, 0.075 × ||g_student|| / max(||g_local||, 1e-12))`。這是校準時的目標，非每一步的保證值。多卡先合併各卡梯度。可調 `local_grad_ratio`、`calibration_interval`、`max_local_weight`，或將 `local_weight` 設為固定正數以停用校準。
- 檢查啟動資訊的 `[V5]`、`feature_pairs=9` 和 `encoder: 49,152 total, 49,152 trainable`。CSV 和 TensorBoard 記錄每輪平均 `v5/teacher_alpha`，B、C 另有 `v5/local_mse`、`v5/local_weight`。
- 短名稱會展開為 `teacher_student_v5_1` 等完整名稱。四組各有獨立權重與日誌目錄。重跑同一組請修改 `experiment_name`。續訓設 `resume_training=True`，預設載入同一組的 `last_checkpoint.pth` 並繼續更新步數、排程與局部權重。避免續訓時更改 `max_iterations`，因為這會改變 Teacher 與 KD 梯度排程的進度比例。
