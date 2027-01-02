# NAFNet V6_1 平移實驗

## 執行

將更新包合併到已有 V5_4、V1 光學設定與資料的專案根目錄。若 server 有自訂參數，先備份並比對 `config.py`。本次預設為 `v6_1`、`small`、`ONN_v1`、`resume_training=False`。

```bash
python train.py --dry-run
python train.py
```

第一行用合成資料檢查前向和反向傳播。第二行從頭訓練。多卡可用 `torchrun --nproc_per_node=2 train.py`。完成後用 `python test.py`。若要完全獨立於根目錄設定，訓練與測試都加上 `--config-name NAFNet_V6_1`，並改用 [獨立設定檔](../config_lists/NAFNet_V6_1_config.py) 調參。兩種方式預設寫入同一組 V6_1 路徑，擇一執行。

- TensorBoard 存在 `runs/NAFNet_teacher_student_v6_1_NAFNetTeacher_ONN_v1/`。
- CSV、設定快照和權重存在 `checkpoints_weights/NAFNet_teacher_student_v6_1_NAFNetTeacher_ONN_v1/`。
- 中斷後將 `resume_training` 改成 `True`，保留 `resume_checkpoint_path="last"`，接續 V6_1 的 optimizer 和排程。若要重跑或改平移機率，請更換 `experiment_name` 並從頭訓練。將 `shift_probability` 設成 0 可做同設定的無平移對照。

## 唯一的訓練變因

沿用已存檔 V5_1 的 NAFNet Small Teacher 與 Student、三層可訓練 ONN、初始 seed 42、AdamW、500,000 次更新與 cosine 排程。單卡每批 40 張累積 5 批，多卡將 200 張分給各卡。Teacher 回傳到 ONN 的梯度倍率在 100,000 至 350,000 步之間由 1 線性降到 0。Feature KD 固定 0.05，Output KD 為 0，無 LIM 或局部 CNN。

從 [config.py](../config.py) 的 `V6_CONFIG` 調整平移。每張訓練影像獨立抽樣，預設 50% 原圖，向上、下、左、右各有 12.5% 機率移動 1 px。以 100×100 物體圖為座標，移出範圍的部分裁掉，空白補零，沒有旋轉或插值。平移後同一張圖送入 ONN，並用作 Teacher、Student 重建和 train PSNR 的 GT。每張圖只做一次光學模擬。驗證及測試原圖維持不變。

## 讀取結果

每輪以完整驗證集的原圖 Student loss 選 best。每 10 輪及最後一輪額外記錄下表，`shift_val_interval=0` 可關閉。CSV 欄名將斜線換成底線，未評估的輪次留空。固定從驗證集抽 768 張四周各有 2 px 空白的圖，seed 122，每批 64 張。比較時請保持這些條件一致。

| TensorBoard 指標 | 意義 | V5_4 最後權重參考值 |
|---|---|---:|
| `shift/clean_PSNR` | 同一子集原圖 | 30.0905 dB |
| `shift/1px_PSNR` | 上下左右各 1 px | 15.8937 dB |
| `shift/2px_PSNR` | 上下左右各 2 px，訓練未使用此距離 | 14.9794 dB |
| `shift/right1_PSNR` | 只看右移 1 px | 16.2741 dB |
| `shift/right1_follow_pct` | 右移 1 px 後，GT 有改變的像素中，預測跟著變到新 GT 的比例 | 28.5152% |

PSNR 使用連續輸出與對應的平移 GT，合併所有影像、像素和指定方向的平方誤差後才換算 dB。只有跟隨率使用 0.5 門檻。全黑預測在二值圖上也可能達到 50% 跟隨率，需搭配 PSNR 判讀。

用完整的 `val/PSNR` 與 V5_1 比較原圖泛化。再比較同一子集的原圖、1 px 和 2 px PSNR，確認位移容忍度改善時有沒有犧牲原圖重建。表中 V5_4 只供先前位移診斷對照。
