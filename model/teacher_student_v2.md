# 由相機強度圖學習區塊互動

## 開始實驗

在 [config.py](../config.py) 的 `MODEL_CONFIG` 字典內將 `"training_mode"` 改成 `"teacher_student_v2"`。沿用原本的 ONN、資料、學習率與重建 loss。伺服器設定檔若尚無 `V2_CONFIG`，程式會採用 [InteractionConfig](latent_interaction.py) 的預設值。

```python
MODEL_CONFIG = {
    "model_name": "NAFNet",
    "training_mode": "teacher_student_v2",
    "teacher_model_name": "auto",
    "fixed_teacher_and_onn": False,
    "experiment_name": "ONN_v1",
}
```

以上設定會用 NAFNet Teacher 與 NAFNet Student 聯合訓練。若想對照原始遮擋分析，兩者可改用 Restormer。搭配其他 Student 時，`auto` 會選 Restormer Teacher。凍結模式沿用原來的 [Teacher-only 權重設定](baselines/README.md)。首次切換請設 `resume_training=False` 並關閉只適用 standard 的 `use_shift_consistency`。

```bash
python train.py --dry-run
python train.py
python test.py
```

多卡沿用原本的 `torchrun` 指令及分散式設定。確認啟動時顯示 `[V2]` 和預期配對。V1、V2 自動分開存檔。相同模式下變更 `V2_CONFIG` 時要另外改 `experiment_name`，以免覆寫對照組。續訓會檢查完整 V2 設定。

## 從遮擋實驗得到的假設

資料來自 `latent_analysis/occlusion_comparison/TS_v{4,5}/pairwise_interaction/pair_summary.csv`。將 100×100 的相機強度圖切為 10×10 格，對每一對區塊用各自的平均值取代原內容，移除區塊內的細節。每個模型涵蓋 4,950 個不重複配對，每對 500 張影像。

以 `mean_output_nonadditivity_mse` 衡量同時遮擋兩區塊的影響。若原始輸出為 f，遮擋輸出為 fᵢ、fⱼ、fᵢⱼ，該值為 (fᵢⱼ − fᵢ − fⱼ + f)² 的像素及樣本平均。它衡量偏離可加性的程度，無法由正負判斷兩區塊對重建是否互補。

| patch_mean 統計 | TS_v4 | TS_v5 |
| --- | ---: | ---: |
| 每格與其餘 99 格的互動總和，中央 4×4 平均除以最外圈平均 | 2.46× | 2.73× |
| 限水平或垂直相鄰，兩端都在中央的平均除以兩端都在最外圈的平均 | 3.07× | 3.50× |
| 格心歐氏距離至少 5 格的配對占總非加性比例 | 28.63% | 27.52% |

中心偏強也出現在等距相鄰配對。遠距配對數量多，總量占比不能當作單一遠距配對的強度。這些觀察支持測試「偏重中心，同時保留遠距連結」的假設。仍需檢查影像置中、光能分布及邊界效應的影響。上述結果源自已分析的 Restormer 測試集。模型不讀取 CSV 或遮擋矩陣。正式論文建議在訓練或驗證資料重做分析和選參，保留獨立未參與設計的資料做最後評估。

## 模型與梯度

1. **強度分支**。Student 在 decoder 補邊前取樣。將強度圖用每張圖的 RMS 正規化，每格去均值，再將 100 個像素映射為 32 維特徵。經線性投影後以餘弦相似度形成每張圖的 100×100 關係矩陣 R。
2. **位置權重**。P 為對稱矩陣，對角線為零。將距離高斯核與全域均勻核各自正規化，預設各取一半。每條邊再乘上兩端的中心權重並將全矩陣總和正規化為 1。每格的中心權重為 1 + α exp(−r² / 2σ²)，其中 r 是在 [−1,1]² 座標中的格心半徑。α 預設為 1。邊緣格也能傳送及接收資訊。
3. **強度修正**。以 Pᵢⱼ exp(Rᵢⱼ / τ) 按列正規化後，聚合其他格的特徵，再與本格特徵逐元素相乘，投影回像素。讀出層從零開始，初始輸入與原本完全相同。預設尺寸下，每格修正去均值以保留原有格平均，再依原圖 RMS 和 `residual_scale` 加回強度圖。這是 decoder 的內部表徵，可包含負值。預設增加 8,576 個 Student 參數。
4. **光場關係監督**。只在模擬訓練取出複數光場。各格扣除複數均值，拼接實部及虛部後計算餘弦相似度，得到對共同相位旋轉不變的目標。這個相似度包含振幅及相對相位資訊。Student 以強度估計關係，無須重建絕對相位。
5. **多層 Teacher 監督**。對每個配對階段，依補邊比例裁切後池化至 10×10，小於格數的瓶頸使用雙線性插值。扣除各通道的空間平均，再計算區塊間餘弦相似度。這項比較使用投影前的特徵，允許通道數不同。Restormer 對齊 8 組，預設 NAFNet 對齊 9 組，跨架構只取一組全解析度特徵。原本的逐點特徵蒸餾仍由 1×1 投影層對齊。

兩種關係目標均停止梯度，Student 路徑仍能更新未凍結的 ONN。Teacher 由其重建 loss 訓練。兩種相似度是可微分的關係描述，與遮擋非加性是不同的量。設計參考 [Non-local Neural Networks](https://arxiv.org/abs/1711.07971) 的全域聚合，以及 [Structured Knowledge Distillation](https://openaccess.thecvf.com/content_CVPR_2019/papers/Liu_Structured_Knowledge_Distillation_for_Semantic_Segmentation_CVPR_2019_paper.pdf) 的成對關係蒸餾。

```text
L_v2 = L_原有重建及蒸餾 + 0.01 × L_field + 0.005 × L_stage
```

每項關係 loss 均為 P 加權的矩陣元素平方誤差總和，再取 batch 平均。L_stage 另取各階段平均。CSV 的 `train_relation_mse`、`train_stage_relation_mse` 記錄乘上 0.01 和 0.005 前的數值。關閉時對應欄位記零。驗證、最佳權重選擇及 PSNR 都只看 Student 重建。

## 實測與模擬

`test.py` 從原圖模擬 ONN，再使用 Student。若已有實測的相機強度，直接使用以下入口，無需建構 ONN 或 Teacher。

```python
from pathlib import Path
import torch
from checkpoints import load_intensity_decoder
from experiment import load_config

run = Path("checkpoints_weights/NAFNet_teacher_student_v2_NAFNetTeacher_ONN_v1")
cfg = load_config(run / "config.py")
decoder = load_intensity_decoder(cfg, run / "best_checkpoint.pth", device="cpu")
with torch.inference_mode():
    prediction = decoder(intensity.float().cpu())  # [B, 1, 100, 100]
```

請使用與訓練時相機輸出相同的量測單位、方向及裁切位置。分支內的 RMS 正規化無法代替實機校正。完整 checkpoint 會檢查影響推論的 V2 參數，純權重 `best_model.pth` 需配合該次訓練保存的設定檔。重跑 `latent_occlusion_analysis.py` 時選 `model_type="student"` 與該次設定檔，在互動模組之前遮擋原始強度。

## 建議消融順序

固定 backbone、Teacher、資料切分、重建 loss、更新次數與學習率。至少以三組共同種子報告驗證 PSNR、SSIM 的平均與標準差，另記錄推論時間及記憶體。先以同架構配對做比較，避免跨架構的特徵配對差異。

| 組別 | 相對完整 V2 的變更 | 檢驗目的 |
| --- | --- | --- |
| V1 | `training_mode="teacher_student"` | 原始重建與特徵蒸餾 |
| 完整 V2 | 預設值 | 整體效果 |
| 移除中心偏重 | `center_strength=0` | 保留距離權重與模型容量，檢驗中心假設 |
| 只有多層關係蒸餾 | `residual_scale=0, relation_weight=0` | 推論直接略過互動模組 |
| 移除多層關係 | `stage_relation_weight=0` | 保留輸入互動及光場監督 |
| 移除直接光場監督 | `relation_weight=0` | Teacher 仍可見相位 |
| 均勻位置權重 | `center_strength=0, global_mix=1` | 仍保留由輸入預測的關係 |

若完整 V2 有改善，建議再用相同配對與遮擋填充值重做分析，並以偏離中心的樣本檢驗泛化。若只改善置中影像，應限制論文對空間資訊的結論。
