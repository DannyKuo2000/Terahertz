# THz 影像復原 baseline

這裡收錄六個官方專案的 PyTorch 模型架構、必要的輔助程式和授權檔。各模型從隨機權重開始訓練。

## 近期主會模型怎麼選

建議先跑 **Concertormer、NAFNet、Restormer**，再加入 **ACLNet** 比較全圖線性注意力。以下是原論文的自然影像去模糊結果。THz 實驗用的是縮小版，評估時請另外報告相同資料切分、ONN 設定、loss、有效 batch、更新次數下的 PSNR、SSIM，以及實測耗時和峰值顯存。

- [Concertormer，ICCV 2025，表 1](https://openaccess.thecvf.com/content/ICCV2025/papers/Kuo_Efficient_Concertormer_for_Image_Deblurring_and_Beyond_ICCV_2025_paper.pdf#page=6) 的注意力同時處理區域內和跨區域資訊。GoPro 上 Concertormer、FFTformer、NAFNet 分別為 34.42、34.21、33.71 dB。HIDE 上分別為 32.12、31.62、31.32 dB。後續的[古文字影像復原研究，CVPR 2026 Findings](https://openaccess.thecvf.com/content/CVPR2026F/papers/Ruan_LWTformer_A_Detail-Aware_Learnable_Wavelet-Transformer_for_Ancient_Chinese_Character_Image_CVPRF_2026_paper.pdf#page=6) 也將 Concertormer 納入比較。
- [ACL，CVPR 2025，表 3](https://openaccess.thecvf.com/content/CVPR2025/papers/Gu_ACL_Activating_Capability_of_Linear_Attention_for_Image_Restoration_CVPR_2025_paper.pdf#page=7) 在 GoPro 報告 33.25 dB、4.6M 參數。選它是為了測試線性注意力搭配多尺度細節增強，100×100 不需要補邊。程式沿用官方倉庫名稱 `ACLNet`。
- [CVPR 2026 的影像復原研究](https://openaccess.thecvf.com/content/CVPR2026/papers/Ryou_Beyond_the_Ground_Truth_Enhanced_Supervision_for_Image_Restoration_CVPR_2026_paper.pdf#page=5) 仍將 NAFNet 用於 GoPro 和 SIDD 比較，可作為卷積架構的參考。

## 快速使用

在專案根目錄、已安裝專案相依套件的 Python 環境執行。使用現有的 PyTorch、torchvision、einops 等套件，無須另裝 BasicSR 或 timm。

```python
import torch
from model.baselines import build_baseline

decoder = build_baseline("Concertormer")  # 也可填 ACLNet、NAFNet、SwinIR、MPRNet、FFTformer
y = decoder(torch.rand(1, 1, 100, 100))
assert y.shape == (1, 1, 100, 100)

# 三通道光場輸入，依序為振幅或強度、sin(phase)、cos(phase)
field_decoder = build_baseline("swinir", inp_channels=3, out_channels=1)
```

執行 `python -m model.baselines.smoke_test` 可在 CPU 上檢查六個模型的單通道和三通道輸入、輸出尺寸及梯度。

## 和現有 Restormer 比較

以下為本專案的縮小版設定。以 `config.py` 的 `RESTORMER_CONFIG`（dim 8、區塊數 2/3/3/4、refinement 3）為基準，只計算灰階 decoder 的可訓練參數。各模型的計算量及記憶體需求仍有差異。

| 模型 | 可訓練參數 | 100×100 補邊後 | 對照重點 |
| --- | ---: | ---: | --- |
| RestormerOfficial | 460,591 | 104×104 | 原有通道注意力 |
| NAFNet | 458,889 | 112×112 | 卷積與 SimpleGate |
| SwinIR | 461,089 | 104×104 | 位移視窗注意力，使用等解析度分支 |
| MPRNet | 460,689 | 104×104 | 多階段漸進復原，採用 Denoising 版本 |
| FFTformer | 458,492 | 128×128 | 頻域注意力與去模糊 |
| Concertormer | 460,187 | 128×128 | 區域內與跨區域的空間及通道注意力 |
| ACLNet | 460,316 | 100×100 | 線性注意力與多尺度細節增強 |

`build_baseline` 會依架構需求在影像兩側補邊，運算後裁回輸入尺寸。預設使用鏡射補邊，極小影像改用邊界複製。輸入、輸出通道數不同時，最後以 1×1 卷積投影。三通道光場的投影已包含在 decoder 內。

## 從 config.py 切換訓練與測試

在專案根目錄編輯 [config.py](../../config.py) 頂部的 `MODEL_CONFIG`。首次跑新模型記得在 `TRAINING_CONFIG` 設 `"resume_training": False`，避免尋找尚未建立的 checkpoint。下例可將 `Concertormer` 換成 `ACLNet`。

```python
MODEL_CONFIG = {
    "model_name": "Concertormer",
    "training_mode": "standard",
    "fixed_teacher_and_onn": False,
    "experiment_name": "ONN8LBlock_compare_v1",
}
```

```bash
python train.py --dry-run
python train.py
python test.py
```

第一行用一張合成影像驗證 ONN、decoder、loss 和梯度，不更新權重，也不寫入實驗目錄。第二行正式訓練，第三行讀取同組實驗的 `best_model.pth`。正式訓練需要專案的資料集及 TensorBoard。新模型的寬度與深度由 `CONCERTORMER_CONFIG` 和 `ACLNET_CONFIG` 控制。ACLNet 包含 BatchNorm，實驗記錄請保留每張 GPU 的實際 batch size，梯度累積不會合併 BatchNorm 的統計量。

| training_mode | model_name | fixed_teacher_and_onn | 訓練與測試 |
| --- | --- | --- | --- |
| `standard` | Restormer、NAFNet、SwinIR、MPRNet、FFTformer、Concertormer、ACLNet | False | 一般 ONN 與單一 decoder，可開啟 latent 平移訓練 |
| `teacher_only` | Restormer、NAFNet | False | 以三通道光場訓練 ONN 和 Teacher，測試 Teacher |
| `teacher_student` | Restormer、NAFNet | False | 同架構時可聯合訓練 ONN、Student、Teacher 和特徵投影層，測試 Student |
| `teacher_student` | Restormer、NAFNet | True | 讀取 Teacher-only 權重並凍結 ONN 與 Teacher，更新 Student 和特徵投影層 |
| `teacher_student` | 任一跨架構配對 | 皆可 | Restormer 或 NAFNet Teacher 搭配輸出蒸餾，需調整下方兩個權重 |
| [`teacher_student_v2`](../teacher_student_v2.md) | 七種 Student | 皆可 | 強度圖區塊互動、光場與各階段關係蒸餾，跨架構對齊一組全解析度特徵 |
| [`teacher_student_v3`](../teacher_student_v3.md) | NAFNet Student | 皆可 | 保留 V1 蒸餾，於最後一層 decoder 後逐通道融合 LIM 特徵。可直接使用 `--config-name NAFNet_V3` |
| [`teacher_student_v4`](../teacher_student_v4.md) | NAFNet Student | 皆可 | 在 E4 的第一與第二個 NAFBlock 之間融合光學與特徵關聯，沿用 V1 蒸餾。使用 `--config-name NAFNet_V4` |

### Teacher 設定與兩階段訓練

在 `MODEL_CONFIG` 設定 `teacher_model_name`。選 `"auto"` 時，`model_name="NAFNet"` 會使用 NAFNet Teacher，其餘模型使用 Restormer Teacher。也能直接指定 `"Restormer"` 或 `"NAFNet"`。舊設定檔缺少此欄位時沿用 Restormer Teacher。

```python
MODEL_CONFIG = {
    "model_name": "NAFNet",
    "teacher_model_name": "auto",
    "training_mode": "teacher_student",
    "fixed_teacher_and_onn": False,
    "experiment_name": "ONN_v1",
}
```

用 `TEACHER_CONFIG` 的 `feature_distillation_weight=0.05` 和 `distillation_loss_weight=0.0` 啟用特徵蒸餾。執行 `python train.py --dry-run` 時，預設 NAFNet 應顯示 `teacher=NAFNet student=NAFNet feature_pairs=9`。若沿用舊版設定檔，請將 `TEACHER_RUN` 改成 `run_name(dict(MODEL_CONFIG, training_mode="teacher_only"))`，讓凍結模式找到相符的 Teacher。

- `TEACHER_CONFIG` 控制 Teacher 寬度、各階段深度、head 數、輸入與三項 loss 權重。`teacher_use_energy=True` 使用強度，False 使用振幅，另外兩個通道固定為相位的正弦與餘弦。
- NAFNet Teacher 預設沿用 `NAFNET_CONFIG` 的寬度與深度，權重與 Student 分開。可在 `TEACHER_CONFIG` 加入 `"teacher_nafnet": {"width": 16}` 只改 Teacher 寬度。預設比對 encoder 1–4、middle_blks、decoder 4–1 共九組。雙方的下採樣階段數須相同，每階段的 block 數可不同。
- Restormer 比對 encoder 1–3、latent、decoder 3–1 及 refinement 共八個階段。兩種架構都先對 Teacher 特徵做 detach，再經可訓練的 1×1 卷積對齊通道，必要時用雙線性插值對齊尺寸。各階段的 loss 取平均。
- 原版 `teacher_student` 跨架構時只支援最終影像蒸餾。請在 `TEACHER_CONFIG` 設定 `feature_distillation_weight=0.0` 與正的 `distillation_loss_weight`，例如 `0.05`。V2 可保留預設特徵蒸餾權重。
- 兩階段訓練先用 `teacher_only` 訓練。保留相同的 `experiment_name`、ONN、Teacher 結構與光場設定，改成 `teacher_student` 並設 `fixed_teacher_and_onn=True`。第一次進入第二階段請維持 `resume_training=False`，程式會載入同組 Teacher-only 的最佳權重。也可用 `teacher_checkpoint_path` 指定其他相容的權重。
- 從同一階段中斷處繼續時設 `TRAINING_CONFIG["resume_training"]=True`。預設從該實驗的 `last_checkpoint.pth` 恢復權重、optimizer、scheduler、epoch、更新次數和 RNG。保留原學習率時使用 `resume_learning_rate=None` 和 `reset_scheduler_on_resume=False`。
- `resume_checkpoint_path` 可用 `"last"`、`"best"`、完整 checkpoint 路徑或相對於 `checkpoints_weights/` 的路徑。另開實驗時請換 `experiment_name` 並填原檔路徑。先執行 `python train.py --dry-run`，從 `[Training]` 確認下一輪、剩餘步數、LR 和 TensorBoard 設定。試跑不寫入紀錄。
- `max_iterations` 包含已完成的更新。使用 cosine 且 `T_max="auto"` 時，從頭訓練採用總步數。續訓設 `reset_scheduler_on_resume=True` 時，新排程會用剩餘步數，初始 LR 由 `resume_learning_rate` 指定或沿用 checkpoint。設為 False 會恢復舊排程，即使改了總步數也會保留儲存的週期。可用整數指定新週期。
- `tensorboard_purge_step="auto"` 只在續訓同一實驗且已有 TensorBoard 事件檔時，隱藏即將重跑的舊區段。程式使用從零開始的 epoch 作為 TensorBoard step，例如完成第 336 輪後從 step 336 接續。可指定整數或用 `None` 停用。CSV 維持追加寫入。

### 分開設定重建與蒸餾 loss

在 `TRAINING_CONFIG` 內選擇 `"L1"` 或 `"MSE"`。舊設定檔缺少某個欄位時，該項沿用 `loss`。訓練啟動時可從 `[Loss]` 確認實際讀到的值。

| 欄位 | 新版預設 | 用途 |
|---|---|---|
| `loss` | L1 | 一般重建與舊版預設 |
| `student_loss` | MSE | Student 對真值，亦用於 teacher_student 的驗證及最佳權重選擇 |
| `teacher_loss` | MSE | Teacher 對真值，亦用於 teacher_only。凍結時略過此項 |
| `feature_distillation_loss` | L1 | 對齊後的特徵，各階段取平均 |
| `output_distillation_loss` | L1 | Student 對已停止梯度的 Teacher 輸出 |

權重仍由 `TEACHER_CONFIG` 控制。例如 `distillation_loss_weight=0.0` 時，輸出蒸餾不影響更新。驗證的 PSNR 一律由重建影像的 MSE 換算。比較不同 loss 建議改用新的 `experiment_name`，並將 `resume_training` 設為 `False`。

### 存檔和舊實驗

實驗資料夾名稱依序包含架構、訓練模式及實驗名稱。NAFNet Teacher 的蒸餾實驗會加上 `_NAFNetTeacher`，例如 `NAFNet_teacher_student_NAFNetTeacher_ONN_v1`。凍結版會加上 `_fixed`。相同名稱會沿用資料夾並更新同名權重，若要保留另一輪實驗請更改 `experiment_name`。

訓練會在權重目錄保存 `config.py`，續訓時另存 `resume_config.py`。可以指定當時的設定來測試，或使用 `config_lists` 的歷史版本。

```bash
python test.py --config checkpoints_weights/NAFNet_standard_ONN8LBlock_compare_v1/config.py
python test.py --config-name Restormer_ONN8LBlock_TS_v5
python train.py --config-name Restormer_ONN8LBlock_v16 --dry-run
```

僅載入可信任的 Python 設定檔與 checkpoint。歷史設定以 `TEACHER_ONLY_CONFIG` 或檔名、權重資料夾中的 `_TS_` 辨識模式，其他預設為一般 Restormer。`train261106.py`、`test261106.py` 會指定 TS 模式及其新路徑。舊的 `train_teacher_only.py`、`test_teacher_only.py` 仍預設讀取 `config_teacher_only.py`。新實驗統一使用 `train.py` 和 `test.py`。

### 分散式與擴充

- 單程序時保留 `distributed=False`。多程序時將對應的訓練或測試設定切換成 True，再使用 `torchrun --nproc_per_node=2 train.py` 或 `torchrun --nproc_per_node=2 test.py`。訓練的 `global_batch_size` 及測試的 `batch_size` 都是全域大小，須可被程序數整除。梯度累積的有效 batch 還要乘上 `grad_accum_steps`。
- 若 Windows PyTorch 的 TCPStore 初始化失敗，可將 `ddp_store_path` 設為各程序可存取的同一個全新暫存檔路徑，改用 FileStore。每次啟動使用不同檔名。這個選項只管程序群組初始化，不會啟動程序。
- 加入一般 decoder 時，擴充 [build_decoder](../model_factory.py) 與模型參數即可。加入新的訓練策略時，在同一檔的 `MODELS` 登記訓練及推論類別，並在 [loss.py](../../loss.py) 的 `OBJECTIVES` 登記 loss 函式。模型回傳的 `output` 是驗證及測試用的重建影像，其他欄位可交給各自的 loss 使用。特殊權重拆分規則集中在 [checkpoints.py](../../checkpoints.py)。
- 回歸測試可執行 `python -m unittest discover -s tests -p test_experiments.py`。

## 快速檢查訓練 loss

在專案根目錄執行以下指令。指定 `--model` 即從頭訓練，固定 NumPy 與 PyTorch 初始種子，使用同一資料切分及順序，每次更新前寫入一列。省略 `--csv` 時印在終端機，指定時只建立新的 CSV，不覆寫現有權重或紀錄。少量更新只能檢查流程和數值穩定性。

```bash
python diagnose_baseline.py --model Concertormer --steps 3 --batch-size 2
python diagnose_baseline.py --model ACLNet --steps 3 --batch-size 2
python diagnose_baseline.py --model MPRNet --steps 300 --csv mprnet_trace.csv
python diagnose_baseline.py --model NAFNet --steps 300 --csv nafnet_trace.csv
```

- 適用於單裝置、standard 模式、AdamW、無平移、無梯度累積。預設使用設定檔的全域 batch size，最多跑一個 epoch。可用 `--config` 指定當時的設定檔。要按原設定續訓檢查時，省略 `--model` 並確認 `resume_training` 和 checkpoint 路徑。
- `onn_abs_max` 是 decoder 輸入峰值，`stage1_abs_max` 至 `stage3_abs_max` 是 MPRNet 補邊後的各階段輸出峰值。`pred_min`、`pred_max` 是實際計算 loss 的裁切後範圍。`onn_grad`、`decoder_grad` 是各自的梯度 L2 範數。出現 NaN 或 Inf 時寫完該列即停止更新。
- `zero_l1` 是這批影像全部預測為零的平均絕對誤差。若 `l1` 長期接近它且預測幅度很小，請檢查模型是否只學到接近全黑的輸出。若 loss 突然暴增，可對照前後幾步的峰值及梯度。

## 官方來源與本地變更

連結固定到下載版本。可從 `model.baselines` 直接匯入 `NAFNet`、`SwinIR`、`MPRNet`、`fftformer`、`Concertormer`、`ACLNet` 以自訂寬度和深度。直接建立類別時須自行處理尺寸和輸出格式。

兩個新模型均保留多尺度輸入，移除只供輔助監督的低解析度輸出頭，沿用本專案的最終影像 loss。論文中請標示「約 0.46M 參數的 THz 改版」，避免與論文原尺寸或官方權重混淆。

- [Concertormer](https://github.com/setsunil/Concertormer/blob/94269c556277805051644343e3a2cc76c4cd7aaf/basicsr/models/archs/Concertormer_arch.py) · [授權](concertormer/LICENSE)
  共用 NAFNet 的 LayerNorm2d，保留整張圖推論，依高寬快取位移視窗遮罩。V2 取第一層 encoder 輸出。
- [ACLNet](https://github.com/ClimBin/ACLNet/tree/905f6d04530d8b6ca4b5a962ef59fd5f3ea8c6b1/models) · [授權](aclnet/LICENSE)
  讓輸入通道和寬度可調，改用 PyTorch 初始化及 torchvision 的 StochasticDepth，省略未使用的模組。V2 取第一個細節增強模組 `DEM[0]` 的輸出。

- [NAFNet](https://github.com/megvii-research/NAFNet/tree/2b4af71ebe098a92a75910c233a3965a3e93ede4/basicsr/models/archs) · [授權](nafnet/LICENSE)  
  保留 `NAFNet_arch.py`、`local_arch.py` 與 `arch_util.py` 內的 LayerNorm 實作。改用相對匯入和 `ctx.saved_tensors`。
- [SwinIR](https://github.com/JingyunLiang/SwinIR/blob/6545850fbf8df298df73d81f3e8cba638787c8bd/models/network_swinir.py) · [授權](swinir/LICENSE)  
  改用 PyTorch 的初始化及尺寸工具、torchvision 的逐樣本 StochasticDepth，明確指定 meshgrid 索引。光場版本停用 RGB 均值扣除。
- [MPRNet](https://github.com/swz30/MPRNet/blob/43feb2aed45f5e0b9082c78c8c455160e30a3a82/Denoising/MPRNet.py) · [學術非商業授權](mprnet/LICENSE.md)  
  SAM 的通道數改為跟隨輸入。統一介面只回傳第三階段的最終重建，若需多階段監督可直接使用 `MPRNet`，輸出順序為第 3、2、1 階段。散布修改版也須沿用原授權。
- [FFTformer](https://github.com/kkkls/FFTformer/blob/01306b5d4072146a011c8c6e9d4927cf4607f1d5/basicsr/models/archs/fftformer_arch.py) · [授權](fftformer/license)  
  架構檔保持原樣。統一介面凍結原始 forward 未使用的 `reduce_chan_level2`，因此參數統計排除該層的 1,152 個權重。
