# THz 影像復原 baseline

這裡收錄四個官方專案的 PyTorch 模型架構、必要的輔助程式和授權檔。未下載訓練框架、資料集或預訓練權重。各模型從隨機權重開始訓練。

## 快速使用

在專案根目錄、已安裝專案相依套件的 Python 環境執行。使用現有的 PyTorch、torchvision、einops 等套件，無須另裝 BasicSR 或 timm。

```python
import torch
from model.baselines import build_baseline

decoder = build_baseline("nafnet")  # 也可填 swinir、mprnet、fftformer
y = decoder(torch.rand(1, 1, 100, 100))
assert y.shape == (1, 1, 100, 100)

# 三通道光場輸入，依序為振幅或強度、sin(phase)、cos(phase)
field_decoder = build_baseline("swinir", inp_channels=3, out_channels=1)
```

執行 `python -m model.baselines.smoke_test` 可在 CPU 上檢查四個模型的單通道和三通道輸入、輸出尺寸及梯度。

## 和現有 Restormer 比較

以下為本專案的縮小版設定。以 `config.py` 的 `RESTORMER_CONFIG`（dim 8、區塊數 2/3/3/4、refinement 3）為基準，只計算灰階 decoder 的可訓練參數。各模型的計算量及記憶體需求仍有差異。

| 模型 | 可訓練參數 | 100×100 補邊後 | 對照重點 |
| --- | ---: | ---: | --- |
| RestormerOfficial | 460,591 | 104×104 | 原有通道注意力 |
| NAFNet | 458,889 | 112×112 | 卷積與 SimpleGate |
| SwinIR | 461,089 | 104×104 | 位移視窗注意力，使用等解析度分支 |
| MPRNet | 460,689 | 104×104 | 多階段漸進復原，採用 Denoising 版本 |
| FFTformer | 458,492 | 128×128 | 頻域注意力與去模糊 |

`build_baseline` 會依架構需求在影像兩側補邊，運算後裁回輸入尺寸。預設使用鏡射補邊，極小影像改用邊界複製。輸入、輸出通道數不同時，最後以 1×1 卷積投影。三通道光場的投影已包含在 decoder 內。

## 從 config.py 切換訓練與測試

在專案根目錄編輯 [config.py](../../config.py) 頂部的 `MODEL_CONFIG`。例如跑 NAFNet 時使用這組值。

```python
MODEL_CONFIG = {
    "model_name": "NAFNet",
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

第一行用一張合成影像驗證 ONN、decoder、loss 和梯度，不更新權重，也不寫入實驗目錄。第二行正式訓練，第三行讀取同組實驗的 `best_model.pth`。正式訓練需要專案的資料集及 TensorBoard。四個 baseline 的寬度與深度由檔案頂部的四組設定控制，Restormer 使用 `RESTORMER_CONFIG`。

| training_mode | model_name | fixed_teacher_and_onn | 訓練與測試 |
| --- | --- | --- | --- |
| `standard` | Restormer、NAFNet、SwinIR、MPRNet、FFTformer | False | 一般 ONN 與單一 decoder，可開啟 latent 平移訓練 |
| `teacher_only` | Restormer | False | 以三通道光場訓練 ONN 和 Teacher，測試 Teacher |
| `teacher_student` | Restormer | False | 聯合訓練 ONN、Student、Teacher 和特徵投影層，測試 Student |
| `teacher_student` | Restormer | True | 讀取 Teacher-only 權重並凍結 ONN 與 Teacher，更新 Student 和特徵投影層 |
| `teacher_student` | 其他四種 Student | 皆可 | Restormer Teacher 搭配輸出蒸餾，需調整下方兩個權重 |

### Teacher 設定與兩階段訓練

- `TEACHER_CONFIG` 控制 Teacher 寬度、各階段深度、head 數、輸入與三項 loss 權重。`teacher_use_energy=True` 使用強度，False 使用振幅，另外兩個通道固定為相位的正弦與餘弦。
- 兩個 Restormer 的 block 數可以不同。特徵蒸餾比對 encoder 1–3、latent、decoder 3–1 及 refinement 共八個階段。先對 Teacher 特徵做 detach，再經可訓練的 1×1 卷積對齊通道，必要時用雙線性插值對齊尺寸。各階段的 loss 取平均。
- 跨架構 Student 只支援最終影像蒸餾。請在 `TEACHER_CONFIG` 設定 `feature_distillation_weight=0.0` 與正的 `distillation_loss_weight`，例如 `0.05`。保留預設值時會明確報錯，防止誤用不同架構的中間特徵。
- 兩階段訓練先用 `teacher_only` 訓練。保留相同的 `experiment_name`、ONN、Teacher 結構與光場設定，改成 `teacher_student` 並設 `fixed_teacher_and_onn=True`。第一次進入第二階段請維持 `resume_training=False`，程式會載入同組 Teacher-only 的最佳權重。也可用 `teacher_checkpoint_path` 指定其他相容的權重。
- 從同一階段中斷處繼續時設 `TRAINING_CONFIG["resume_training"]=True`。預設從該實驗的 `last_checkpoint.pth` 恢復權重、optimizer、scheduler、epoch、更新次數和 RNG。保留原學習率時使用 `resume_learning_rate=None` 和 `reset_scheduler_on_resume=False`。

### 存檔和舊實驗

實驗資料夾名稱依序包含架構、訓練模式及實驗名稱。凍結版會加上 `_fixed`。範例會建立 `checkpoints_weights/NAFNet_standard_ONN8LBlock_compare_v1/`、對應的 `runs/` 及 `results/` 子目錄。相同名稱會沿用資料夾並更新同名權重，若要保留另一輪實驗請更改 `experiment_name`。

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

## 官方來源與本地變更

連結固定到下載版本。可從 `model.baselines` 直接匯入 `NAFNet`、`SwinIR`、`MPRNet`、`fftformer` 以自訂寬度和深度。直接建立類別時須自行處理尺寸和輸出格式。

- [NAFNet](https://github.com/megvii-research/NAFNet/tree/2b4af71ebe098a92a75910c233a3965a3e93ede4/basicsr/models/archs) · [授權](nafnet/LICENSE)  
  保留 `NAFNet_arch.py`、`local_arch.py` 與 `arch_util.py` 內的 LayerNorm 實作。改用相對匯入和 `ctx.saved_tensors`。
- [SwinIR](https://github.com/JingyunLiang/SwinIR/blob/6545850fbf8df298df73d81f3e8cba638787c8bd/models/network_swinir.py) · [授權](swinir/LICENSE)  
  改用 PyTorch 的初始化及尺寸工具、torchvision 的逐樣本 StochasticDepth，明確指定 meshgrid 索引。光場版本停用 RGB 均值扣除。
- [MPRNet](https://github.com/swz30/MPRNet/blob/43feb2aed45f5e0b9082c78c8c455160e30a3a82/Denoising/MPRNet.py) · [學術非商業授權](mprnet/LICENSE.md)  
  SAM 的通道數改為跟隨輸入。統一介面只回傳第三階段的最終重建，若需多階段監督可直接使用 `MPRNet`，輸出順序為第 3、2、1 階段。散布修改版也須沿用原授權。
- [FFTformer](https://github.com/kkkls/FFTformer/blob/01306b5d4072146a011c8c6e9d4927cf4607f1d5/basicsr/models/archs/fftformer_arch.py) · [授權](fftformer/license)  
  架構檔保持原樣。統一介面凍結原始 forward 未使用的 `reduce_chan_level2`，因此參數統計排除該層的 1,152 個權重。
