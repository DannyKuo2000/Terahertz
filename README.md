# THz reconstruction

Choose the decoder and training mode in [config.py](config.py) under `MODEL_CONFIG`.
Run `python train.py --dry-run` to check gradients without saving weights.
Use `python train.py` for training and `python test.py` for evaluation.
See the [experiment guide](model/baselines/README.md) for baselines, teacher training, distillation and checkpoint compatibility.

## 更新實驗紀錄

先儲存並關閉專案根目錄的 `ExperimentsRecord_v2.xlsx`，再執行：

```powershell
python update_experiments.py --dry-run
python update_experiments.py
```

第二行會在有變動時先把原檔備份到 `experiment_backups/`，再更新原檔。Excel 開啟時會重算綜合比較頁。
要另存一份，改用 `python update_experiments.py --output preview.xlsx`。另存只會讀取已儲存的內容，輸出檔名必須尚未使用。
可加上 `--run MPRNet_standard_ONN_v1` 指定資料夾，或用 `--workbook 其他版本.xlsx` 指定同格式的來源。

- 每次新實驗請用不同的 `experiment_name`。程式只掃描 `checkpoints_weights/<run>/` 下有設定快照的實驗，優先讀 `resume_config.py`，其次是 `config.py`。沿用訓練程式的 Python 設定載入方式，請只處理可信任的快照。
- 依設定檔路徑或實驗名稱比對同一個 backbone 內的紀錄。保留既有 ID、名稱、狀態、對照 ID、目的、改動、結論、下一步與備註。設定及數值欄位會依來源更新，缺值保留舊資料。相同名稱重跑視為同一筆。
- `training_log.csv` 的最低 val_loss 決定最佳 Epoch。續訓重跑的區段以後寫入的紀錄為準。訓練時間僅計入 epoch_time_sec，峰值顯存取記錄中的最大 allocated 值。迭代次數為設定的 max_iterations。多卡數量與 GT 二值化無法從快照確定時不推算。
- 測試指標取自 `results/<run>/metrics.json` 或舊版 `best_model.pth_metrics.json`。請以相符的設定測試再同步。輸入二值化依快照的 transform 判斷，250 μm 額外測試仍手填。驗證集分數不會寫入測試欄。
- 基本同步只需 Python 標準函式庫和專案的 `experiment.py`。可在訓練環境加上 `--count-params` 建立模型並統計參數量，這不會啟動訓練。

# Introduction:
This project is a ONN-based autoencoder model implementation. Optical Neural Network (ONN) is a kind of physical neural network computing with physical light. It is composed with multi-layers of diffraction layers, which would create different optical path difference in each physical neuron. And combining with diffraction, ONN could act as electronic nerual network (ENN) but with less parameters and presentations. 



# Optical Equipment Spec:
- Camera:  https://www.ino.ca/en/solutions/thz/microxcam-384i-thz/
    - Name: MICROXCAM-384i-THz Terahertz Camera (INO)
    - Wavelength range: 70–3189 µm/4,25–0,094 THz
    - Resolution: 384 x 288 pixels
    - Pitch: 35 µm
    - Output: 16-bit raw data, Gigabit Ethernet
    - Weight: 360 g / 0.8 lb  
    - Size: 61 x 61 x 65 mm/2.4 x 2.4 x 2.6 in
    - Frequency: 50 Hz

## Project structure

```plaintext
Terahertz/
├── config.py                  # Active model, training, evaluation and paths
├── config_lists/              # Archived experiment settings
├── experiment.py              # Config loading and run names
├── model/
│   ├── model_factory.py       # Mode-specific models for training and inference
│   ├── opticalSimulation.py   # Optical encoder
│   └── baselines/             # NAFNet, SwinIR, MPRNet, FFTformer, Concertormer and ACLNet
├── loss.py                    # Reconstruction and distillation objectives
├── dataset.py                 # Dataset loading and splits
├── train.py                   # Shared training loop
├── test.py                    # Evaluation entry point
├── testing_analysis.py        # Reconstruction metrics and visualizations
├── checkpoints.py             # Loading, resuming and saving experiments
├── checkpoints_weights/       # Per-run weights, checkpoints, config and CSV
├── runs/                      # TensorBoard logs
├── results/                   # Test outputs
└── tests/                     # Regression tests
```
