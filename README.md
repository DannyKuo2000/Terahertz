# THz reconstruction

Choose the decoder and training mode in [config.py](config.py) under `MODEL_CONFIG`.
Run `python train.py --dry-run` to check gradients without saving weights.
Use `python train.py` for training and `python test.py` for evaluation.
See the [experiment guide](model/baselines/README.md) for baselines, teacher training, distillation and checkpoint compatibility.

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
