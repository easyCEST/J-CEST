# J-CEST

Training and inference code for J-CEST: joint optimization of sampling (S), reconstruction (R) and quantification (Q) for accelerated CEST MRI.

## Data

Put the `.mat` files in `data/train/` and `data/test/`:

```
data/
  train/             training .mat files
  test/              test .mat files
  initial_mask.mat   initial sampling mask (variable `initial_mask`, shape (112, 20))
```

Each `.mat` file contains four variables:

| variable | shape | dtype | meaning |
|---|---|---|---|
| `saturation_images` | (128, 112, 33) | complex | fully sampled saturation images at 33 frequency offsets |
| `coil_maps` | (128, 112, Nc) | complex | coil sensitivity maps (Nc = number of coils) |
| `quantitative_maps` | (128, 112, 6) | float | reference quantitative maps |
| `brain_mask` | (128, 112) | float | brain mask |

The dimensions are: 128 = readout, 112 = phase-encode (ky), 33 = frequency offsets. The code uses 20 of the 33 offsets (`offset_indices` in `jcest/config.py`).

`quantitative_maps` has 6 channels: these are the output channels of the quantification network Q, in the same order. Use whatever 6 maps you use (e.g. ST, MTRasym, MTRRex, ...).

### Initial sampling mask

`data/initial_mask.mat` must contain a variable `initial_mask` of shape (112, 20) (bool or 0/1). Column k is the initial sampling mask of offset k: 1 = sampled ky line, 0 = not sampled. The number of 1s per column is the number of ky lines of that offset.

### Notes

- The default image size is 128 x 112; if your data have another size, change `n_phase` / `n_readout` in `jcest/config.py`.
- Developed with TensorFlow 2.4. With TensorFlow >= 2.16 (Keras 3) some things may not work; use `tensorflow<2.16` if you run into problems.

## Run

```
pip install -r requirements.txt

python train_quantification.py --data-dir data/train
python train_jcest.py --data-dir data/train --reconstruction unet
python predict.py --data-dir data/test --reconstruction unet
```

1. `train_quantification.py` pre-trains the quantification network Q and writes `checkpoint/quant.h5`.
2. `train_jcest.py` trains S, R and Q jointly (it loads `checkpoint/quant.h5` if it exists) and writes `checkpoint/jcest_<method>.h5`.
3. `predict.py` writes one `.mat` per test case into `checkpoint/predictions/` (reconstructed images, maps, and the learned ky positions).

## Reconstruction methods

Each reconstruction method is one file in `jcest/reconstruction/`:

- `unet.py` - U-Net reconstruction
- `kt_sparse.py` - k-t sparse reconstruction (FCSA)
- `sense.py` - SENSE reconstruction

`base.py` defines `BaseReconstruction`. To add your own method, subclass it, implement `call(coil_maps, atb)` and return a complex array of shape (20, 128, 112), then register it:

```python
import tensorflow as tf
from jcest.reconstruction import BaseReconstruction, register_reconstruction

class MyReconstruction(BaseReconstruction):
    def call(self, coil_maps, atb):
        image = self.sampling.data_consistency(coil_maps, atb, tf.zeros_like(atb))
        return image      # (20, 128, 112) complex

register_reconstruction("my_method", MyReconstruction)
```

Then run `train_jcest.py --reconstruction my_method`. The sampling positions are optimized through the new module automatically.

All hyper-parameters are in `jcest/config.py`.
