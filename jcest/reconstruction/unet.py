# -*- coding: utf-8 -*-
"""U-Net reconstruction module (deep-learning-based R).

The network is a 3-D U-Net operating on (readout, phase-encode, frequency
offset) with two channels for the real and imaginary parts.  It is applied
after a data-consistency step and can be unrolled for several iterations.
"""
import tensorflow as tf
import tensorflow.keras.layers as layers

from ..utils import to_channels, to_complex
from .base import BaseReconstruction


class _ConvBlock(tf.keras.Model):
    """One 3-D convolution used inside the encoder/decoder."""

    def __init__(self, channels):
        super().__init__()
        self.conv = layers.Conv3D(channels, 3, strides=1, padding="same", activation="relu")

    def call(self, inputs):
        return self.conv(inputs)


class _DownBlock(tf.keras.Model):
    """Down-sampling block: conv (skip) + average pooling in H/W."""

    def __init__(self, channels):
        super().__init__()
        self.conv = _ConvBlock(channels)
        self.pool = layers.AvgPool3D(pool_size=(2, 2, 1), padding="valid")

    def call(self, inputs):
        features = self.conv(inputs)
        return self.pool(features), features


class _UpBlock(tf.keras.Model):
    """Up-sampling block: 2x2x1 up-sampling + conv of concatenated skip."""

    def __init__(self, channels):
        super().__init__()
        self.up = layers.UpSampling3D(size=(2, 2, 1))
        self.conv = _ConvBlock(channels)

    def call(self, inputs, skip):
        upsampled = self.up(inputs)
        return self.conv(tf.concat([upsampled, skip], axis=-1))


class ResUNet3D(tf.keras.Model):
    """Three-dimensional U-Net for the saturation-image stack."""

    def __init__(self, base_channels: int = 16, output_channel: int = 2):
        super().__init__()
        self.down1 = _DownBlock(base_channels)
        self.down2 = _DownBlock(base_channels * 2)
        self.down3 = _DownBlock(base_channels * 4)
        self.down4 = _DownBlock(base_channels * 8)
        self.bottom = _ConvBlock(base_channels * 8)
        self.up4 = _UpBlock(base_channels * 8)
        self.up3 = _UpBlock(base_channels * 4)
        self.up2 = _UpBlock(base_channels * 2)
        self.up1 = _UpBlock(base_channels)
        self.head = layers.Conv3D(output_channel, 3, strides=1, padding="same")

    def call(self, inputs):
        down1, skip1 = self.down1(inputs)
        down2, skip2 = self.down2(down1)
        down3, skip3 = self.down3(down2)
        down4, skip4 = self.down4(down3)
        bottom = self.bottom(down4)
        up4 = self.up4(bottom, skip4)
        up3 = self.up3(up4, skip3)
        up2 = self.up2(up3, skip2)
        up1 = self.up1(up2, skip1)
        return self.head(up1)


class UNetReconstruction(BaseReconstruction):
    """Data consistency followed by a 3-D U-Net (and optional unrolling).

    Parameters
    ----------
    sampling : SamplingModule
        Provides the encoding operator and the data-consistency solver.
    base_channels : int
        Width of the U-Net.
    iterations : int
        Number of data-consistency / U-Net iterations.
    """

    def __init__(self, sampling, base_channels: int = 16, iterations: int = 1, **kwargs):
        super().__init__(sampling, **kwargs)
        self.denoiser = ResUNet3D(base_channels=base_channels, output_channel=2)
        self.iterations = int(iterations)

    @staticmethod
    def _to_network(image):
        """(n_offsets, H, W) complex -> (1, H, W, n_offsets, 2) real."""
        channels = to_channels(image)                       # (n_offsets, H, W, 2)
        return tf.transpose(channels, [1, 2, 0, 3])[tf.newaxis]

    @staticmethod
    def _from_network(output):
        """(1, H, W, n_offsets, 2) real -> (n_offsets, H, W) complex."""
        channels = tf.transpose(output[0], [2, 0, 1, 3])    # (n_offsets, H, W, 2)
        return to_complex(channels)

    def call(self, coil_maps, atb):
        # start from a data-consistent image
        image = self.sampling.data_consistency(coil_maps, atb, tf.zeros_like(atb))
        for _ in range(self.iterations - 1):
            denoised = self.denoiser(self._to_network(image))
            image = self.sampling.data_consistency(coil_maps, atb,
                                                   self._from_network(denoised))
        reconstructed = self.denoiser(self._to_network(image))
        return self._from_network(reconstructed)
