# -*- coding: utf-8 -*-
"""Quantification module (Q): a 2-D U-Net that maps saturation images to
metabolic maps.

Input  : (H, W, n_offsets) normalised saturation images.
Output : (H, W, n_maps) quantitative maps (e.g. ST, MTRasym, MTRRex, LD...).
"""
import tensorflow as tf
import tensorflow.keras.layers as layers


class _ConvBlock(tf.keras.Model):
    def __init__(self, channels):
        super().__init__()
        self.conv = layers.Conv2D(channels, 3, strides=1, padding="same", activation="relu")

    def call(self, inputs):
        return self.conv(inputs)


class _DownBlock(tf.keras.Model):
    def __init__(self, channels):
        super().__init__()
        self.conv = _ConvBlock(channels)
        self.pool = layers.AvgPool2D(pool_size=(2, 2), padding="valid")

    def call(self, inputs):
        features = self.conv(inputs)
        return self.pool(features), features


class _UpBlock(tf.keras.Model):
    def __init__(self, channels):
        super().__init__()
        self.up = layers.UpSampling2D(size=(2, 2))
        self.conv = _ConvBlock(channels)

    def call(self, inputs, skip):
        return self.conv(tf.concat([self.up(inputs), skip], axis=-1))


class ResUNet2D(tf.keras.Model):
    """Two-dimensional U-Net used as the quantification module."""

    def __init__(self, base_channels: int = 32, output_channel: int = 6):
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
        self.head = layers.Conv2D(output_channel, 3, strides=1, padding="same")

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
