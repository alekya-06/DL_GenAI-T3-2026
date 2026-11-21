"""Shared code for the industrial surface defect segmentation project.

data.py    dataset loader: split, RLE masks, augmentation, area-aware sampling weights
losses.py  segmentation losses (CE + Dice variants, BCE + Dice)
utils.py   RLE encode/decode, metrics, TTA, post-processing, seeding
"""