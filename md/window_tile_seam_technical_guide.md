# 8K Resolution DiT Window Attention Tile Seam Elimination Technical Guide

---

## 1. Overview and Problem Statement

In the SeedVR2 DiT (Diffusion Transformer) upscaling pipeline, **8K-class resolutions (2656×4320, 7680×4320, etc.)** produced regularly spaced **grid seams at 256 px or 240 px intervals** across the whole image (Venetian-blind artifacts).

This is mechanically different from the **checkerboard noise** seen at the right/bottom edge remainder:

- **Right/bottom checkerboard noise:** the remainder tile becomes extremely narrow (a few tokens or fewer), the attention matrix degenerates, and the artifact is local.
- **8K-class grid seams:** at **every tile boundary inside the image**, the local window attention receptive field becomes far too narrow relative to the image. The DC offset and boundary gradient between adjacent tiles become discontinuous and accumulate/burn in through dozens of DiT blocks. This is structural.

This document records the mathematical principle, boundary conditions, and full code that eliminate the 8K-class grid seams while keeping the existing behavior and nominal window sizes of standard resolutions (720p / 1080p / 1440p / 4K) bit-for-bit and token-for-token unchanged.

---

## 2. Mathematical Root Cause

### 2.1 Premise of the DiT 720P window split

The SeedVR2 DiT operates in the VAE latent space (1/16 of the image in each spatial axis, 16 channels). `make_720Pwindows_bysize` and `make_shifted_720Pwindows_bysize` use 720p (45 tokens high × 80 tokens wide, area 3600 tokens) as the reference:

$$\text{scale} = \sqrt{\frac{45 \times 80}{h \times w}} = \sqrt{\frac{3600}{h \times w}}$$

$$\text{resized\_h} = \text{round}(h \times \text{scale}), \quad \text{resized\_w} = \text{round}(w \times \text{scale})$$

$$wh = \left\lceil \frac{\text{resized\_h}}{\text{resized\_nh}} \right\rceil, \quad ww = \left\lceil \frac{\text{resized\_w}}{\text{resized\_nw}} \right\rceil \quad (\text{resized\_nh}=3, \text{resized\_nw}=3)$$

Because `scale` is inversely proportional to the square root of the image area, **`resized_h * resized_w` is always compressed to about 3600 tokens (the 720p total) regardless of resolution**.

### 2.2 Behavior at low resolution (720p / 1080p)

#### 720p landscape (1280×720 px)

- Tokens: $w = 80, h = 45$ (area 3600)
- $\text{scale} = \sqrt{3600/3600} = 1.0$
- $\text{resized\_h} = 45, \text{resized\_w} = 80$
- Window size:
  $$wh = \lceil 45/3 \rceil = 15 \text{ tokens} \quad (15 \times 16 = 240\text{ px})$$
  $$ww = \lceil 80/3 \rceil = 27 \text{ tokens} \quad (27 \times 16 = 432\text{ px})$$
- Tile counts:
  $$nh = \lceil 45/15 \rceil = 3, \quad nw = \lceil 80/27 \rceil = 3 \quad \Longrightarrow \quad 3 \times 3 = 9 \text{ tiles}$$
- One tile covers **33.3% (one third) of the image width**. Shifted window attention (half-tile shift: $sw=0.5, sh=0.5$) overlaps half a tile (13.5 tokens) with the neighboring tile, so the boundary step disappears.

### 2.3 Failure mechanism at 8K portrait (2656×4320 px)

Measured case: 8K portrait (2656×4320 px).

- Tokens:
  $$w = 2656/16 = 166, \quad h = 4320/16 = 270$$
  $$\text{area } h \times w = 270 \times 166 = 44{,}820 \text{ tokens}$$
- Scale:
  $$\text{scale} = \sqrt{3600/44820} \approx \sqrt{0.08032} \approx 0.283407$$
- Resized dimensions:
  $$\text{resized\_h} = \text{round}(270 \times 0.283407) = \text{round}(76.52) = 77$$
  $$\text{resized\_w} = \text{round}(166 \times 0.283407) = \text{round}(47.05) = 47$$
- Window size before the fix:
  $$wh = \lceil 77/3 \rceil = 26 \text{ tokens} \quad (26 \times 16 = 416\text{ px})$$
  $$ww = \lceil 47/3 \rceil = 16 \text{ tokens} \quad (16 \times 16 = \mathbf{256\text{ px}})$$
- Tile counts:
  $$nw = \lceil 166/16 \rceil = 11 \text{ columns}, \quad nh = \lceil 270/26 \rceil = 11 \text{ rows} \quad \Longrightarrow \quad 11 \times 11 = \mathbf{121 \text{ tiles}}$$

#### Fatal effects

1. **Extreme striping:** the horizontal window `ww` shrank to **16 tokens (256 px)**, only **9.6%** of the 2656 px width.
2. **Accumulated boundary discontinuity:** attention is closed inside each 16×26-token window, so pixel X=255 and X=256 exchange no information in ordinary layers.
3. **Seam coordinates:** with a fixed 256 px tile width, seams appear at
   $$X = 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560 \text{ px}$$
   Brightness and high-frequency texture discontinuities accumulate through dozens of DiT layers and become visible as equally spaced vertical seams.

Similarly, at 8K landscape (7680×4320 px), the short axis `h=270` shrank to `wh=15` tokens (240 px), producing **18 horizontal seams at 240 px intervals**.

---

## 3. Solution: Adaptive Dual Clamping

### 3.1 Design requirements

1. **Strict non-destructive rule:** at 720p / 1080p / 1440p / 4K, preserve the existing nominal window dimensions (long axis 27, short axis 15) **without changing one bit or one token**.
2. **Eliminate 8K short-axis compression:** at 8K class, clamp both axes to at least the nominal maximum (**>= 27 tokens = 432 px**) so 256 px / 240 px stripe tiles cannot physically occur.
3. **Match the training distribution:** the DiT was trained with 2D RoPE window lengths up to 27 tokens. Clamping at 27 uses the model's receptive-field limit without extrapolating into unseen lengths.
4. **Keep tail merging:** if a tail window is smaller than half the nominal width (`ws // 2`), merge it into the preceding tile (`_merge_small_tail_slices`), suppressing right/bottom checkerboard noise at the same time.

### 3.2 Algorithm

```python
# 8K / ultra-high-resolution condition:
# token area > 35,000 (above 4K's 32,400) or max side > 240 tokens (3840 px)
if (h * w > 35000) or max(h, w) > 240:
    # 8K class: raise both axes to the nominal maximum 27 tokens (432 px)
    ww = max(ww, 27)
    wh = max(wh, 27)
elif w >= h:
    # Standard landscape: preserve (27, 15) exactly
    ww = max(ww, 27)
    wh = max(wh, 15)
else:
    # Standard portrait: preserve (15, 27) exactly
    ww = max(ww, 15)
    wh = max(wh, 27)
```

---

## 4. Verification Matrix

| Input resolution | Pixel size | Tokens $(w, h)$ | Area $h \times w$ | Branch | Window $(ww, wh)$ | Tile px | Result |
|---|---|---|---|---|---|---|---|
| **720p landscape** | 1280×720 | (80, 45) | 3,600 | standard landscape | `(27, 15)` | 432×240 px | **identical (unchanged)** |
| **720p portrait** | 720×1280 | (45, 80) | 3,600 | standard portrait | `(15, 27)` | 240×432 px | **identical (unchanged)** |
| **1080p landscape** | 1920×1080 | (120, 68) | 8,160 | standard landscape | `(27, 15)` | 432×240 px | **identical (unchanged)** |
| **1080p portrait** | 1080×1920 | (68, 120) | 8,160 | standard portrait | `(15, 27)` | 240×432 px | **identical (unchanged)** |
| **1440p landscape** | 2560×1440 | (160, 90) | 14,400 | standard landscape | `(27, 15)` | 432×240 px | **identical (unchanged)** |
| **4K landscape** | 3840×2160 | (240, 135) | 32,400 | standard landscape | `(27, 15)` | 432×240 px | **identical (unchanged)** |
| **8K portrait** | 2656×4320 | (166, 270) | 44,820 | **8K class** | **`(27, 27)`** | **432×432 px** | **16-token (256 px) striping removed; 256 px seams eliminated** |
| **8K landscape** | 7680×4320 | (480, 270) | 129,600 | **8K class** | **`(27, 27)`** | **432×432 px** | **15-token (240 px) striping removed; 240 px seams eliminated** |

---

## 5. Full Source Code

### 5.1 `src/models/dit_7b/window.py`

```python
# // Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# //
# // Licensed under the Apache License, Version 2.0 (the "License");
# // you may not use this file except in compliance with the License.
# // You may obtain a copy of the License at
# //
# //     http://www.apache.org/licenses/LICENSE-2.0
# //
# // Unless required by applicable law or agreed to in writing, software
# // distributed under the License is distributed on an "AS IS" BASIS,
# // WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# // See the License for the specific language governing permissions and
# // limitations under the License.

from math import ceil
from typing import Tuple
import math

def get_window_op(name: str):
    if name == "720pwin_by_size_bysize":
        return make_720Pwindows_bysize
    if name == "720pswin_by_size_bysize":
        return make_shifted_720Pwindows_bysize
    raise ValueError(f"Unknown windowing method: {name}")


def _merge_small_tail_slices(slices: list[slice], ws: int, limit: int) -> list[slice]:
    """Ensure every spatial window slice is at least ws // 2 tokens wide/high."""
    min_extent = ws // 2
    if len(slices) >= 2 and (slices[-1].stop - slices[-1].start) < min_extent:
        slices = slices[:-2] + [slice(slices[-2].start, limit)]
    return slices


# -------------------------------- Windowing -------------------------------- #
def make_720Pwindows_bysize(size: Tuple[int, int, int], num_windows: Tuple[int, int, int]):
    t, h, w = size
    resized_nt, resized_nh, resized_nw = num_windows
    #cal windows under 720p
    scale = math.sqrt((45 * 80) / (h * w))
    resized_h, resized_w = round(h * scale), round(w * scale)
    wh, ww = ceil(resized_h / resized_nh), ceil(resized_w / resized_nw)  # window size.
    # At 8K/ultra-high resolutions (area > 35000 tokens or max dim > 240 tokens / 3840px),
    # clamp BOTH dimensions to nominal window size (>= 27 tokens = 432px) to eliminate tile streaks.
    # At standard resolutions (4K, 1440p, 1080p, 720p), strictly preserve standard aspect dimensions (27, 15).
    if (h * w > 35000) or max(h, w) > 240:
        ww = max(ww, 27)
        wh = max(wh, 27)
    elif w >= h:
        ww = max(ww, 27)
        wh = max(wh, 15)
    else:
        ww = max(ww, 15)
        wh = max(wh, 27)
    wt = ceil(min(t, 30) / resized_nt)  # window size.
    nt, nh, nw = ceil(t / wt), ceil(h / wh), ceil(w / ww)  # window size.

    t_slices = [
        slice(it * wt, min((it + 1) * wt, t))
        for it in range(nt)
        if min((it + 1) * wt, t) > it * wt
    ]
    h_slices = _merge_small_tail_slices([
        slice(ih * wh, min((ih + 1) * wh, h))
        for ih in range(nh)
        if min((ih + 1) * wh, h) > ih * wh
    ], wh, h)
    w_slices = _merge_small_tail_slices([
        slice(iw * ww, min((iw + 1) * ww, w))
        for iw in range(nw)
        if min((iw + 1) * ww, w) > iw * ww
    ], ww, w)

    return [
        (st_s, sh_s, sw_s)
        for sw_s in w_slices
        for sh_s in h_slices
        for st_s in t_slices
    ]

def make_shifted_720Pwindows_bysize(size: Tuple[int, int, int], num_windows: Tuple[int, int, int]):
    t, h, w = size
    resized_nt, resized_nh, resized_nw = num_windows
    #cal windows under 720p
    scale = math.sqrt((45 * 80) / (h * w))
    resized_h, resized_w = round(h * scale), round(w * scale)
    wh, ww = ceil(resized_h / resized_nh), ceil(resized_w / resized_nw)  # window size.
    # At 8K/ultra-high resolutions (area > 35000 tokens or max dim > 240 tokens / 3840px),
    # clamp BOTH dimensions to nominal window size (>= 27 tokens = 432px) to eliminate tile streaks.
    # At standard resolutions (4K, 1440p, 1080p, 720p), strictly preserve standard aspect dimensions (27, 15).
    if (h * w > 35000) or max(h, w) > 240:
        ww = max(ww, 27)
        wh = max(wh, 27)
    elif w >= h:
        ww = max(ww, 27)
        wh = max(wh, 15)
    else:
        ww = max(ww, 15)
        wh = max(wh, 27)
    wt = ceil(min(t, 30) / resized_nt)  # window size.
    
    st, sh, sw = (  # shift size.
        0.5 if wt < t else 0,
        0.5 if wh < h else 0,
        0.5 if ww < w else 0,
    )
    nt, nh, nw = ceil((t - st) / wt), ceil((h - sh) / wh), ceil((w - sw) / ww)  # window size.
    nt, nh, nw = (  # number of window.
        nt + 1 if st > 0 else 1,
        nh + 1 if sh > 0 else 1,
        nw + 1 if sw > 0 else 1,
    )

    t_slices = [
        slice(max(int((it - st) * wt), 0), min(int((it - st + 1) * wt), t))
        for it in range(nt)
        if min(int((it - st + 1) * wt), t) > max(int((it - st) * wt), 0)
    ]
    h_slices = _merge_small_tail_slices([
        slice(max(int((ih - sh) * wh), 0), min(int((ih - sh + 1) * wh), h))
        for ih in range(nh)
        if min(int((ih - sh + 1) * wh), h) > max(int((ih - sh) * wh), 0)
    ], wh, h)
    w_slices = _merge_small_tail_slices([
        slice(max(int((iw - sw) * ww), 0), min(int((iw - sw + 1) * ww), w))
        for iw in range(nw)
        if min(int((iw - sw + 1) * ww), w) > max(int((iw - sw) * ww), 0)
    ], ww, w)

    return [
        (st_s, sh_s, sw_s)
        for sw_s in w_slices
        for sh_s in h_slices
        for st_s in t_slices
    ]
```

### 5.2 `src/models/dit_3b/window.py`

```python
# // Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# //
# // Licensed under the Apache License, Version 2.0 (the "License");
# // you may not use this file except in compliance with the License.
# // You may obtain a copy of the License at
# //
# //     http://www.apache.org/licenses/LICENSE-2.0
# //
# // Unless required by applicable law or agreed to in writing, software
# // distributed under the License is distributed on an "AS IS" BASIS,
# // WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# // See the License for the specific language governing permissions and
# // limitations under the License.

from math import ceil
from typing import Tuple
import math

def get_window_op(name: str):
    if name == "720pwin_by_size_bysize":
        return make_720Pwindows_bysize
    if name == "720pswin_by_size_bysize":
        return make_shifted_720Pwindows_bysize
    raise ValueError(f"Unknown windowing method: {name}")


def _merge_small_tail_slices(slices: list[slice], ws: int, limit: int) -> list[slice]:
    """Ensure every spatial window slice is at least ws // 2 tokens wide/high."""
    min_extent = ws // 2
    if len(slices) >= 2 and (slices[-1].stop - slices[-1].start) < min_extent:
        slices = slices[:-2] + [slice(slices[-2].start, limit)]
    return slices


# -------------------------------- Windowing -------------------------------- #
def make_720Pwindows_bysize(size: Tuple[int, int, int], num_windows: Tuple[int, int, int]):
    t, h, w = size
    resized_nt, resized_nh, resized_nw = num_windows
    #cal windows under 720p
    scale = math.sqrt((45 * 80) / (h * w))
    resized_h, resized_w = round(h * scale), round(w * scale)
    wh, ww = ceil(resized_h / resized_nh), ceil(resized_w / resized_nw)  # window size.
    # At 8K/ultra-high resolutions (area > 35000 tokens or max dim > 240 tokens / 3840px),
    # clamp BOTH dimensions to nominal window size (>= 27 tokens = 432px) to eliminate tile streaks.
    # At standard resolutions (4K, 1440p, 1080p, 720p), strictly preserve standard aspect dimensions (27, 15).
    if (h * w > 35000) or max(h, w) > 240:
        ww = max(ww, 27)
        wh = max(wh, 27)
    elif w >= h:
        ww = max(ww, 27)
        wh = max(wh, 15)
    else:
        ww = max(ww, 15)
        wh = max(wh, 27)
    wt = ceil(min(t, 30) / resized_nt)  # window size.
    nt, nh, nw = ceil(t / wt), ceil(h / wh), ceil(w / ww)  # window size.

    t_slices = [
        slice(it * wt, min((it + 1) * wt, t))
        for it in range(nt)
        if min((it + 1) * wt, t) > it * wt
    ]
    h_slices = _merge_small_tail_slices([
        slice(ih * wh, min((ih + 1) * wh, h))
        for ih in range(nh)
        if min((ih + 1) * wh, h) > ih * wh
    ], wh, h)
    w_slices = _merge_small_tail_slices([
        slice(iw * ww, min((iw + 1) * ww, w))
        for iw in range(nw)
        if min((iw + 1) * ww, w) > iw * ww
    ], ww, w)

    return [
        (st_s, sh_s, sw_s)
        for sw_s in w_slices
        for sh_s in h_slices
        for st_s in t_slices
    ]

def make_shifted_720Pwindows_bysize(size: Tuple[int, int, int], num_windows: Tuple[int, int, int]):
    t, h, w = size
    resized_nt, resized_nh, resized_nw = num_windows
    #cal windows under 720p
    scale = math.sqrt((45 * 80) / (h * w))
    resized_h, resized_w = round(h * scale), round(w * scale)
    wh, ww = ceil(resized_h / resized_nh), ceil(resized_w / resized_nw)  # window size.
    # At 8K/ultra-high resolutions (area > 35000 tokens or max dim > 240 tokens / 3840px),
    # clamp BOTH dimensions to nominal window size (>= 27 tokens = 432px) to eliminate tile streaks.
    # At standard resolutions (4K, 1440p, 1080p, 720p), strictly preserve standard aspect dimensions (27, 15).
    if (h * w > 35000) or max(h, w) > 240:
        ww = max(ww, 27)
        wh = max(wh, 27)
    elif w >= h:
        ww = max(ww, 27)
        wh = max(wh, 15)
    else:
        ww = max(ww, 15)
        wh = max(wh, 27)
    wt = ceil(min(t, 30) / resized_nt)  # window size.
    
    st, sh, sw = (  # shift size.
        0.5 if wt < t else 0,
        0.5 if wh < h else 0,
        0.5 if ww < w else 0,
    )
    nt, nh, nw = ceil((t - st) / wt), ceil((h - sh) / wh), ceil((w - sw) / ww)  # window size.
    nt, nh, nw = (  # number of window.
        nt + 1 if st > 0 else 1,
        nh + 1 if sh > 0 else 1,
        nw + 1 if sw > 0 else 1,
    )

    t_slices = [
        slice(max(int((it - st) * wt), 0), min(int((it - st + 1) * wt), t))
        for it in range(nt)
        if min(int((it - st + 1) * wt), t) > max(int((it - st) * wt), 0)
    ]
    h_slices = _merge_small_tail_slices([
        slice(max(int((ih - sh) * wh), 0), min(int((ih - sh + 1) * wh), h))
        for ih in range(nh)
        if min(int((ih - sh + 1) * wh), h) > max(int((ih - sh) * wh), 0)
    ], wh, h)
    w_slices = _merge_small_tail_slices([
        slice(max(int((iw - sw) * ww), 0), min(int((iw - sw + 1) * ww), w))
        for iw in range(nw)
        if min(int((iw - sw + 1) * ww), w) > max(int((iw - sw) * ww), 0)
    ], ww, w)

    return [
        (st_s, sh_s, sw_s)
        for sw_s in w_slices
        for sh_s in h_slices
        for st_s in t_slices
    ]
```

---

## 6. Conclusion

This change gives the SeedVR2 DiT window split two guarantees:

1. **Full backward compatibility:** at 720p / 1080p / 1440p / 4K, the existing `(27, 15)` split is preserved exactly, with no token drift.
2. **8K-class tile-seam elimination:** above 35,000 tokens of area or 240 tokens on the long side, short-axis compression (256 px / 240 px stripes) is prevented, and the grid seams caused by attention boundary discontinuity are physically removed.
