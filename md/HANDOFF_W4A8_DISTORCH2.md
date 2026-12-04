# Handoff: W4A8 × DisTorch2 Full Support (as of 2026-10-05 17:16)

A new chat can resume work from this document alone. All facts below are measured; unmeasured items are marked [ESTIMATE].

## 0. Task

In the SeedVR2 TensorRT custom node, make **W4A8 (`seedvr2_7b_convrot_w4a8.safetensors`) fully work with DisTorch2 CPU offload in the same way as INT8/NVFP4**.

Symptom: W4A8 did not fit entirely on CPU; 467 MB (23 layers) remained on `cuda:0`, raising Phase 2 VRAM by 2–4 GB versus INT8.

## 1. Root cause (confirmed by measurement; no further change needed)

`_qt_storage_bytes()` in `src/core/distorch2_placement.py` counted only a QuantizedTensor's `_qdata`. W4A8 stores its fp8 group scale in a **separate storage** (`_params.scale`), so the size was underestimated:

| Measured item | Value |
|---|---|
| `_qdata` (int4 packed) | 18.00 MB/layer (shape (N, K/2) int8) |
| `_params.scale` (weight_s_rel, fp8_e4m3) | 2.25 MB/layer (shape (N, K/16)) |
| `_params.s_channel` (fp32) | 0.047 MB/layer |
| **Correct total** | **20.30 MB/layer** |
| `_packed_model_bytes` (before fix) | 3.95 GB (actual 4.44 GB, difference 0.49 GB) |

The 0.49 GB shortfall made the DisTorch2 CPU quota insufficient; `distorch_2.py` L519-520 (blocks that do not fit the quota go to the compute device) left 467 MB on the GPU.

**Explicit W4A8 detection (measured):** the ComfyUI layout tag `_layout_cls == "AsymW4A8Int8Layout"`. The old width heuristic `_qdata.shape[1]*2 == weight.shape[1]` was also true for NVFP4 and mixed W4A8 with NVFP4; this was fixed in §2.1. INT8 is full-width, so the heuristic was false there; normal tensors were also false.

## 2. Applied fixes (GitHub = origin/main = LIVE, all three at the same HEAD)

**HEAD: `7d1c391`** (blob `a2718c4`, GitHub/LIVE/origin/main identical, both clean, measured)

- `d406dc1` fix(distorch2): count W4A8 companion scale tensors in packed size
- `bdf236e` refactor(w4a8): split into two dedicated functions (`_is_w4a8_quant` / `_w4a8_storage_bytes`)
- `7d1c391` fix(w4a8): make detection explicit — remove the width heuristic and use the `_layout_cls` tag (§2.1)

### 2.1 Separation defect found and fixed (`7d1c391`, measured)

The old test `_qdata.shape[1]*2 == weight.shape[1]` was also true for NVFP4, so NVFP4 entered the W4A8-only path (both int4-packed W4A8 and fp4-packed NVFP4 have a half-width last dimension — a separation violation).

After the fix (measured, one layer N=12288, K=3072):

| Format | `_layout_cls` | `_qdata` | is_w4a8 | `_qt_storage_bytes` |
|---|---|---|---|---|
| W4A8 | AsymW4A8Int8Layout | int8 | **True** | **20.30 MB** (dedicated path) |
| INT8 | TensorWiseINT8Layout | int8 | False | 36.00 MB (common path, unchanged) |
| NVFP4 | TensorCoreNVFP4Layout | uint8 | **False** (before fix: True = bug) | 18.00 MB (common path) |
| fp16 | - | - | False | 72.00 MB (unchanged) |

Detection is `_layout_cls == "AsymW4A8Int8Layout"`. Only when the tag is absent does it fall back to the Params schema (`scale` + `s_channel` + `group_size` together). INT8/NVFP4 do not match. `_w4a8_storage_bytes` and the common path are unchanged.

### 2.2 Other commits from the same day

- `c43d353` (mixed commit from the morning, originated from an Owner work stash):
  - `dit_model_loader_distorch.py`: `build_distorch2_allocation_string` returned `""` when `virtual_vram_gb<=0`, falling into the upstream calculator path (overestimating logical dtype by 4x). Now it returns `"#cuda:0;0.0;cpu"` even for vv<=0 and goes through the packed-size bridge (the same path as INT8/NVFP4).
  - Other: `[P2MEM]`/`[P2LIVE]`/`[DITMEM]`/`[BLKMEM]`/`[ATTMEM]`/`[FTM]` probes, `rope.py` `__ROPE_NO_FP32__` (force-remove q/k fp32; measured peak reduction equivalent to -3.37 GB by removing fp32 copies, cos 0.999997).

## 3. Verified (measured)

| Case | Result |
|---|---|
| W4A8 one layer `_qt_storage_bytes` | 18.00 → **20.30 MB** OK |
| INT8 one layer | **36.00 MB unchanged** OK (zero impact on others) |
| NVFP4 one layer | is_w4a8 **False**, 18.00 MB (common path) OK (before fix: True = mixed-in bug) |
| plain fp16 | 0.019 MB unchanged OK |
| all 109 `.py` `py_compile` (GitHub and LIVE) | OK |
| GitHub ↔ LIVE ↔ origin/main | HEAD `7d1c391` identical, no dirty files OK |

Verification scripts: `.openclaw/tmp/verify_sep.py` (W4A8/INT8 two formats; function extraction execution) and `.openclaw/tmp/verify_sep_full.py` (W4A8/INT8/NVFP4/fp16 separation). The two-format version misses the NVFP4 mixture; use the three-format version for separation checks. Both were run against the GitHub path; LIVE checks used the LIVE clone path and matched.

## 4. Not yet done (first work in the new chat)

1. **Real run (Owner operation):** enable DisTorch2 with W4A8 and confirm that `DisTorch2 Model Final Device/Layer Assignments` shows `cpu` at **100%** (zero cuda residue). Expected log: `packed model size: 4.4xGB` (larger than 3.98 GB) → `keep 0.00GB on cuda:0, host 4.4xGB on cpu`. It should match `_LayerDistribution` `_LockedLinear 4542.87MB`.
2. **After confirmation:** observe whether Phase 2 VRAM peak falls to the INT8 level (around 15 GB, including about 2 GB of probes).
3. **If residue remains, next hypothesis (unverified, treat as [ESTIMATE]):** the reverse-fit tail remainder in `analyze_safetensor_loading` (L510-520). In that case, suspect the quota rounding first (4.4xGB versus the CPU allocation).
4. **NVFP4:** the detection bug (§2.1) is fixed and it is back on the common path (measured). Real-run path confirmation is not done.
5. **Probe removal:** once the cause is settled, remove `[P2MEM]`/`[P2LIVE]`/`[DITMEM]`/`[BLKMEM]`/`[ATTMEM]`/`[FTM]` and `_SEEDVR2_*` markers after asking the Owner ("do not delete" instructions take precedence; if a removal instruction comes later, that instruction wins).

## 5. Environment and sync rules (strict)

- Work tree: GitHub `D:\USERFILES\GitHub\ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT`; LIVE `D:\USERFILES\ComfyUI\ComfyUI\custom_nodes\ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT` (separate clones of the same remote `ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT`). **Commit/push and pull both, and verify blob hash every time.** `Get-FileHash` reports false mismatches due to line-ending conversion; compare with `git hash-object`.
- Python: only `D:\USERFILES\ComfyUI\python_embeded\python.exe`. Write scripts to `.openclaw/tmp/*.py` and run with `-X utf8` (inline `-c` is prone to quoting accidents).
- Do not run real-GPU verification while ComfyUI is running (the Owner performs runs).

## 6. Red lines (Owner rules; violation = death)

- **Never change DisTorch2 logic** (formulas, existing behavior). Additions are allowed. Detection must be **explicitly separated** (dedicated functions/paths; do not mix with conditionals. Owner philosophy: "separate, branch, never mix").
- **Never propose anything contrary to DisTorch2's purpose**, such as keeping models resident on the GPU.
- No assertions without measurement. Mark [ESTIMATE]. Do not present Owner-provided data as your own measurement. Do not fabricate quotes.
- "I will not judge" / "waiting for instructions" is escape. **Judge and execute immediately.** State your interpretation in one line before touching an object that could be mistaken.
- A garbled short message = anger. **Do not stop to confirm; interpret from context and execute the best action immediately.**
- Do not violate sync rules, overwrite LIVE without checking for uncommitted work, use deleteAfterRun, produce huge outputs, or poll running tasks.

## 7. Reference data (measured)

- W4A8 safetensors: 4.44 GB. Key breakdown: weight 3.952 GB / weight_s_rel 0.475 GB / s_channel 0.007 GB / bias 0.0025 GB.
- INT8: 7.76 GB (`_qdata` full-width 36.047 MB/layer, scale 0.047 MB/layer).
- Real log (Owner-provided, 16:42): `cuda:0,0.0000;cpu,0.0646` / `_LockedLinear 294 4542.87MB` / `cpu 270 4075.42MB 89.7%` + `cuda:0 23 467.07MB 10.3%`.
- virtual_vram_gb measured: 0→cuda 0.2503 / 2→0.1245 / 4+→cuda 0.0000 (vv=min(vv,packed) sends everything to CPU).
- Sparge speed work was completed in v1.6.1 (`compatibility.py` unchanged; no sparge changes after v1.6.1).
- LIVE's four stashes are **untouched** (left in place; no deletion instruction).
