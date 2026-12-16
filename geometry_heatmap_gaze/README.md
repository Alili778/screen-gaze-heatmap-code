# Geometry-Conditioned Heatmap Estimation for Screen Gaze

Core model code for screen-plane gaze point estimation with geometry-conditioned spatial heatmaps, corresponding to the manuscript:

**"Geometry-conditioned heatmap estimation for screen gaze"**

This repository contains the core model, heatmap head, and loss implementation in a single file: `geometry_heatmap_gaze.py`. It is a minimal core-code release rather than a full training pipeline.

## Data availability

GazeCapture and MPIIGaze are public datasets and are not redistributed here.

The in-house SEPAD-SGaze dataset contains human facial images and gaze data and is not publicly released due to privacy and ethical restrictions.

No datasets or trained checkpoints are included in this repository.

## Core components

```text
face crop + left/right eye crops
        │
        ├── DS-Conv branches (face / eyes)
        ├── visual–geometry token interaction
        │
        ├── visual logits
        ├── L_geo: global geometry-conditioned matching   [c_i; z_g; c_i ⊙ z_g]
        ├── local interaction                              m_i^l = [c_i; v_i; c_i ⊙ v_i]
        │
        └── single 64×64 heatmap → spatial soft-argmax → screen xy
```

`L_geo` is global geometry-conditioned matching between candidate tokens `c_i` and the global visual embedding `z_g`, not a standalone geometric prior. `z_g` is distinct from the per-candidate geometric descriptor `g_i`.

Prediction loss has exactly two terms: `L = λ_p L_point + λ_h L_heatmap`.

### Code map (`geometry_heatmap_gaze.py`)

| Section | Contents |
|---|---|
| Geometry utilities | candidate grid, screen/mm conversion, candidate descriptor `g_i`, target direction, soft-argmax |
| DS-Conv branches | `FaceDSConvBranch`, `EyeDSConvBranch` |
| Token interaction | `TokenInitializer`, `InteractionBlock` |
| Heatmap head | `SpatialGeometryHeatmapHead` with visual logits, `L_geo`, local interaction |
| Model | `SEPADSGaze` |
| Loss | `GeometryHeatmapLoss` with `L = λ_p L_point + λ_h L_heatmap` |

## Contact

Corresponding author: Pingping Yu  
Email: 2274863737@qq.com
