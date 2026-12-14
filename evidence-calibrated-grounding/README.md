# The Right Candidate, the Wrong Decision: Evidence-Calibrated Grounding

Code owner · [LockhartVII](https://github.com/LockhartVII)

THEMIS learns to distinguish similar moments in a video. Side adapters read intermediate features from frozen video and text encoders. The query modulates the video features at each grounding level. A four-layer decoder predicts temporal segments, and a calibration head adjusts their scores without moving the boundaries.

## Model

Install the dependencies with `pip install -r requirements.txt`.

[OnlineR2Tuning](models/online_model.py) connects the [encoders](models/online_backbone.py) and [side adapters](models/adapters.py) to the [grounding model](models/model.py). The grounding model also accepts precomputed features.

```python
import nncore
import torch
from models import R2Tuning

cfg = nncore.Config.from_file("configs/charades.py")
model = R2Tuning(**cfg.model.backend_cfg).eval()
with torch.no_grad():
    output = model({
        "visual_feats_interm_pooled": video_features,
        "txt_feats": text_features,
        "duration": [duration_seconds],
    })
```

The example builds a randomly initialized model. For one video, pass four levels of video features `[1, 4, T, 768]`, text features including CLS `[1, 4, L, 1024]`, and the duration in seconds. The model returns start times, end times and scores in `output["_out"]["boundary"]`.

## Data and weights

[Configurations](configs/) cover Charades-STA and TACoS. The [dataset loader](datasets/grounding_online.py) reads video windows and JSONL annotations from the paths in [configs/data](configs/data/).

For raw video input, set `video_checkpoint` and `text_checkpoint` to the InternVideo2 TorchScript files and `tokenizer_name` to the local BERT tokenizer directory. The release includes the model, losses and evaluation code. Training scripts, datasets and weights are omitted.

With a matching checkpoint and the data paths configured, run `python evaluate.py configs/charades.py checkpoint.pth`.
