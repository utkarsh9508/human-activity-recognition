# Human Activity Recognition

Recognises what a person is doing from a webcam. MediaPipe Pose extracts body joints from each frame, and a graph neural network (ST-GCN) classifies the movement. Built with PyTorch.

## Highlights

- **Three models to compare:** ST-GCN, an adaptive graph version (AGCN) and a CNN-LSTM baseline
- **Testing on unseen people:** cross-subject splits hold out a person the model never trained on
- **Ablation study:** one command measures what each component contributes
- **Fitness coach:** counts squats and jumping jacks and gives feedback on form
- **Edge export:** ONNX and INT8 versions for running on a CPU

**Default actions:** standing, walking, sitting, waving, clapping, squatting, jumping jacks and idle.

## How it works

Webcam → 33 body joints → normalised joint and motion features → ST-GCN → activity

## Try it

Needs macOS and Python 3.11:

```bash
git clone https://github.com/utkarsh9508/human-activity-recognition.git
cd human-activity-recognition
bash setup_mac.sh
source venv/bin/activate
python selftest.py
```

The self-test runs the pipeline on synthetic data. The fitness coach works without training:

```bash
python sports_coach.py --exercise squat
```

To recognise activities, record your own clips and train a model first. The [usage guide](docs/usage-guide.md) covers this.

## Status

The repo doesn't include a dataset or trained model, and accuracy results haven't been published yet.

## References

ST-GCN (Yan et al., 2018), 2s-AGCN (Shi et al., 2019) and NTU RGB+D (Shahroudy et al., 2016).
