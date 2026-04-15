# Simulation-Based Inference for the SWIFT Eye-Movement Model

This repository contains a BayesFlow-based project for simulation-based inference (SBI) with a simplified SWIFT-style model of eye movements during reading.

The project was developed in the context of a Simulation-Based Inference course at TU Dortmund University. The selected topic was the SWIFT model of eye movements, where the goal is to infer gaze-control and reading-dynamics parameters from fixation sequences.

## Project Idea

The full SWIFT model is a dynamic generative model for eye-movement control during reading. It can describe how readers decide when to move their eyes and where to look next, but the full likelihood is computationally difficult to evaluate.

This project uses a simplified SWIFT-style simulator and connects it to BayesFlow for amortized Bayesian inference. The main idea is to learn an inference network that can recover model parameters from simulated eye-tracking sequences without requiring an explicit likelihood.

## Parameters

The notebook focuses on four core parameters:

- `nu`: controls skipping and refixation behavior.
- `r`: controls saccade length.
- `mu_T`: controls average fixation duration.
- `eta`: controls landing error/noise.

## Simulated Channels

The simplified simulator generates sequence-level features such as:

- Fixation duration
- Fixated word position
- Saccade length
- Saccade direction
- Landing error
- Skip flag
- Refixation flag
- Skip rate
- Refixation rate

## BayesFlow Pipeline

The workflow includes:

- Prior sampling for gaze-control parameters
- A custom simplified SWIFT-style simulator
- Metadata handling for sentence length and padding
- Adapter transformations for inference variables and summary variables
- Neural summary modeling with SetTransformer-style components
- FlowMatching-based amortized inference
- Posterior sampling and diagnostic plots
- Additional experiments with BayesFlow 2.x APIs such as `TimeSeriesNetwork`, `PointApproximator`, and `PointInferenceNetwork`

## Results and Diagnostics

The model was trained for 50 epochs with 100 batches per epoch. The loss decreased from approximately `4.60` to `0.67`, while validation loss ended around `0.62`.

Parameter recovery diagnostics showed strong recovery for `nu`, `r`, and `mu_T`. The `eta` parameter was harder to identify in this simplified setup, which is an important limitation and a useful direction for further model refinement.

## Figures

### Eye-tracking reading example

![Eye-tracking reading example](figures/eye_tracking_reading.jpg)

### Training loss

![Loss trajectory](figures/loss_trajectory.png)

### Parameter recovery

![Parameter recovery](figures/parameter_recovery.png)

### Z-score contraction

![Z-score contraction](figures/z_score_contraction.png)

### Posterior-style parameter diagnostics

![Parameter posterior pairs](figures/parameter_posterior_pairs.png)

## Repository Structure

```text
.
├── data/
│   └── fixation_sequences_sample.dat
├── figures/
│   ├── eye_tracking_reading.jpg
│   ├── loss_trajectory.png
│   ├── parameter_posterior_pairs.png
│   ├── parameter_recovery.png
│   └── z_score_contraction.png
├── notebooks/
│   └── swift_bayesflow_sbi.ipynb
├── requirements.txt
└── swift_bayesflow_sbi.py
```

## Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook notebooks/swift_bayesflow_sbi.ipynb
```

The script version is also provided for easier code inspection:

```bash
python swift_bayesflow_sbi.py
```

## Acknowledgements

Many thanks to Prof. Dr. Paul Bürkner and the Simulation-Based Inference teaching team for the course structure, project guidance, and BayesFlow / amortized Bayesian inference direction.

This project is also inspired by the simplified SWIFT tutorial:

Engbert, R., & Rabe, M. M. (2024). A tutorial on Bayesian inference for dynamical modeling of eye-movement control during reading. Journal of Mathematical Psychology, 119, 102843.

## Notes

Copyrighted PDFs and unrelated local project files are intentionally not included. The repository contains only the cleaned project notebook, a script export, sample fixation data, and generated diagnostic figures.
