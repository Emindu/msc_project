# NS-Residual Variant B — Full Architecture

**Author:** G E U Perera | 239169C | Dept. of CSE, University of Moratuwa  
**Model:** NS-Residual LSTM (Variant B) — Hybrid DNS + LSTM for Sri Lanka Yield Curve Forecasting

---

## Architecture Diagram

```mermaid
flowchart TD

    %% ─── DATA PIPELINE ───────────────────────────────────────────────────────
    subgraph DATA["① Data Pipeline"]
        direction TB
        CSV["9 Sri Lanka Bond Yield CSVs\n─────────────────────────\n3M · 6M · 1Y · 2Y · 3Y\n4Y · 5Y · 6Y · 10Y\n2010-01-01 → 2026-05-22"]
        IMPUTE["Cubic Spline Imputation\n─────────────────────────\nPer-day cross-maturity fit\nHandles structural missingness\n11% missing after 2010 filter"]
        SPLIT["Temporal Train / Test Split\n─────────────────────────\nTrain 80% · Test 20%\nNo shuffling — strict time order\nAll scalers fit on train only"]
        CSV --> IMPUTE --> SPLIT
    end

    %% ─── NELSON-SIEGEL FRAMEWORK ─────────────────────────────────────────────
    subgraph NS["② Nelson-Siegel Framework  (parametric backbone)"]
        direction TB
        LAMBDA["λ Optimisation\n─────────────────────────\nGrid search λ ∈ [0.3, 4.0]\nMinimise mean in-sample OLS SSE\nOptimal λ = 0.4276  →  τ* ≈ 0.77Y"]
        LOAD["NS Loading Matrix  A  (9 × 3)\n─────────────────────────\nLevel   :  1\nSlope   :  (1 − e^−τ/λ) / (τ/λ)\nCurvature: slope_loading − e^−τ/λ"]
        OLS["OLS Fit per Day\n─────────────────────────\nβ = (AᵀA)⁻¹ Aᵀ y\nβ₀ Level · β₁ Slope · β₂ Curvature\n→ Factors matrix  (n_days × 3)"]
        VAR["VAR(1) on Training Factors\n─────────────────────────\nF[t] = A_var · F[t−1] + c + ε\nFit via OLS on train split\nA_var diagonal: [1.01, 0.59, 0.79]"]
        HSTEP["h-Step Forecast Operator\n─────────────────────────\nF̂[t+h] = A_varʰ · F[t] + cₕ\ncₕ = (I + A + ··· + Aʰ⁻¹) · c"]
        DNS["DNS Yield Forecast\n─────────────────────────\nŷ_DNS[t+h] = A · F̂[t+h]\nshape: (9,)  in % space"]

        LAMBDA --> LOAD --> OLS --> VAR --> HSTEP --> DNS
    end

    %% ─── INPUT CONSTRUCTION ──────────────────────────────────────────────────
    subgraph INPUT["③ Input Window Assembly  (per training sample)"]
        direction LR
        YSCALE["MinMaxScaler  (−1, 1)\nfit on train yields only"]
        NSSCALE["StandardScaler\nfit on train NS factors only"]
        WIN_Y["Yield Window\nshape: (30, 9)\nscaled to (−1, 1)"]
        WIN_NS["NS Factor Window\nshape: (30, 3)\nz-score normalised"]
        CAT["Concatenate along feature dim\nshape: (30, 12)\n30-day look-back · 12 features/step"]

        YSCALE --> WIN_Y
        NSSCALE --> WIN_NS
        WIN_Y --> CAT
        WIN_NS --> CAT
    end

    %% ─── RESIDUAL TARGET ─────────────────────────────────────────────────────
    subgraph TARGET["④ Residual Target Construction"]
        direction TB
        RESRAW["Raw Residual\n─────────────────────────\nr[t+h] = y_actual[t+h] − ŷ_DNS[t+h]\nshape: (9,)  in % space\nCaptures what DNS cannot explain"]
        RESSCALE["StandardScaler\n─────────────────────────\nfit on train residuals only\nScaled residual → LSTM target"]
        RESRAW --> RESSCALE
    end

    %% ─── NEURAL NETWORK ──────────────────────────────────────────────────────
    subgraph NN["⑤ NSAugModel  (55,852 trainable parameters)"]
        direction TB

        subgraph ENC["NSAugEncoder"]
            direction TB
            LSTM["LSTM\n─────────────────────────\ninput_size = 12\nhidden_size = 64\nnum_layers = 2\ndropout = 0.3\nbatch_first = True\n→ output: (batch, 30, 64)"]
            LASTH["Last Hidden State\n→ (batch, 64)"]
            PROJ["factor_proj\n─────────────────────────\nLinear(64 → 32)\nTanh\nDropout(0.3)\nLinear(32 → 3)\nTanh  ← bounds in (−1, +1)"]
            LATENT["3 Latent Factors\n─────────────────────────\nshape: (batch, 3)\nMirrors NS Level/Slope/Curvature\nbounded in (−1, +1)"]
            LSTM --> LASTH --> PROJ --> LATENT
        end

        subgraph DEC["NeuralDecoder"]
            direction TB
            DEC1["Linear(3 → 32)\nTanh\nDropout(0.3)\nLinear(32 → 9)\n── no final activation ──\nOutput is unbounded"]
            RESPRED["Residual Prediction\n─────────────────────────\nr̂_scaled  shape: (batch, 9)"]
            DEC1 --> RESPRED
        end

        LATENT --> DEC1
    end

    %% ─── TRAINING ────────────────────────────────────────────────────────────
    subgraph TRAIN["⑥ Training Protocol"]
        direction TB
        LOSS["MSE Loss\n─────────────────────────\nL = ‖ r̂_scaled − r_scaled ‖²\nComputed on scaled residuals"]
        OPTIM["AdamW Optimiser\n─────────────────────────\nlr: 3e-4 – 5e-4  (horizon-dependent)\nweight_decay: 1e-4 – 1e-3\ngrad clip max_norm = 1.0"]
        SCHED["ReduceLROnPlateau\n─────────────────────────\nfactor = 0.5  patience = 5\nHalves LR on plateau"]
        STOP["Early Stopping\n─────────────────────────\npatience = 25 epochs\nRestores best weights"]
        LOSS --> OPTIM --> SCHED --> STOP
    end

    %% ─── INFERENCE ───────────────────────────────────────────────────────────
    subgraph INFER["⑦ Forecast Reconstruction  (inference)"]
        direction LR
        UNINV["res_scaler.inverse_transform\n→ r̂  in % space  (batch, 9)"]
        RECON["Final Yield Forecast\n─────────────────────────\nŷ[t+h] = ŷ_DNS[t+h] + r̂[t+h]\nshape: (9,)  in % space"]
        UNINV --> RECON
    end

    %% ─── EVALUATION ──────────────────────────────────────────────────────────
    subgraph EVAL["⑧ Evaluation  (test set, original % space)"]
        direction LR
        RW["Random Walk Baseline\nŷ_RW = y[t]  (no change)"]
        DNSBASE["DNS VAR(1) Baseline\nŷ_DNS only  (no LSTM)"]
        RMSE["RMSE Comparison\n─────────────────────────\nRMSE = √ mean(ŷ − y)²\nacross all test samples\nand all 9 maturities"]
        RW --> RMSE
        DNSBASE --> RMSE
        RECON --> RMSE
    end

    %% ─── CROSS-SUBGRAPH CONNECTIONS ──────────────────────────────────────────
    SPLIT --> YSCALE
    SPLIT --> NSSCALE
    OLS --> NSSCALE
    SPLIT --> RESRAW
    DNS --> RESRAW
    DNS --> RECON
    CAT --> LSTM
    RESSCALE --> LOSS
    RESPRED --> LOSS
    RESPRED --> UNINV

    %% ─── STYLING ─────────────────────────────────────────────────────────────
    classDef dataStyle   fill:#fff2cc,stroke:#d6b656,color:#000
    classDef nsStyle     fill:#d5e8d4,stroke:#82b366,color:#000
    classDef inputStyle  fill:#dae8fc,stroke:#6c8ebf,color:#000
    classDef nnStyle     fill:#e1d5e7,stroke:#9673a6,color:#000
    classDef trainStyle  fill:#f8cecc,stroke:#b85450,color:#000
    classDef inferStyle  fill:#ffe6cc,stroke:#d79b00,color:#000
    classDef evalStyle   fill:#f5f5f5,stroke:#666666,color:#000

    class CSV,IMPUTE,SPLIT dataStyle
    class LAMBDA,LOAD,OLS,VAR,HSTEP,DNS nsStyle
    class YSCALE,NSSCALE,WIN_Y,WIN_NS,CAT inputStyle
    class RESRAW,RESSCALE inputStyle
    class LSTM,LASTH,PROJ,LATENT,DEC1,RESPRED nnStyle
    class LOSS,OPTIM,SCHED,STOP trainStyle
    class UNINV,RECON inferStyle
    class RW,DNSBASE,RMSE evalStyle
```

---

## Component Summary

| Component | Detail |
|---|---|
| **Maturities** | 3M · 6M · 1Y · 2Y · 3Y · 4Y · 5Y · 6Y · 10Y (9 total) |
| **Data window** | 2010-01-01 → 2026-05-22  (4,134 trading days) |
| **Train / Test** | 80% / 20% strict temporal split |
| **λ (NS decay)** | 0.4276 → curvature peaks at τ ≈ 0.77Y |
| **Look-back window** | 30 trading days |
| **LSTM input dim** | 12 (9 yields + 3 NS factors) |
| **LSTM hidden** | 64 · 2 layers · dropout 0.3 |
| **Latent bottleneck** | 3 factors in (−1, +1) via Tanh |
| **Decoder output** | 9 (one per maturity, unbounded) |
| **Total parameters** | 55,852 |
| **Loss** | MSE on StandardScaler-scaled residuals |
| **Optimiser** | AdamW · lr 3e-4–5e-4 · weight decay 1e-4–1e-3 |
| **Scheduler** | ReduceLROnPlateau · factor 0.5 · patience 5 |
| **Early stopping** | patience 25 · restores best weights |
| **Grad clipping** | max_norm = 1.0 |
| **Forecast horizons** | 1 · 5 · 10 · 15 · 20 · 30 trading days |

## Key Design Principle

> The LSTM does **not** learn the yield curve structure from scratch.  
> The Dynamic Nelson-Siegel model handles the dominant Level / Slope / Curvature dynamics via VAR(1) factor propagation. The LSTM only corrects the **residual** that DNS leaves unexplained — a much simpler learning target that trains faster and generalises better.

## Results (9-maturity, 2010–2026)

| Horizon | NS-Res VB | Random Walk | DNS VAR(1) | vs RW | vs DNS |
|---|---|---|---|---|---|
| 1d  | 1.29% | 1.28% | 1.54% | −0.8% | **+16.4%** |
| 5d  | 1.87% | 2.02% | 2.25% | **+7.5%** | **+17.0%** |
| 10d | 2.14% | 2.23% | 2.51% | **+4.0%** | **+14.7%** |
| 15d | 2.70% | 2.61% | 2.78% | −3.6% | **+3.0%** |
| 20d | 2.61% | 3.26% | 3.02% | **+19.9%** | **+13.5%** |
| 30d | 3.32% | 4.19% | 3.47% | **+20.7%** | **+4.1%** |

*RMSE in original % yield space. Positive = VB beats the baseline.*