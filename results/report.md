# PoC: ArUco planar measurement + decision layer

Photos: 432 | targets: 12 | phones: 3 | labels: Reliable 178, Retake 146, Uncertain 108

## 1. CV measurement

Marker detected: none 79.6% | CLAHE always 78.7% | CLAHE as fallback 83.1%
Distance error: median 1.3%, 90th pct 2.9%
Angle error: median 0.35 deg, 90th pct 1.48 deg
Size error (relative): median 2.00%, 90th pct 9.72%

Median size error (%) by planned distance x angle:
sudut_rencana_deg    0     20    40    60
level                                    
dekat              1.65  1.37  1.45  2.68
sedang             1.50  1.79  1.98  3.52
jauh               2.17  2.85  2.83  5.40

Detection rate (%) by planned distance x angle:
sudut_rencana_deg    0     20    40    60
level                                    
dekat              89.0  89.0  94.0  81.0
sedang             89.0  97.0  86.0  75.0
jauh               78.0  75.0  78.0  67.0

By phone:
              detected  median_err
device                            
Realme 5 Pro    0.8125      0.0221
Xiaomi 14T      0.8056      0.0200
iPhone 16       0.8750      0.0193

Error model log10(err) = -1.38 -0.697*log_marker_px +1.221*log_extrap +0.004*sudut_deg -0.061*log_blur
Leave-one-target-out R^2 = 0.57

## 2. Decision layer (Reliable / Uncertain / Retake)

Rule first: marker not found -> Retake. Model decides the rest.

                                                  accuracy  macro_f1  reliable_but_retake
model                       split                                                        
Random forest               leave-one-target-out     0.729     0.717                0.013
                            leave-one-phone-out      0.727     0.714                0.006
Logistic regression         leave-one-target-out     0.699     0.681                0.018
                            leave-one-phone-out      0.711     0.694                0.006
Baseline (marker size only) leave-one-target-out     0.627     0.625                0.034
                            leave-one-phone-out      0.618     0.615                0.011

reliable_but_retake = share of 'Reliable' verdicts that were actually bad (>5 % error or no marker)

## 3. Convergence (does more data still help?)

Macro-F1 on unseen targets vs number of training targets:
            mean    std
n_targets              
2          0.626  0.074
3          0.648  0.056
4          0.655  0.080
5          0.660  0.058
6          0.676  0.055
7          0.681  0.050
8          0.692  0.046
9          0.692  0.051

Macro-F1 (LOTO) vs photos per target used for training:
                    mean    std
photos_per_target              
9                  0.688  0.020
18                 0.701  0.019
27                 0.719  0.009
36                 0.714    NaN

Gain from 7 -> 9 targets: +0.011 macro-F1

## 4. Stability across independent simulations

       detected  median_err  reliable  accuracy  macro_f1  reliable_but_retake
run                                                                           
seed0     0.831       0.020     0.412     0.729     0.717                0.013
seed1     0.856       0.019     0.447     0.697     0.687                0.017
seed2     0.859       0.019     0.463     0.711     0.711                0.000
std across runs: detected 0.015, median_err 0.001, reliable 0.026, accuracy 0.016, macro_f1 0.016, reliable_but_retake 0.009
