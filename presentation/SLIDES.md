---
marp: true
theme: default
paginate: true
backgroundColor: #fff
backgroundImage: url('https://marp.app/assets/hero-background.svg')
style: |
  section {
    font-size: 24px;
  }
  h1 {
    color: #1a73e8;
    font-size: 2em;
  }
  h2 {
    color: #1967d2;
    font-size: 1.5em;
  }
  h3 {
    font-size: 1.2em;
  }
  table {
    font-size: 18px;
    margin: 0.5em 0;
  }
  table th, table td {
    padding: 0.3em 0.5em;
  }
  .columns {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1rem;
  }
  ul, ol {
    margin: 0.5em 0;
  }
  li {
    margin: 0.3em 0;
  }
---

<!-- _class: lead -->
# Comparing Interpretable ML and Deep Learning for Fraud Detection
## A Benchmark Study

**Student:** Ngo The Linh
**Supervisors:** Dr. Nguyen Luong Vuong
**Institution:** FPT UNIVERSITY
**Date:** October 26, 2025

---

# Problem Background

## Financial Fraud Crisis
- 💰 **Billions of dollars** lost annually
- 🚨 Automated detection systems critical

## The Fundamental Trade-off

<div class="columns">
<div>

### High Accuracy ✓
- Gradient Boosting
- **Problem:** Black box 🔒
- Hard to explain decisions

</div>
<div>

### High Interpretability ✓  
- Logistic Regression
- **Problem:** Lower accuracy 📉
- Simpler models underperform

</div>
</div>

### **Research Question:** Can we have both? 🤔

---

# Research Questions

### **RQ1:** GBDT Performance
How do **XGBoost, LightGBM, CatBoost** compare?

### **RQ2:** Interpretable ML Competitiveness  
Can **EBM** achieve competitive performance while maintaining transparency?

### **RQ3:** Deep Learning Advantage
Does **TabNet** offer advantages for tabular fraud detection?

---

# Key Concepts: Three Model Paradigms

<div class="columns">
<div>

### 1️⃣ GBDT
**XGBoost, LightGBM, CatBoost**
- State-of-the-art tabular
- ✅ Accurate | ❌ Black box

### 2️⃣ Interpretable ML
**EBM, Logistic Regression**
- ✅ Explainable | ❓ Performance?

</div>
<div>

### 3️⃣ Deep Learning
**TabNet**
- Attention-based neural net
- ✅ Promises both
- ❓ Works for tabular data?

</div>
</div>

---

# Dataset & Methodology

## IEEE-CIS Fraud Detection Dataset
- 📊 **200,000 transactions** (sample from 590K)
- 🔢 **27 features:** card attributes, amount, addresses
- ⚠️ **Imbalanced:** 3.01% fraud (4.15% in test set)

## Critical: Temporal Split (60/20/20)
- ❌ **NOT random split** → prevents data leakage
- ✅ **By transaction timestamp** → realistic evaluation
- 📈 **Concept drift:** Fraud rate 2.4% (train) → 4.15% (test)

---

# Evaluation Metrics

## Primary: PR-AUC
**Precision-Recall Area Under the Curve**
- Focus on minority class (fraud)
- Better for imbalanced data

## Secondary: ROC-AUC
**Receiver Operating Characteristic AUC**

## Statistical Rigor
- ✅ **Bootstrap:** 1,000 iterations, 95% CI
- ✅ **McNemar & DeLong Tests**
- 🎯 **Significance:** α = 0.05

---

# Why These Metrics Matter?

## 🎯 PR-AUC vs ROC-AUC: The Key Difference

**Example: 1,000 Transactions (30 frauds, 970 legitimate)**

<style scoped>
table {
  font-size: 16px;
}
</style>

| Metric | Model A | Model B | Better? |
|--------|---------|---------|---------|
| **Catches Frauds** 🎯 | <span style="color: #28a745;">20/30 (67%)</span> | <span style="color: #dc3545;">15/30 (50%)</span> | ✅ A |
| **False Alarms** ⚠️ | <span style="color: #ffc107;">50/970</span> | <span style="color: #28a745;">10/970</span> | ✅ B |
| **True Negatives** | 920/970 | 960/970 | ✅ B |
| **ROC-AUC** | 0.89 | <span style="color: #dc3545;">0.92</span> | B (Wrong!) |
| **PR-AUC** | <span style="color: #28a745;">0.65</span> | 0.48 | A (Correct!) |

**💡 Key Insight:**
- ROC-AUC fooled by True Negatives (920 vs 960 ≈ both 95%)
- **PR-AUC focuses on fraud detection** (67% vs 50% matters!)
- Business: Model A saves **$5,000 more** (5 frauds × $1k each)

---

# Statistical Significance: Why?

## ❌ Common Mistake: Point Estimate Comparison

**Scenario:** You test 2 models on same test set:
- **Model A:** PR-AUC = **0.2400**
- **Model B:** PR-AUC = **0.2359** (our LightGBM)

**Question:** Is Model A better? 🤔

---

## ✅ Proper Statistical Analysis

**Step 1: Bootstrap Confidence Intervals (1,000 iterations)**
- Model A: 0.2400, 95% CI: **[0.2050, 0.2750]**
- Model B: 0.2359, 95% CI: **[0.2121, 0.2619]**

**Step 2: Check Overlap - Visual Diagram**

<div style="font-family: monospace; background: #f5f5f5; padding: 15px; border-radius: 8px; font-size: 14px;">
<div style="margin-bottom: 8px;">
<span style="color: #dc3545; font-weight: bold;">Model A:</span>
<span style="color: #ccc;">|---</span><span style="background: #ffcdd2; color: #d32f2f; font-weight: bold; padding: 2px;">[======]</span><span style="color: #ccc;">---|</span>
</div>
<div style="margin-bottom: 8px;">
<span style="color: #28a745; font-weight: bold;">Model B:</span>
<span style="color: #ccc;"> |--</span><span style="background: #c8e6c9; color: #2e7d32; font-weight: bold; padding: 2px;">[========]</span><span style="color: #ccc;">--|</span>
</div>
<div style="margin-top: 10px; border-top: 1px solid #666; padding-top: 5px; font-size: 12px;">
<span style="color: #666;">    0.20   0.21</span>
<span style="background: #fff3cd; color: #856404; padding: 2px 6px; margin-left: 10px;">OVERLAP</span>
<span style="color: #666; margin-left: 10px;">0.26   0.28</span>
</div>
</div>

**Step 3: McNemar Test**
- p-value = **0.127** > 0.05 → **No significant difference**

**💡 Conclusion:** 0.2400 vs 0.2359 is just random noise!

---

# Main Results: Performance Ranking

<style scoped>
table {
  font-size: 17px;
}
</style>

| Rank | Model | **PR-AUC** | **95% CI** | ROC-AUC | Category |
|:----:|-------|:----------:|:----------:|:-------:|----------|
| 🥇 | **LGBM** | <span style="color: #28a745;">**0.2359**</span> | [0.2121, 0.2619] | 0.7825 | GBDT |
| 🥈 | **XGB** | <span style="color: #5cb85c;">**0.2261**</span> | [0.2031, 0.2516] | 0.7647 | GBDT |
| 🥉 | **CATB** | <span style="color: #8bc34a;">**0.2011**</span> | [0.1783, 0.2260] | 0.7518 | GBDT |
| 4 | EBM | <span style="color: #ffc107;">0.1153</span> | [0.1028, 0.1310] | 0.6910 | Interp. |
| 5 | TabNet | <span style="color: #ff9800;">0.1088</span> | [0.0996, 0.1220] | 0.6612 | DL |
| 6 | LR | <span style="color: #dc3545;">0.0937</span> | [0.0848, 0.1042] | 0.6480 | Baseline |

**Key Finding:** GBDT dominates | TabNet disappoints

---

# Statistical Significance Tests

<div class="columns">
<div>

## McNemar Test
**Binary Predictions**
- ✅ 13/15 significant (p<0.05)
- 🔍 EBM vs TabNet: p=0.833
- → **NO difference!**

</div>
<div>

## DeLong Test  
**ROC-AUC Comparison**
- ✅ GBDT ≫ TabNet (p<0.001)
- 🔍 TabNet vs LR: p=0.483
- → **Equivalent!**

</div>
</div>

**💡 Insight:** TabNet (deep learning) ≈ Logistic Regression (linear)

---

# Precision-Recall Curves

![width:720px](../results/figs/pr_curves.png)

- 🟦 **GBDT (blue):** High precision across recall range
- 🟨 **EBM (yellow):** Moderate discrimination  
- 🟥 **TabNet/LR (red):** Nearly overlap → confirms equivalence

---

# Feature Importance Consensus

## Top 3 of 8 Universal Features

<style scoped>
table {
  font-size: 15px;
}
</style>

| Feature | XGB | LGBM | CATB | EBM | LR | **Mean** |
|---------|:---:|:----:|:----:|:---:|:--:|:--------:|
| **card3** 💳 | 0.029 | 0.028 | 0.033 | 0.020 | 0.059 | <span style="color: #28a745;">**0.034**</span> |
| **TransactionAmt** 💰 | 0.014 | 0.019 | 0.016 | 0.026 | 0.034 | <span style="color: #5cb85c;">**0.022**</span> |
| **card1** 💳 | 0.013 | 0.013 | 0.012 | 0.029 | 0.029 | <span style="color: #8bc34a;">**0.019**</span> |

**Key Insights:** 💳 Card attributes dominate | 💰 Amount matters | 📍 Geography signals

---

# Explainability: SHAP Analysis

<div class="columns">
<div>

![width:640px](../results/figs/shap_summary_lgbm.png)

</div>
<div>

## Global + Local Explanations

- 🔴 **Red:** High value
- 🔵 **Blue:** Low value
- ➡️ **Position:** Impact on fraud probability
- 🎯 **Enables:** Trust + regulatory compliance

</div>
</div>

---

# Why Did TabNet Fail?

<style scoped>
table {
  font-size: 17px;
}
</style>

| Factor | TabNet Limitations | GBDT Advantages |
|--------|-------------------|-----------------|
| **1️⃣ Dataset Size** | 200K samples **too small** for deep learning<br>Needs 1M+ samples to learn effectively | More **sample-efficient**<br>Performs well on smaller datasets |
| **2️⃣ Hyperparameters** | **Very sensitive** to n_d, n_a settings<br>Baseline configs suboptimal | **Robust to defaults**<br>Less tuning required |
| **3️⃣ Feature Engineering** | Internal feature processing may be **suboptimal**<br>Limited preprocessing benefits | **Benefits from preprocessing**<br>Leverages domain knowledge |

---

# Production Recommendations

<style scoped>
table {
  font-size: 16px;
}
</style>

| Scenario | Recommended Model | Key Benefits | Use Case |
|----------|------------------|--------------|----------|
| **Automated Blocking** | ✅ **LightGBM + SHAP** | ✓ Maximize PR-AUC (0.2359)<br>✓ Catch most fraud<br>✓ SHAP for audit trails<br>✓ Monthly retraining | High-volume transactions |
| **Manual Review** | ✅ **EBM** | ✓ Built-in interpretability<br>✓ Acceptable performance (0.1153)<br>✓ Regulatory friendly<br>✓ No post-hoc tools needed | Borderline cases |

### 🎯 Best Practice: **Hybrid Approach**
LGBM (initial scoring) → EBM (manual review cases)

---

# Key Contributions

<div class="columns">
<div>

**1. Comprehensive Benchmark**  
3 paradigms on fraud data

**2. Statistical Rigor**  
Bootstrap CI + tests

**3. Explainability**  
Feature consensus + SHAP

</div>
<div>

**4. Practical Guidelines**  
Deployment recommendations

**5. Reproducible**  
Complete code available

</div>
</div>

---

<!-- _class: lead -->
# Conclusions

## 🏆 GBDT Superiority
**LightGBM** best performance (PR-AUC 0.2359)

## 🔍 Interpretable ML Viability  
**EBM** competitive with built-in interpretability

## 🤖 Deep Learning Limitations
**TabNet** underperforms GBDT significantly | No advantage over simpler models

## 🎯 Universal Features
**8 features** consistent across models

## 💡 Take-Home Message
**For medium-sized tabular fraud detection: Stick with GBDT**

---

# Future Work

**🔧 Hyperparameter Optimization**  
Extensive tuning (50-100 trials) for all models

**📊 Larger Dataset**  
Evaluate on full 590K samples (vs current 200K)

**💰 Cost-Sensitive Learning**  
Incorporate real business loss functions

**⚖️ Fairness Analysis**  
Check bias across demographic groups

**🔄 Online Learning**  
Real-time adaptation for concept drift

---

<!-- _class: lead -->
# Questions?

## Thank you for your attention! 🙏

**Contact:**
- Email: thlinh.ngo@gmail.com
- GitHub: https://github.com/magicpro97/fraud-detection-benchmark
- Paper: Available in LaTeX format

---

# Backup Slides

---

# Calibration Curves

![width:680px](../results/figs/calibration_curve.png)

- **LGBM:** Well-calibrated (follows diagonal)
- **TabNet:** Underconfident (below diagonal)
- **EBM:** Needs Platt scaling

---

# Local Explanations: Case Studies

<div class="columns">
<div>

![width:600px](../results/figs/local_explanations_lgbm/waterfall_tp_1.png)

</div>
<div>

## True Positive Example

- High `TransactionAmt` → fraud signal
- Specific `card3` bin → risk increase
- Model correctly identifies patterns

</div>
</div>

---

# Computational Resources

## Training Time (200K samples)

| Model | Time | Hardware |
|-------|------|----------|
| **GBDT** | < 1 minute | CPU |
| **TabNet** | 2.5 minutes | GPU (RTX 3080 Ti) |
| **EBM** | 1.5 minutes | CPU |

### 💡 Insight
GBDT not only **more accurate** but also **faster**!

---

# Hyperparameter Configurations

<div class="columns">
<div>

## GBDT
- n_estimators: 300
- max_depth: 6
- learning_rate: 0.05

## TabNet
- n_d / n_a: 64
- n_steps: 5
- gamma: 1.5

</div>
<div>

## EBM
- max_bins: 256
- interactions: 10

**Note:** Baseline configs  
Future: extensive tuning

</div>
</div>

---

# Statistical Test Details

<div class="columns">
<div>

## Bootstrap
1. Stratified resample
2. 1,000 iterations
3. 95% CI: 2.5th, 97.5th percentiles

## McNemar Table
```
      M2✓  M2✗
M1✓    a    b
M1✗    c    d
```
χ² = (|b-c|-1)² / (b+c)

</div>
<div>

## DeLong Test
- Mann-Whitney U
- Z = (AUC₁-AUC₂)/SE

</div>
</div>
