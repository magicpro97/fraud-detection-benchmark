# Presentation Materials

## 📂 Files

1. **PRESENTATION_SCRIPT.md** - Detailed speaking notes (15 minutes)
2. **SLIDES.md** - Marp-format slides (can convert to PDF/PPTX)
3. **SLIDES_OUTLINE.txt** - Quick reference outline

## 🎯 Presentation Structure (15 minutes)

### Part 1: Introduction (3 minutes)
- Slide 1: Title
- Slide 2: Problem Background  
- Slide 3: Research Questions
- Slide 4: Key Concepts

### Part 2: Methodology (2.5 minutes)
- Slide 5: Dataset & Methodology
- Slide 6: Evaluation Metrics

### Part 3: Why Metrics Matter (3 minutes)
- Slide 7: Why These Metrics Matter? ⭐ (with concrete example)
- Slide 8: Statistical Significance - Why? (with visualization)

### Part 4: Results (5.5 minutes)
- Slide 9: Main Results Table ⭐
- Slide 10: Statistical Significance ⭐
- Slide 11: PR Curves
- Slide 12: Feature Importance ⭐
- Slide 13: SHAP Analysis

### Part 5: Discussion (2.5 minutes)
- Slide 14: Why TabNet Failed?
- Slide 15: Production Recommendations ⭐

### Part 6: Conclusion (3 minutes)
- Slide 16: Key Contributions
- Slide 17: Conclusions ⭐
- Slide 18: Q&A

⭐ = Most important slides

## 🛠️ How to Use

### Option 1: Use Marp (Recommended)

1. **Install Marp CLI:**
   ```bash
   npm install -g @marp-team/marp-cli
   ```

2. **Convert to PDF:**
   ```bash
   cd presentation
   marp SLIDES.md --pdf --allow-local-files
   ```

3. **Convert to PowerPoint:**
   ```bash
   marp SLIDES.md --pptx --allow-local-files
   ```

4. **Preview in browser:**
   ```bash
   marp SLIDES.md --preview
   ```

### Option 2: Use VS Code with Marp Extension

1. Install extension: "Marp for VS Code"
2. Open `SLIDES.md`
3. Click preview icon (top right)
4. Export to PDF/PPTX from preview

### Option 3: Manual PowerPoint Creation

Use `PRESENTATION_SCRIPT.md` as guide to create slides in PowerPoint/Google Slides manually.

**Key slides to include figures:**
- Slide 9: `results/figs/pr_curves.png`
- Slide 11: `results/figs/shap_summary_lgbm.png`
- Backup slides: calibration, local explanations

## 📊 Required Figures

Copy these figures to presentation folder:

```bash
cd /home/linhnt/benchmark_paper_package_v14/benchmark_paper_package_v14
cp results/figs/pr_curves.png presentation/
cp results/figs/shap_summary_lgbm.png presentation/
cp results/figs/calibration_curve.png presentation/
cp results/figs/local_explanations_lgbm/waterfall_tp_1.png presentation/
```

## 🎤 Presentation Tips

### Before Presentation
- [ ] Practice with timer (aim for 13-14 minutes, leave time for Q&A)
- [ ] Test all figures display correctly
- [ ] Prepare backup slides (calibration, local explanations)
- [ ] Have paper/thesis ready for reference

### During Presentation
- ✅ Speak clearly, not too fast
- ✅ Use pointer for specific numbers in tables
- ✅ Pause after key findings
- ✅ Maintain eye contact
- ❌ Don't read slides word-for-word
- ❌ Don't apologize for limitations

### Key Messages to Emphasize
1. **GBDT dominance** - LightGBM best (0.2359 PR-AUC — Precision-Recall Area Under the Curve)
2. **TabNet disappointing** - no better than Logistic Regression
3. **EBM viable** - good interpretability-performance tradeoff
4. **Practical recommendations** - hybrid approach for production

## 📝 Quick Reference: Slide Timing

| Slide | Time | Topic |
|-------|------|-------|
| 1 | 0:30 | Title |
| 2 | 1:00 | Problem |
| 3 | 1:00 | RQs |
| 4 | 1:30 | Concepts |
| 5 | 1:30 | Dataset |
| 6 | 1:00 | Metrics |
| 7 | 1:30 | **Why Metrics Matter?** ⭐ |
| 8 | 1:30 | **Statistical Significance** ⭐ |
| 9 | 1:30 | **Main Results** |
| 10 | 1:00 | **Significance Tests** |
| 11 | 1:00 | PR Curves |
| 12 | 1:30 | Features |
| 13 | 1:00 | SHAP |
| 14 | 1:00 | TabNet Analysis |
| 15 | 1:30 | **Recommendations** |
| 16 | 1:00 | Contributions |
| 17 | 1:30 | **Conclusions** |
| 18 | Remaining | Q&A |

**Total: ~17.5 minutes** (can reduce to 15 by speaking faster on Slides 7-8)

## 🔧 Customization

### Update Personal Info

In `SLIDES.md`, replace:
- `[Your Name]` → Your actual name
- `[Supervisor Names]` → Supervisor names
- `[Your Institution]` → Your university
- `[Your Email]` → Your email
- `[Repository Link]` → GitHub repository URL

### Adjust Content

- **Shorter presentation (15 min)?** Keep Slide 7 brief (1 min) or skip Slide 8
- **Longer presentation (20 min)?** Add backup slides (calibration, case studies)
- **Technical audience?** Expand Slides 7-8 with more statistical details
- **Business audience?** Focus on recommendations (slide 15)

## 📌 Anticipated Questions & Answers

### Q1: "Why not tune TabNet hyperparameters?"
**A:** "This is a limitation. We used baseline configs for fair comparison. However, GBDT being robust to defaults while TabNet is sensitive is itself an important insight for practical deployment."

### Q2: "How does EBM work?"
**A:** "EBM is a Generalized Additive Model with pairwise interactions. It learns shape functions for each feature independently, then combines them. This provides interpretability while capturing interactions."

### Q3: "Did you test on other datasets?"
**A:** "Not yet - this is a limitation. IEEE-CIS is a standard benchmark. Future work will validate on multiple fraud datasets."

### Q4: "Computational cost differences?"
**A:** "GBDT: <1 min (CPU), TabNet: 2.5 min (GPU), EBM: 1.5 min (CPU). GBDT is both more accurate and faster."

### Q5: "Can you ensemble models?"
**A:** "Yes! We tested LGBM+XGB+CatBoost ensemble but improvement was minimal. Stacking with EBM as meta-learner for interpretability is a promising future direction."

## 🎨 Slide Design Notes

### Color Scheme
- **Primary:** Blue (#1a73e8) for headings
- **Success:** Green for positive results
- **Warning:** Yellow for moderate results
- **Error:** Red for poor results

### Fonts
- **Headings:** Bold, large (32-36pt)
- **Body:** Regular (24-28pt)
- **Tables:** Slightly smaller (20-22pt)

### Visual Hierarchy
1. Title (largest)
2. Key findings (bold, colored)
3. Supporting details (regular)
4. Fine print (smaller, gray)

## 📦 Package for Presentation

Create a portable package:

```bash
cd /home/linhnt/benchmark_paper_package_v14/benchmark_paper_package_v14
zip -r presentation_package.zip \
  presentation/ \
  results/figs/pr_curves.png \
  results/figs/shap_summary_lgbm.png \
  results/figs/calibration_curve.png \
  results/figs/performance_comparison.png
```

This creates a self-contained package with:
- ✅ All slides
- ✅ Speaking notes
- ✅ Required figures
- ✅ Backup materials

Ready to present anywhere! 🎤
