# Project 2 Submission Checklist

Generated files:

- `outputs/project2_report.pdf`: report draft generated from actual experiments.
- `outputs/models/final_best_cifar_net.pt`: final CIFAR-10 model weights.
- `outputs/models/vgg_a_batchnorm_demo.pt`: VGG-A BatchNorm demo weights.
- `outputs/metrics.json`: ablation and BN landscape metrics.
- `outputs/final_metrics.json`: final longer-training model metrics.
- `outputs/figures/*.png`: figures used by the report.

Before uploading:

1. Open `outputs/project2_report.pdf`.
2. Replace these TODO fields in the report source or regenerate the report after editing `run_project2.py`:
   - Name
   - Student ID
   - GitHub code link
   - Model weights net-disk link
3. Upload the two weight files in `outputs/models/` to a net disk.
4. Upload the code folder to GitHub.
5. Submit the final PDF through elearning before the deadline.

Current measured result:

- Final model: `final_filters_48_96_192_relu_ce_adam`
- Parameters: 671450
- Test accuracy: 0.7810
- Test error: 0.2190
- Final training setup: 30000 CIFAR-10 training images, 10000 test images, 8 epochs.
