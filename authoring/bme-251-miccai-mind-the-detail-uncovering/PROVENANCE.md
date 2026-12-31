# Source record (private)

Jan Nikolas Morshuis, Christian Schlarmann, Thomas Küstner, Christian F. Baumgartner and Matthias Hein. “Mind the Detail: Uncovering Clinically Relevant Image Details in Accelerated MRI with Semantically Diverse Reconstructions.” Medical Image Computing and Computer Assisted Intervention, MICCAI 2025, pp. 356–366. Seed year 2025. The repository bibliography gives Springer 2026, DOI 10.1007/978-3-032-04937-7_34. Read the full prefetched arXiv:2507.00670v1 (1 July 2025), https://arxiv.org/pdf/2507.00670.pdf via paper.txt. The PDF, text and checkout are symlinks. No weights or patient data.

https://github.com/nikolasmorshuis/sdr at fa01135ae6032375771bbb30f70a81cbc4599ddf (verified HEAD). Retain UPSTREAM-LICENSE with the benchmark for distribution. The copyright line identifies an author and is excluded from the blind solver view.

| Paper | Official implementation | Benchmark |
|---|---|---|
| §3.1 Eq 1, §3.2 DC | sdr/physics.py fft2c, ifft2c, MulticoilMRI, conjugate_gradient and sdr/method.py _data_consistent | physics.py, engine.py use measured mask, coil adjoint, CG and sampled-line replacement. Hermitian products correct the original bilinear complex CG. Coil recombination leaves a measurable residual. |
| §3.2 Eq 2, Alg 1 | sdr/method.py _project, generate_diverse_reconstructions | engine.py retains a fixed reference, two alternatives, sequential box feature repulsion, radius and DC. Search hooks replace random initialization and Adam. |
| §3.2 Eq 3, §3.3 Eq 4 | sdr/detector.py encode, roi_features, from_pretrained and sdr/method.py distance loop | Use the pluggable feature interface as in tests/test_method.py, with explicit magnitude ROI features instead of learned ViTDet. No Eq 4 training or pretrained detector replication. |
| §3.4 manual / automatic | sdr/boxes.py perturb_boxes, xywh_to_xyxy and sdr/detector.py propose | Manual branch only, uncertain boxes in native pixels with negative proposals. |
| §§4–6 and Figs 3–5 | sdr/data.py Sample.undersample, sdr/synthetic.py draw_knee, simulate_coils, make_sample, demo.py | tests/suite_gen.py adapts the official synthetic coronal knee, not the clinical cohort. Paper uses three images, ten common classes, separate Faster-RCNN, same-class NMS and recall/mAP at IoU 0.25. Benchmark measures regional fidelity, spurious change and contrast coverage directly on hidden tissue truth. Aligned prior, drift, focal change distribution and quantitative gates are task extensions. No clinical claims. |

## Round 1 extension

The pinned checkout and the byte-identical search engine and physics from the previous task are retained. The longitudinal signal model in `tests/suite_gen.py` adds first-order residual displacement, local quadrature foci, varying contrast support, overlapping readouts and elevated receiver noise on random lines. The spatial spread penalty is an evaluation extension. The anatomy generator includes additional views. These simulations and objectives belong to the benchmark. No upstream detector weights, subject scans or published performance estimates are used.
