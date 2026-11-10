"""Debug: why does offline segmentation find 1 rep on squat_1human?"""
import warnings
warnings.simplefilter("ignore")
import numpy as np
import coach

video = "videos/squat_1human.mp4"
kp, eff_fps, vfps = coach.extract_keypoints(video, stride=1)
np.save("_kp_squat.npy", kp)
print("frames:", len(kp), "video fps:", vfps)

zero = (np.abs(kp).sum(axis=(1, 2)) == 0)
print("all-zero frames:", int(zero.sum()), "of", len(kp))
if zero.any():
    idx = np.where(zero)[0]
    print("  zero frame indices:", idx[:20], "..." if len(idx) > 20 else "")

kp2 = kp[::2]
print("\nkp[::2] frames:", len(kp2), "eff_fps:", vfps / 2)

for label, arr in (("full (all frames incl zeros)", kp2),
                   ("zeros removed", kp2[~zero[::2]])):
    if len(arr) < 20:
        print(label, "too short"); continue
    S, meta = coach.compute_signals(arr)
    knee = S["knee"]
    k = np.nan_to_num(knee, nan=np.nanmedian(knee))
    print(f"\n{label}: n={len(arr)}")
    print(f"  knee min={np.nanmin(knee):.1f} max={np.nanmax(knee):.1f} "
          f"p5={np.percentile(k,5):.1f} p95={np.percentile(k,95):.1f} "
          f"spread={np.percentile(k,95)-np.percentile(k,5):.1f}")
    reps = coach.segment_reps(knee, vfps / 2)
    print(f"  segment_reps -> {len(reps)} reps")
    if reps:
        print("  bounds:", [(r["start"], r["end"], round(r["rom"], 1)) for r in reps][:10])
