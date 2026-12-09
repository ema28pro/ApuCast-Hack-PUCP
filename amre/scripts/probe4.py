"""Original AMRE variants on top of the best kernel so far: adaptive relevance (AK), local mean function (MOS)."""
import sys
import probe3 as P3

BEST = P3.VARIANTS["c_beta_extra_rec"]
P3.VARIANTS = {
    "ak25": {**BEST, "adapt": 0.25}, "ak50": {**BEST, "adapt": 0.5}, "ak25x2": {**BEST, "adapt": 0.25, "adapt_iters": 2},
    "mos30": {**BEST, "beta": 0, "mos": 30.0}, "mos300": {**BEST, "beta": 0, "mos": 300.0},
    "mos_beta": {**BEST, "beta": 0.4, "mos": 300.0}, "ak_mos": {**BEST, "beta": 0, "mos": 100.0, "adapt": 0.25},
}
if __name__ == "__main__":
    P3.main(sys.argv[1:] or list(P3.VARIANTS), "probe4")
