"""Phase I: synthetic RTL dataset (paper Section 2.1 and Appendix A).

IMPORTANT: this is NOT real RTL data. Every row is produced by a hand-written
formula plus Gaussian noise, so any model trained on it is only learning that
formula.  Slack = clock period - path delay.
"""
import numpy as np
import pandas as pd

FEATURES = ["gate_count", "max_logic_depth", "avg_fanout",
            "num_flip_flops", "clock_freq_mhz"]
TARGET = "timing_slack_ns"
BASE_GATE_DELAY_NS = 0.05   # ns per gate, as in the paper's code


def path_delay_ns(depth, fanout, gate_count, noise):
    """Delay ~ depth * gate_delay * fanout + 0.1*ln(gates) + noise (ns)."""
    return depth * BASE_GATE_DELAY_NS * fanout + np.log(gate_count) * 0.1 + noise


def timing_slack_ns(clock_freq_mhz, delay_ns):
    """Slack = required time (the clock period in ns) - arrival time."""
    return 1000.0 / clock_freq_mhz - delay_ns


def generate_synthetic_rtl_data(n_samples=2000, seed=42):
    """Return a DataFrame with FEATURES + TARGET.

    The paper's code uses numpy's global seed and the same order of random
    draws; we keep that order so the stream matches the paper's script.
    """
    np.random.seed(seed)
    gate_count = np.random.randint(100, 10000, n_samples)
    max_logic_depth = np.random.randint(5, 50, n_samples)
    avg_fanout = np.random.uniform(1.0, 5.0, n_samples)
    num_flip_flops = np.random.randint(10, 2000, n_samples)
    clock_freq = np.random.choice([100, 200, 300, 400, 500], n_samples)
    noise = np.random.normal(0, 0.5, n_samples)

    delay = path_delay_ns(max_logic_depth, avg_fanout, gate_count, noise)
    slack = timing_slack_ns(clock_freq, delay)
    return pd.DataFrame({
        "gate_count": gate_count,
        "max_logic_depth": max_logic_depth,
        "avg_fanout": avg_fanout,
        "num_flip_flops": num_flip_flops,
        "clock_freq_mhz": clock_freq,
        TARGET: slack,
    })
