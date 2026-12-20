"""Worked-solution cell definitions for engstat (Chapters 00 through 09)."""

from __future__ import annotations

from _helpers import code, md

SOLUTIONS_00_09: dict[str, dict] = {}

# ========================================================================================
# 00_solutions (00_python_numpy_pandas)
SOLUTIONS_00_09['00_python_numpy_pandas'] = {
    'title': '00 · Python, NumPy, and pandas for Engineering Data',
    'imports': ['import pandas as pd', 'from engstat import datasets, describe'],
    'setup': (
        '# Load the NIST silicon resistivity table (5 probes, 5 readings per probe)\n'
        'data = np.loadtxt(datasets.path("SiRstv.dat"), skiprows=60)\n'
        'df = pd.DataFrame({"probe": data[:, 0].astype(int), "resistivity": data[:, 1]})'
    ),
    'answers': [
        [
            md(
                '**Step-by-Step Plan:** For each probe $g \\in \\{1, \\dots, 5\\}$ with $n = 5$ repeat '
                'resistivity readings, we summarize center and spread in two ways: using all values via '
                'the sample mean $\\bar x_g$ and sample standard deviation $s_g$, and using sorted '
                'positions via the median and interquartile range, $\\mathrm{IQR}\\mathstrut_g$. In '
                '$\\bar x_g$, the numerator adds all $n$ readings and the denominator divides by $n$. '
                'In $s_g$, the numerator adds the squared distances from $\\bar x_g$ and the denominator '
                'divides by $n - 1$ so the spread estimate is unbiased on small samples. Finally, '
                '$\\mathrm{IQR}\\mathstrut_g$ subtracts the 25th percentile from the 75th percentile:\n\n'
                '$$\n'
                '\\bar{x}_g = \\frac{1}{n}\\sum_{i=1}^{n} x_{gi}, \\qquad\n'
                's_g = \\sqrt{\\frac{1}{n - 1}\\sum_{i=1}^{n}(x_{gi} - \\bar{x}_g)^2}, \\qquad\n'
                '\\mathrm{IQR}_g = \\hat{Q}_{0.75}(x_g) - \\hat{Q}_{0.25}(x_g).\n'
                '$$\n\n'
                'When a probe only has $n = 5$ sorted readings $x_{(1)} \\le x_{(2)} \\le x_{(3)} \\le '
                'x_{(4)} \\le x_{(5)}$, linear percentile interpolation lands directly on the second '
                'and fourth readings, so $\\mathrm{IQR}\\mathstrut_g = x_{(4)} - x_{(2)}$ depends on '
                'just two points and jumps around more than $s_g$.'
            ),
            code(
                '# Group resistivity readings by probe number and compute all four summaries\n'
                'g = df.groupby("probe")["resistivity"]\n'
                'table = pd.DataFrame(\n'
                '    {\n'
                '        "median": g.median(),\n'
                '        "IQR": g.quantile(0.75) - g.quantile(0.25),\n'
                '        "mean": g.mean(),\n'
                '        "SD": g.std(ddof=1),\n'
                '    }\n'
                ')\n'
                'print(table.round(4))\n'
                '\n'
                '# Compare how widely IQR and SD vary from the quietest probe to the noisiest probe\n'
                "iqr_ratio = float(table['IQR'].max() / table['IQR'].min())\n"
                "sd_ratio = float(table['SD'].max() / table['SD'].min())\n"
                'print(f"\\nMax/min spread ratio -> IQR: {iqr_ratio:.2f}x vs SD: {sd_ratio:.2f}x")\n'
                '\n'
                '# Verify table shape, exact order-statistic IQR at n = 5, and spread stability\n'
                "p1_sorted = np.sort(df.loc[df['probe'] == 1, 'resistivity'].to_numpy())\n"
                'assert table.shape == (5, 4)\n'
                "assert np.isclose(table.loc[1, 'IQR'], p1_sorted[3] - p1_sorted[1], rtol=1e-12)\n"
                'assert iqr_ratio > 3.0 * sd_ratio\n'
                '\n'
                '# Plot (a) mean vs median centers and (b) SD vs IQR spreads across the five probes\n'
                'fig, (ax1, ax2) = plotting.figure(1, 2)\n'
                'probes = table.index.to_numpy()\n'
                'ax1.scatter(\n'
                "    df['probe'],\n"
                "    df['resistivity'],\n"
                '    s=20,\n'
                '    alpha=0.45,\n'
                "    color=plotting.COLORS['cerulean'],\n"
                "    label='Replicates (n = 5)',\n"
                ')\n'
                "ax1.plot(probes, table['mean'], 'o-', color=plotting.COLORS['cobalt'], label='Sample mean')\n"
                'ax1.plot(\n'
                '    probes,\n'
                "    table['median'],\n"
                "    's--',\n"
                "    color=plotting.COLORS['crimson'],\n"
                "    label='Sample median',\n"
                ')\n'
                'ax1.set_xticks(probes)\n'
                'ax1.set_ylim(195.95, 196.42)\n'
                "ax1.set_xlabel('Probe index (-)')\n"
                "ax1.set_ylabel(r'Silicon resistivity ($\\Omega\\cdot\\mathrm{cm}$)')\n"
                "ax1.legend(loc='lower left')\n"
                "plotting.panel_label(ax1, '(a)', 'Probe location estimators')\n"
                '\n'
                'w = 0.34\n'
                'ax2.bar(\n'
                '    probes - w / 2,\n'
                "    table['SD'],\n"
                '    width=w,\n'
                "    color=plotting.COLORS['cobalt'],\n"
                "    label='Sample SD s',\n"
                ')\n'
                'ax2.bar(\n'
                '    probes + w / 2,\n'
                "    table['IQR'],\n"
                '    width=w,\n'
                "    color=plotting.COLORS['coral'],\n"
                "    label='Sample IQR',\n"
                ')\n'
                'ax2.set_xticks(probes)\n'
                'ax2.set_ylim(0.0, 0.205)\n'
                "ax2.set_xlabel('Probe index (-)')\n"
                "ax2.set_ylabel(r'Within-probe spread ($\\Omega\\cdot\\mathrm{cm}$)')\n"
                "ax2.legend(loc='upper left')\n"
                "plotting.panel_label(ax2, '(b)', 'Probe dispersion estimators')\n"
                'plt.show()'
            ),
            md(
                '**How to Read the Figure:** In panel `(a)`, the five individual wafer readings per '
                'probe (cerulean circles) cluster within a $0.25$ $\\Omega\\cdot\\mathrm{cm}$ band where '
                'the sample mean (cobalt circles) and median (crimson squares) track each other closely '
                'across probes 1 through 5. In panel `(b)`, the cobalt sample-standard-deviation bars '
                'stay steady near $0.09$ to $0.14$ $\\Omega\\cdot\\mathrm{cm}$, whereas the coral '
                'interquartile-range bars swing more than sixfold because $\\mathrm{IQR}$ relies on only '
                'two middle readings at $n = 5$.\n\n'
                '**Engineering Takeaway:** Across the five NIST four-point resistivity probes, medians '
                'and means agree closely on the highest and lowest probes while shifting slightly on '
                'the middle probes within ordinary repeat scatter. The within-probe standard deviation '
                '$s_g$ varies by only $1.58\\times$ across probes, spanning $0.0875$ to $0.1380$ '
                '$\\Omega\\cdot\\mathrm{cm}$, whereas the $\\mathrm{IQR}$ jumps by $6.04\\times$, '
                'spanning $0.0263$ to $0.1588$ $\\Omega\\cdot\\mathrm{cm}$, because at $n = 5$ it only '
                'looks at $x_{(4)} - x_{(2)}$. On small, clean metrology subgroups without wild '
                'outliers, $s_g$ gives a much steadier measure of instrument repeatability than sample '
                'quartiles.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** The standard error of the mean measures how much a sample '
                'average $\\bar x$ is expected to wiggle from batch to batch. In the unbiased formula '
                '$\\mathrm{SE}\\mathstrut_1(\\bar x)$, the numerator uses the sample standard deviation '
                '$s_1$ (dividing squared deviations by $n - 1$, or `ddof=1`), and the denominator '
                'divides by $\\sqrt{n}$ because averaging $n$ independent readings averages out random '
                'noise. If we instead use NumPy\'s default divisor $n$ (`ddof=0`), every standard error '
                '$\\mathrm{SE}\\mathstrut_0(\\bar x)$ is scaled downward by $\\sqrt{(n - 1)/n}$, '
                'creating a predictable negative relative bias that depends only on $n$:\n\n'
                '$$\n'
                '\\mathrm{SE}_1(\\bar{x}) = \\frac{s_1}{\\sqrt{n}}, \\qquad\n'
                '\\mathrm{SE}_0(\\bar{x}) = \\sqrt{\\frac{n - 1}{n}}\\mathrm{SE}_1(\\bar{x}), \\qquad\n'
                '\\frac{\\mathrm{SE}_0(\\bar{x}) - \\mathrm{SE}_1(\\bar{x})}{\\mathrm{SE}_1(\\bar{x})}\n'
                '= \\sqrt{\\frac{n - 1}{n}} - 1.\n'
                '$$'
            ),
            code(
                '# Unbiased standard error of the mean using divisor n - 1 (ddof=1)\n'
                'def standard_error(x) -> float:\n'
                '    arr = np.asarray(x, dtype=float)\n'
                '    d = arr - np.median(arr)  # shift by median first to preserve trailing digits\n'
                '    return float(d.std(ddof=1) / np.sqrt(arr.size))\n'
                '\n'
                '\n'
                '# Biased standard error using NumPy default divisor n (ddof=0)\n'
                'def standard_error_ddof0(x) -> float:\n'
                '    arr = np.asarray(x, dtype=float)\n'
                '    d = arr - np.median(arr)\n'
                '    return float(d.std(ddof=0) / np.sqrt(arr.size))\n'
                '\n'
                '\n'
                '# Apply both functions to each probe of size n = 5 and measure the percentage drop\n'
                "se_table = df.groupby('probe')['resistivity'].agg(\n"
                "    mean='mean',\n"
                '    se_ddof1=standard_error,\n'
                '    se_ddof0=standard_error_ddof0,\n'
                ')\n'
                "se_table['rel_bias_pct'] = 100.0 * (\n"
                "    (se_table['se_ddof0'] - se_table['se_ddof1']) / se_table['se_ddof1']\n"
                ')\n'
                'theory_bias = np.sqrt(4.0 / 5.0) - 1.0\n'
                'print(se_table.round(5))\n'
                'print(f"\\nTheoretical relative bias at n = 5: {100.0 * theory_bias:.4f} %")\n'
                '\n'
                '# Check exact agreement with sqrt((n - 1) / n) - 1 across all five probes\n'
                "assert np.allclose(se_table['rel_bias_pct'] / 100.0, theory_bias, rtol=1e-12)\n"
                "assert bool(np.all((se_table['se_ddof1'] > 0.035) & (se_table['se_ddof1'] < 0.065)))"
            ),
            md(
                "**Engineering Takeaway:** Leaving `ddof=0` in `np.std` understates the standard error "
                'on every $n = 5$ probe by $1 - \\sqrt{4/5} = 10.557$ %, making error bars and '
                'confidence intervals look artificially narrow. With the proper `ddof=1` divisor, each '
                'probe average carries an uncertainty of $0.0391$ to $0.0617$ $\\Omega\\cdot\\mathrm{cm}$. '
                'That uncertainty is roughly half as wide as the $0.1011$ $\\Omega\\cdot\\mathrm{cm}$ '
                'span between the lowest and highest probe averages, warning us not to treat small '
                'probe-to-probe differences as real hardware bias.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** All 25 readings in `SiRstv.dat` sit near $196.2$ '
                '$\\Omega\\cdot\\mathrm{cm}$ and share their first three digits. Before squaring '
                'deviations, we subtract the sample median $m = \\mathrm{median}(x)$ to form small '
                'centered offsets $d_i = x_i - m$ so floating-point arithmetic preserves full trailing '
                'precision without altering the spread. Adding the mean offset $\\bar d$ back to $m$ '
                'recovers $\\bar x$, dividing the sum of squared deviations $(d_i - \\bar d)^2$ by '
                '$n - 1$ gives $s$, and dividing $s$ by $\\sqrt{n}$ gives the standard error '
                '$\\mathrm{SE}$:\n\n'
                '$$\n'
                'd_i = x_i - m, \\qquad \\bar{x} = m + \\bar{d}, \\qquad\n'
                's = \\sqrt{\\frac{1}{n - 1}\\sum_{i=1}^{n}(d_i - \\bar{d})^2}, \\qquad\n'
                '\\mathrm{SE} = \\frac{s}{\\sqrt{n}}.\n'
                '$$'
            ),
            code(
                '# Plain-NumPy descriptive summary with median shifting for numerical accuracy\n'
                'def my_summary(x) -> dict[str, float | int]:\n'
                '    arr = np.asarray(x, dtype=float)\n'
                '    n = int(arr.size)\n'
                '    med = float(np.median(arr))\n'
                '    d = arr - med  # centered offsets remove shared leading digits\n'
                '    mean = float(med + np.mean(d))\n'
                '    std = float(np.std(d, ddof=1))\n'
                '    q25, q75 = np.percentile(d, [25.0, 75.0])\n'
                '    return {\n'
                '        "n": n,\n'
                '        "mean": mean,\n'
                '        "std": std,\n'
                '        "se": float(std / np.sqrt(n)),\n'
                '        "median": med,\n'
                '        "iqr": float(q75 - q25),\n'
                '    }\n'
                '\n'
                '\n'
                '# Compare all six values against engstat.describe.summary on SiRstv.dat\n'
                "mine = my_summary(df['resistivity'])\n"
                "lib = describe.summary(df['resistivity'])\n"
                'for key, val in mine.items():\n'
                '    ref = getattr(lib, key)\n'
                '    print(f"{key:<8} custom = {val:12.7f}   library = {ref:12.7f}   |diff| = {abs(val - ref):.2e}")\n'
                '\n'
                "assert mine['n'] == lib.n == 25\n"
                "for key in ('mean', 'std', 'se', 'median', 'iqr'):\n"
                '    assert np.isclose(mine[key], getattr(lib, key), rtol=1e-13, atol=1e-15)'
            ),
            md(
                "**Engineering Takeaway:** All six numbers from `my_summary` match `describe.summary` "
                'to within $10^{-15}$ $\\Omega\\cdot\\mathrm{cm}$ across the $N = 25$ wafer observations. '
                'Subtracting the median before computing variance prevents floating-point rounding loss '
                'whenever precision measurements vary only in their fourth or fifth significant digit, '
                "while `np.percentile` reproduces the library's linear-interpolation interquartile range."
            ),
        ],
    ],
}

# ========================================================================================
# 01_solutions (01_describing_data)
SOLUTIONS_00_09['01_describing_data'] = {
    'title': '01 · Summarizing Data, Outliers, and Bell-Curve Checks',
    'imports': ['from scipy import stats', 'from engstat import describe', 'from engstat import hypothesis as ht'],
    'setup': '',
    'answers': [
        [
            md(
                '**Step-by-Step Plan:** A single misplaced decimal point pulls sums and squared '
                'deviations strongly, whereas rank-based summaries depend only on the middle of the '
                'sorted data. To compare spreads on the same scale as the standard deviation $s$, we '
                'use the scaled median absolute deviation, $\\mathrm{MAD}\\mathstrut_{\\sigma}$: the '
                'numerator finds the median distance of all points from the sample median $\\tilde x$, '
                'and the denominator divides by $\\Phi^{-1}(0.75) \\approx 0.6745$, which is the '
                'half-width containing the middle 50 % of a standard bell curve, so that '
                '$\\mathrm{MAD}\\mathstrut_{\\sigma}$ estimates $\\sigma$ on clean normal data:\n\n'
                '$$\n'
                '\\tilde{x} = \\mathrm{median}(x), \\qquad\n'
                '\\mathrm{MAD}_{\\sigma}(x) = \\frac{\\mathrm{median}(\\lvert x_i - \\tilde{x}\\rvert)}{\\Phi^{-1}(0.75)}\n'
                '\\approx 1.4826022 \\cdot \\mathrm{median}(\\lvert x_i - \\tilde{x}\\rvert).\n'
                '$$\n\n'
                'When we append one typo $x_{n+1} = 10\\tilde x$ to $n = 20$ clean readings, $\\bar x$ '
                'shifts by roughly $x_{n+1}/(n + 1)$ and $s$ balloons because it squares the large '
                'error, whereas $\\tilde x$ and $\\mathrm{MAD}\\mathstrut_{\\sigma}$ move by at most '
                'half a step in the sorted list.'
            ),
            code(
                '# Simulate 20 clean shaft diameters near 100 mm, then append one 10x decimal typo\n'
                'rng = np.random.default_rng(1)\n'
                'x_clean = rng.normal(100.0, 5.0, 20)\n'
                'x_contam = np.r_[x_clean, 10.0 * np.median(x_clean)]\n'
                '\n'
                's_clean = describe.summary(x_clean)\n'
                's_contam = describe.summary(x_contam)\n'
                '\n'
                '# Measure the relative percentage shift caused by the single bad reading\n'
                "metrics = ('mean', 'std', 'median', 'mad')\n"
                'rel_shifts = {}\n'
                'for m in metrics:\n'
                '    v0, v1 = getattr(s_clean, m), getattr(s_contam, m)\n'
                '    rel_shifts[m] = (v1 - v0) / v0\n'
                '    print(f"{m:<8} clean = {v0:8.3f}   contaminated = {v1:8.3f}   shift = {100.0 * rel_shifts[m]:+9.2f} %")\n'
                '\n'
                "assert rel_shifts['mean'] > 0.40\n"
                "assert rel_shifts['std'] > 40.0\n"
                "assert abs(rel_shifts['median']) < 0.02\n"
                "assert abs(rel_shifts['mad']) < 0.15\n"
                '\n'
                '# Plot (a) center +/- spread intervals and (b) percentage shift on a log scale\n'
                'fig, (ax1, ax2) = plotting.figure(1, 2)\n'
                'y_pos = np.array([3.0, 2.0, 1.0, 0.0])\n'
                'centers = [s_clean.mean, s_contam.mean, s_clean.median, s_contam.median]\n'
                'spreads = [s_clean.std, s_contam.std, s_clean.mad, s_contam.mad]\n'
                'colors = [\n'
                "    plotting.COLORS['cobalt'],\n"
                "    plotting.COLORS['crimson'],\n"
                "    plotting.COLORS['cerulean'],\n"
                "    plotting.COLORS['indigo'],\n"
                ']\n'
                "labels_y = ['Mean +/- SD (clean)', 'Mean +/- SD (contam.)', 'Median +/- MAD (clean)', 'Median +/- MAD (contam.)']\n"
                'for yp, c0, sp, col in zip(y_pos, centers, spreads, colors):\n'
                "    ax1.errorbar(c0, yp, xerr=sp, fmt='o', color=col, capsize=3.5, lw=1.6)\n"
                "ax1.axvline(100.0, ls='--', lw=1.0, color=plotting.COLORS['muted'])\n"
                'ax1.set_yticks(y_pos, labels_y)\n'
                "ax1.set_xlabel('Measured shaft diameter (mm)')\n"
                "ax1.set_ylabel('Estimator and condition (-)')\n"
                "plotting.panel_label(ax1, '(a)', r'$1\\sigma$ location-scale intervals')\n"
                '\n'
                "names_bar = ['Mean', 'SD', 'Median', 'MAD']\n"
                'vals_pct = [100.0 * abs(rel_shifts[m]) for m in metrics]\n'
                'ax2.bar(\n'
                '    names_bar,\n'
                '    vals_pct,\n'
                '    color=[\n'
                "        plotting.COLORS['crimson'],\n"
                "        plotting.COLORS['carmine'],\n"
                "        plotting.COLORS['cobalt'],\n"
                "        plotting.COLORS['cerulean'],\n"
                '    ],\n'
                '    width=0.55,\n'
                ')\n'
                "ax2.set_yscale('log')\n"
                "ax2.set_xlabel('Summary estimator (-)')\n"
                "ax2.set_ylabel('Absolute relative shift (%)')\n"
                "plotting.panel_label(ax2, '(b)', 'Sensitivity to one 10x error')\n"
                'plt.show()'
            ),
            md(
                '**How to Read the Figure:** In panel `(a)`, the clean $\\bar{x} \\pm s$ bar (cobalt) '
                'and both $\\tilde{x} \\pm \\mathrm{MAD}\\mathstrut_{\\sigma}$ bars (cerulean and indigo) '
                'sit tightly on the dashed $100$ mm target, whereas adding one $1000$ mm typo stretches '
                'the contaminated $\\bar{x} \\pm s$ bar (crimson) across hundreds of millimeters. Panel '
                '`(b)` plots those percentage shifts on a logarithmic axis, showing mean and standard '
                'deviation jumping by orders of magnitude while median and '
                '$\\mathrm{MAD}\\mathstrut_{\\sigma}$ stay anchored.\n\n'
                '**Engineering Takeaway:** One decimal-point recording typo out of 21 measurements '
                '(only 4.8 % bad data) pulls the sample mean upward by more than $+43$ % and inflates '
                'the sample standard deviation more than sixtyfold, wrecking traditional $\\bar x \\pm '
                'k s$ screening limits. On the exact same corrupted sample, the median shifts by less '
                'than 1 % and $\\mathrm{MAD}\\mathstrut_{\\sigma}$ changes by less than 12 %, keeping '
                'a steady baseline so an automated data check can spot the $1000$ mm entry immediately.'
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:** Grubbs' test checks whether the single furthest reading in a "
                'batch sits too many standard deviations away from the mean to happen by chance under '
                'a bell curve. In the test score $G$, the numerator finds the largest absolute gap '
                '$\\lvert x_i - \\bar x\\rvert$ across all $N$ points, and the denominator divides by '
                'the sample standard deviation $s$ computed across *all* $N$ points, including any '
                'outliers. The threshold $G_{\\mathrm{crit}}(\\alpha, N)$ adjusts the Student $t$ '
                'cutoff for testing the most extreme of $N$ readings:\n\n'
                '$$\n'
                'G = \\frac{\\max_{1 \\le i \\le N} \\lvert x_i - \\bar{x}\\rvert}{s}, \\qquad\n'
                'G_{\\mathrm{crit}}(\\alpha, N) = \\frac{N - 1}{\\sqrt{N}}\n'
                '\\sqrt{\\frac{t_{1-\\alpha/(2N), N-2}^2}{N - 2 + t_{1-\\alpha/(2N), N-2}^2}}.\n'
                '$$\n\n'
                'When *two* identical high spikes enter the sample together, both enter the denominator '
                '$s$ and swell it so strongly that $G$ cannot exceed $\\sqrt{(N - 2)(N - 1)/(2N)}$, '
                'pushing $G$ below $G_{\\mathrm{crit}}$.'
            ),
            code(
                '# Build a clean 20-point normal batch, then test 1 spike vs 2 identical +5 sigma spikes\n'
                'rng = np.random.default_rng(2)\n'
                'base = rng.normal(100.0, 5.0, 20)\n'
                'x_one = np.r_[base, 125.0]\n'
                'x_two = np.r_[base, 125.0, 125.0]\n'
                '\n'
                "r_one = ht.grubbs(x_one, alpha=0.05)\n"
                "r_two = ht.grubbs(x_two, alpha=0.05)\n"
                'for label, arr, res in (\n'
                "    ('Single +5 sigma outlier (N = 21)', x_one, r_one),\n"
                "    ('Paired +5 sigma outliers (N = 22)', x_two, r_two),\n"
                '):\n'
                "    g_crit = res.extra['critical_value']\n"
                '    print(\n'
                '        f"{label}: mean = {arr.mean():.2f}, s = {arr.std(ddof=1):.2f}, "\n'
                '        f"G = {res.statistic:.3f} (G_crit = {g_crit:.3f}), p = {res.p_value:.4f}"\n'
                '    )\n'
                '\n'
                '# Verify that 1 spike is caught (p < 0.01) while 2 identical spikes mask each other (p > 0.05)\n'
                'assert r_one.p_value < 0.01\n'
                "assert r_one.statistic > r_one.extra['critical_value']\n"
                'assert r_two.p_value > 0.05\n'
                "assert r_two.statistic < r_two.extra['critical_value']"
            ),
            md(
                '**Engineering Takeaway:** A single $+5\\sigma$ spike at $125.0$ units produces '
                '$G > G_{\\mathrm{crit}}$ with $p < 0.01$ and is flagged right away. Adding a second '
                'identical spike at $125.0$ units pulls $\\bar x$ upward and swells $s$, driving $G$ '
                'below $G_{\\mathrm{crit}}$ with $p > 0.05$ so neither bad reading is flagged. Because '
                'single-outlier tests based on $\\bar x$ and $s$ allow two glitches in the same batch '
                'to hide (*mask*) each other, production pipelines should also check normal probability '
                'plots and outlier-resistant scores $\\lvert x_i - \\tilde x\\rvert / '
                '\\mathrm{MAD}\\mathstrut_{\\sigma}$.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** A trimmed mean balances noise reduction with outlier protection '
                'by removing a fixed fraction $\\gamma \\in [0, 0.5)$ of points from *each* end of the '
                'sorted batch before averaging the middle. First we sort the $n$ readings from smallest '
                'to largest, $x_{(1)} \\le x_{(2)} \\le \\dots \\le x_{(n)}$, and count '
                '$k = \\lfloor \\gamma n \\rfloor$ extreme readings to drop from the bottom and $k$ '
                'from the top. Then the numerator sums the remaining $n - 2k$ middle values and the '
                'denominator divides by $n - 2k$:\n\n'
                '$$\n'
                'k = \\lfloor \\gamma n \\rfloor, \\qquad\n'
                '\\bar{x}_{\\gamma} = \\frac{1}{n - 2k}\\sum_{i=k+1}^{n-k} x_{(i)}.\n'
                '$$'
            ),
            code(
                '# Compute a symmetric trimmed mean by sorting and dropping k = floor(proportion * n) per tail\n'
                'def trimmed_mean(x, proportion: float = 0.10) -> float:\n'
                '    if not 0.0 <= proportion < 0.5:\n'
                "        raise ValueError('proportion must satisfy 0.0 <= proportion < 0.5.')\n"
                '    v = np.sort(np.asarray(x, dtype=float))\n'
                '    k = int(np.floor(proportion * v.size))\n'
                '    interior = v[k : v.size - k]\n'
                '    med = float(np.median(interior))\n'
                '    return float(med + np.mean(interior - med))\n'
                '\n'
                '\n'
                '# Test both an exact integer trim count (n = 20, k = 2) and a floored count (n = 25, k = 2)\n'
                'rng = np.random.default_rng(3)\n'
                'x20 = np.r_[rng.normal(50.0, 2.0, 18), 80.0, 95.0]\n'
                'x25 = np.r_[rng.normal(50.0, 2.0, 23), 80.0, 95.0]\n'
                '\n'
                'mine20, ref20 = trimmed_mean(x20, 0.10), float(stats.trim_mean(x20, 0.10))\n'
                'mine25, ref25 = trimmed_mean(x25, 0.10), float(stats.trim_mean(x25, 0.10))\n'
                'print(f"n = 20 (k = 2): custom = {mine20:.8f}, scipy = {ref20:.8f}, untrimmed = {x20.mean():.8f}")\n'
                'print(f"n = 25 (k = 2): custom = {mine25:.8f}, scipy = {ref25:.8f}, untrimmed = {x25.mean():.8f}")\n'
                '\n'
                'assert np.isclose(mine20, ref20, rtol=1e-14, atol=1e-14)\n'
                'assert np.isclose(mine25, ref25, rtol=1e-14, atol=1e-14)\n'
                'assert abs(mine20 - 50.0) < abs(x20.mean() - 50.0) - 2.5'
            ),
            md(
                '**Engineering Takeaway:** At both $n = 20$ where $k = 2$ and $n = 25$ where '
                '$k = \\lfloor 2.5 \\rfloor = 2$, our function matches `scipy.stats.trim_mean` to '
                'within $10^{-14}$ units. Trimming 10 % from each tail removes both high spikes at '
                '$80.0$ and $95.0$ and brings the center estimate right back to the $50.0$ baseline '
                'while still averaging the middle 80 % of readings — retaining much lower random '
                'sampling wiggle (about 94 % normal efficiency) than the median alone (64 %).'
            ),
        ],
    ],
}

# ========================================================================================
# 02_solutions (02_distributions)
SOLUTIONS_00_09['02_distributions'] = {
    'title': '02 · Common Distributions and Why Averages Become Normal',
    'imports': ['from scipy import stats', 'from engstat import distributions'],
    'setup': '',
    'answers': [
        [
            md(
                '**Step-by-Step Plan:** Skewness $\\gamma_1$ measures lopsidedness by dividing the '
                'third central moment $\\mu_3$ (average cubed deviation from the mean, which is '
                'positive when a distribution has a long right tail) by the cube of the standard '
                'deviation $\\sigma^3$. When we average $n$ independent draws from the same population, '
                'the numerator $\\mu_3(\\bar X_n) = \\mu_3(X) / n^2$ shrinks with $n^2$ while the '
                'denominator $\\sigma(\\bar X_n)^3 = (\\sigma^2 / n)^{3/2}$ shrinks with $n^{3/2}$. '
                'Dividing numerator by denominator leaves a $1 / \\sqrt{n}$ factor, so for an '
                'exponential distribution, whose raw skewness is $\\gamma_1(X) = 2$, the skewness of '
                'the sample average shrinks at an exact inverse square-root rate:\n\n'
                '$$\n'
                '\\gamma_1(\\bar{X}_n) = \\frac{\\mu_3(\\bar{X}_n)}{\\sigma(\\bar{X}_n)^3}\n'
                '= \\frac{\\mu_3(X) / n^2}{(\\sigma^2 / n)^{3/2}}\n'
                '= \\frac{\\gamma_1(X)}{\\sqrt{n}} = \\frac{2}{\\sqrt{n}}.\n'
                '$$'
            ),
            code(
                '# Simulate 120 000 batch averages at each sample size n from a skewed Exp(1) distribution\n'
                'rng = np.random.default_rng(4)\n'
                'n_grid = np.array([2, 5, 10, 30, 100])\n'
                'n_mc = 120_000\n'
                'emp_skew = {}\n'
                'z_samples = {}\n'
                'for n in n_grid:\n'
                '    means = rng.exponential(1.0, size=(n_mc, int(n))).mean(axis=1)\n'
                '    emp_skew[int(n)] = float(stats.skew(means, bias=False))\n'
                '    if int(n) in (2, 5, 30):\n'
                '        z_samples[int(n)] = np.sqrt(n) * (means - 1.0)\n'
                '    print(\n'
                '        f"n = {int(n):>3}: empirical skewness = {emp_skew[int(n)]:.4f}   "\n'
                '        f"theory 2/sqrt(n) = {2.0 / np.sqrt(n):.4f}"\n'
                '    )\n'
                '\n'
                '# Fit a log-log line to verify the -1/2 power-law decay exponent\n'
                'skew_arr = np.array([emp_skew[int(n)] for n in n_grid])\n'
                'slope, _ = np.polyfit(np.log(n_grid), np.log(skew_arr), 1)\n'
                'print(f"\\nFitted log-log decay exponent: {slope:.4f} (exact = -0.5000)")\n'
                '\n'
                'for n_req in (2, 5, 30):\n'
                '    assert np.isclose(emp_skew[n_req], 2.0 / np.sqrt(n_req), rtol=0.04)\n'
                'assert abs(slope - (-0.5)) < 0.02\n'
                '\n'
                '# Plot (a) standardized average histograms approaching N(0, 1) and (b) 2/sqrt(n) decay\n'
                'fig, (ax1, ax2) = plotting.figure(1, 2)\n'
                'z_grid = np.linspace(-3.0, 4.2, 300)\n'
                'for n_plot, col in zip(\n'
                '    (2, 5, 30),\n'
                "    (plotting.COLORS['coral'], plotting.COLORS['cerulean'], plotting.COLORS['cobalt']),\n"
                '):\n'
                '    ax1.hist(\n'
                '        z_samples[n_plot],\n'
                '        bins=65,\n'
                '        range=(-3.0, 4.2),\n'
                '        density=True,\n'
                "        histtype='step',\n"
                '        lw=1.5,\n'
                '        color=col,\n'
                "        label=f'n = {n_plot}',\n"
                '    )\n'
                "ax1.plot(z_grid, stats.norm.pdf(z_grid), '--', color=plotting.COLORS['ink'], lw=1.3, label='N(0, 1)')\n"
                "ax1.set_xlabel(r'Standardized sample mean $Z_n$ (-)')\n"
                "ax1.set_ylabel('Probability density (-)')\n"
                "ax1.legend(loc='upper right')\n"
                "plotting.panel_label(ax1, '(a)', 'Convergence to Gaussian limit')\n"
                '\n'
                'n_dense = np.geomspace(1.8, 120.0, 200)\n'
                'ax2.loglog(\n'
                '    n_dense,\n'
                '    2.0 / np.sqrt(n_dense),\n'
                "    '--',\n"
                "    color=plotting.COLORS['crimson'],\n"
                "    label=r'Exact $2 n^{-1/2}$',\n"
                ')\n'
                "ax2.loglog(n_grid, skew_arr, 'o', color=plotting.COLORS['cobalt'], label='Monte Carlo')\n"
                "plotting.slope_triangle(ax2, 8.0, 0.50, slope=-0.5, width_decades=0.55, label=r'$n^{-1/2}$')\n"
                "ax2.set_yticks([0.2, 0.3, 0.4, 0.6, 1.0, 1.4], ['0.2', '0.3', '0.4', '0.6', '1.0', '1.4'])\n"
                'ax2.yaxis.set_minor_formatter(plt.NullFormatter())\n'
                "ax2.set_xlabel(r'Sample size $n$ (-)')\n"
                "ax2.set_ylabel(r'Sample-mean skewness $\\gamma_1(\\bar{X}_n)$ (-)')\n"
                "ax2.legend(loc='upper right')\n"
                "plotting.panel_label(ax2, '(b)', 'CLT skewness decay')\n"
                'plt.show()'
            ),
            md(
                '**How to Read the Figure:** Panel `(a)` overlays standardized sample-mean histograms as '
                'batch size increases from $n = 2$ to $n = 30$, showing the sharp exponential cutoff '
                'pulling progressively closer to the dashed $N(0, 1)$ bell curve. Panel `(b)` plots '
                'simulated sample-mean skewness (cobalt circles) on log-log axes directly on top of the '
                'exact $2 / \\sqrt{n}$ line (dashed crimson) with slope ${-1/2}$.\n\n'
                '**Engineering Takeaway:** Across 120 000 simulated batches, the skewness of $\\bar X_n$ at $n = 2$, $5$, and $30$ matches $2 / \\sqrt{n}$, taking values near $1.414$, $0.894$, and $0.365$ within 2 % and following a log-log slope of ${-0.50}$. Notice that at $n = 30$, residual skewness is still $0.365$: the common "having $n \\ge 30$ is enough for a bell curve" rule of thumb still leaves visible right-tail asymmetry when averaging strongly skewed engineering data such as time-to-failure or aerosol particle volume.'
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:** Akaike's Information Criterion, $\\mathrm{AIC} = 2k - 2\\ln L$, "
                'ranks competing distribution shapes by trading off goodness of fit via ${-2\\ln L}$, '
                'which drops when a curve assigns higher probability to the observed points, against '
                'model complexity via $2k$, which adds 2 penalty points per fitted parameter $k$. To '
                'tell whether '
                'candidate curve $m$ is genuinely worse than the best-scoring curve '
                '$\\mathrm{AIC}\\mathstrut_{\\min}$, we inspect the score gap '
                '$\\Delta\\mathrm{AIC}\\mathstrut_m$:\n\n'
                '$$\n'
                '\\mathrm{AIC}_m = 2k_m - 2\\ln L_m, \\qquad\n'
                '\\Delta\\mathrm{AIC}_m = \\mathrm{AIC}_m - \\mathrm{AIC}_{\\min}\n'
                '= 2(k_m - k_{\\min}) - 2\\ln\\bigl(L_m / L_{\\min}\\bigr).\n'
                '$$\n\n'
                'Any candidate within $\\Delta\\mathrm{AIC}\\mathstrut_m < 2$ fits nearly as well as '
                'the top model and cannot be reliably separated from it at sample size $n$.'
            ),
            code(
                '# Fit normal, lognormal, and Weibull curves to single Weibull(beta=2) samples at n = 20 and n = 200\n'
                "cands = ('norm', 'lognorm', 'weibull_min')\n"
                'single_fits = {}\n'
                'for n_val, seed_val in ((20, 5), (200, 15)):\n'
                '    x = stats.weibull_min.rvs(2.0, scale=10.0, size=n_val, random_state=np.random.default_rng(seed_val))\n'
                '    fits = distributions.fit_best(x, candidates=cands)\n'
                '    single_fits[n_val] = fits\n'
                "    print(f'=== Single realization: n = {n_val} (true Weibull beta = 2, eta = 10) ===')\n"
                '    print(distributions.comparison_table(fits))\n'
                '    print()\n'
                '\n'
                '# Repeat 120 trials at each sample size to count how often AIC picks the true Weibull curve\n'
                'rng_mc = np.random.default_rng(25)\n'
                'win_rates = {}\n'
                'for n_val in (20, 200):\n'
                '    wins = 0\n'
                '    for _ in range(120):\n'
                '        xs = stats.weibull_min.rvs(2.0, scale=10.0, size=n_val, random_state=rng_mc)\n'
                "        wins += distributions.fit_best(xs, candidates=cands)[0].name == 'weibull_min'\n"
                '    win_rates[n_val] = wins / 120.0\n'
                'print(f"Weibull top-AIC identification rate: n = 20 -> {win_rates[20]:.1%}, n = 200 -> {win_rates[200]:.1%}")\n'
                '\n'
                "assert single_fits[200][0].name == 'weibull_min'\n"
                'assert (single_fits[200][1].aic - single_fits[200][0].aic) > 4.0\n'
                'assert win_rates[200] > win_rates[20] + 0.20'
            ),
            md(
                '**Engineering Takeaway:** At $n = 20$, the score gap $\\Delta\\mathrm{AIC}$ between '
                'the true Weibull curve with $\\beta = 2$ and the runner-up lognormal curve is only '
                '$0.41 < 2$, and across 120 repeated experiments $\\mathrm{AIC}$ picks Weibull in just '
                '60.8 % of trials. Expanding the test to $n = 200$ opens a clear '
                '$\\Delta\\mathrm{AIC} = 16.99$ lead and identifies the true Weibull family in 100.0 % '
                'of trials. When life-test samples are small, around 20 specimens, choosing between '
                'Weibull and lognormal for tail predictions should be guided by failure physics rather '
                'than automated $\\mathrm{AIC}$ ranking alone.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** Fitting a normal bell curve by maximum likelihood chooses the '
                'center $\\hat\\mu$ and spread $\\hat\\sigma_{\\mathrm{MLE}}$ that maximize the joint '
                'probability density of the $n$ observed readings. Setting the derivatives of the '
                'log-likelihood to zero gives $\\hat\\mu = \\bar x$ and '
                '$\\hat\\sigma_{\\mathrm{MLE}}^2 = \\frac{1}{n}\\sum_{i=1}^{n}(x_i - \\bar x)^2$, which '
                'divides by $n$ rather than $n - 1$. Substituting both back into the sum of normal '
                'log-densities simplifies the squared-residual sum to ${-n / 2}$, giving $\\ln L$ and '
                '$\\mathrm{AIC}$ with $k = 2$ fitted parameters:\n\n'
                '$$\n'
                '\\hat{\\sigma}_{\\mathrm{MLE}}^2 = \\frac{1}{n}\\sum_{i=1}^{n}(x_i - \\bar{x})^2, \\qquad\n'
                '\\ln L(\\hat{\\mu}, \\hat{\\sigma}_{\\mathrm{MLE}})\n'
                '= -\\frac{n}{2}\\ln\\bigl(2\\pi \\hat{\\sigma}_{\\mathrm{MLE}}^2\\bigr) - \\frac{n}{2}, \\qquad\n'
                '\\mathrm{AIC} = 2k - 2\\ln L.\n'
                '$$'
            ),
            code(
                '# Simulate n = 40 normal observations and evaluate normal MLE formulas directly\n'
                'x = stats.norm.rvs(20.0, 3.0, size=40, random_state=np.random.default_rng(6))\n'
                'n = x.size\n'
                'k = 2  # two fitted parameters: mean mu and standard deviation sigma\n'
                'mu_hat = float(x.mean())\n'
                'sigma_mle = float(x.std(ddof=0))  # MLE variance divides by n (ddof=0)\n'
                '\n'
                '# Compare pointwise log-density sum, closed-form formula, and engstat.distributions.fit_best\n'
                'll_sum = float(np.sum(stats.norm.logpdf(x, loc=mu_hat, scale=sigma_mle)))\n'
                'll_closed = float(-0.5 * n * np.log(2.0 * np.pi * sigma_mle**2) - 0.5 * n)\n'
                'aic_hand = 2.0 * k - 2.0 * ll_closed\n'
                'bic_hand = k * np.log(n) - 2.0 * ll_closed\n'
                '\n'
                "lib = distributions.fit_best(x, candidates=('norm',))[0]\n"
                'print(f"First principles : logL = {ll_closed:.8f}, AIC = {aic_hand:.8f}, BIC = {bic_hand:.8f}")\n'
                'print(f"engstat fit_best : logL = {lib.loglik:.8f}, AIC = {lib.aic:.8f}, BIC = {lib.bic:.8f}")\n'
                '\n'
                'assert np.isclose(ll_sum, ll_closed, rtol=1e-14, atol=1e-14)\n'
                'assert np.isclose(ll_closed, lib.loglik, rtol=1e-13, atol=1e-13)\n'
                'assert np.isclose(aic_hand, lib.aic, rtol=1e-13, atol=1e-13)\n'
                'assert np.isclose(bic_hand, lib.bic, rtol=1e-13, atol=1e-13)'
            ),
            md(
                '**Engineering Takeaway:** Both summing `scipy.stats.norm.logpdf` across the 40 points '
                'and evaluating the closed-form formula match `distributions.fit_best` to $10^{-14}$ '
                'relative accuracy in $\\ln L$, $\\mathrm{AIC}$, and $\\mathrm{BIC}$. When computing '
                'likelihood-based scores by hand, always plug in the `ddof=0` spread '
                '$\\hat\\sigma_{\\mathrm{MLE}}$ rather than the unbiased sample standard deviation $s$, '
                'because the $2k$ penalty in $\\mathrm{AIC}$ is calibrated around the true peak of the '
                'log-likelihood curve.'
            ),
        ],
    ],
}

# ========================================================================================
# 03_solutions (03_confidence_and_tolerance_intervals)
SOLUTIONS_00_09['03_confidence_and_tolerance_intervals'] = {
    'title': '03 · Confidence, Prediction, and Tolerance Intervals',
    'imports': ['from scipy import stats', 'from engstat import describe'],
    'setup': '',
    'answers': [
        [
            md(
                '**Step-by-Step Plan:** The symmetric $1 - \\alpha$ Student $t$ interval adds and '
                'subtracts $t_{1-\\alpha/2, n-1} S / \\sqrt{n}$ around $\\bar X$, relying on the '
                'bell-curve property that the sample average $\\bar X$ and sample variance $S^2$ vary '
                'independently. When the population is skewed to the right (positive third central '
                'moment $\\mu_3 > 0$, as in an exponential distribution), $\\bar X$ and $S^2$ move '
                'together with covariance $\\mu_3 / n$: small batches that miss the long upper tail '
                'yield *both* a low average $\\bar X$ and an underestimated spread $S$, causing the '
                'upper confidence bound to fall below the true mean $\\mu$ much more often than the '
                'nominal $\\alpha / 2$ rate:\n\n'
                '$$\n'
                '\\mathrm{CI}_{1-\\alpha} = \\bar{X} \\pm t_{1-\\alpha/2, n-1}\\frac{S}{\\sqrt{n}}, \\qquad\n'
                '\\mathrm{Cov}(\\bar{X}, S^2) = \\frac{\\mu_3}{n} > 0 \\implies\n'
                '\\mathbb{P}\\bigl(\\mu > \\bar{X} + t_{1-\\alpha/2, n-1} S / \\sqrt{n}\\bigr) \\gg \\frac{\\alpha}{2}.\n'
                '$$'
            ),
            code(
                '# Simulate 30 000 small samples (n = 8) from both a symmetric normal and a skewed exponential population\n'
                'rng = np.random.default_rng(7)\n'
                'n = 8\n'
                'n_mc = 30_000\n'
                't_crit = float(stats.t.isf(0.025, n - 1))\n'
                '\n'
                'results = {}\n'
                'for label, draws in (\n'
                "    ('Normal N(1, 1)', rng.normal(1.0, 1.0, size=(n_mc, n))),\n"
                "    ('Exponential Exp(1)', rng.exponential(1.0, size=(n_mc, n))),\n"
                '):\n'
                '    means = draws.mean(axis=1)\n'
                '    half = t_crit * draws.std(axis=1, ddof=1) / np.sqrt(n)\n'
                '    lo, hi = means - half, means + half\n'
                '    cov = float(np.mean((lo <= 1.0) & (1.0 <= hi)))\n'
                '    miss_low = float(np.mean(1.0 < lo))   # interval landed entirely above mu = 1\n'
                '    miss_high = float(np.mean(1.0 > hi))  # interval landed entirely below mu = 1\n'
                '    results[label] = (cov, miss_low, miss_high)\n'
                '    print(\n'
                '        f"{label:<20}: coverage = {cov:.2%} | "\n'
                '        f"lower miss (mu < CI_lo) = {miss_low:.2%}, upper miss (mu > CI_hi) = {miss_high:.2%}"\n'
                '    )\n'
                '\n'
                'sample_check = draws[0]\n'
                'assert np.allclose(describe.mean_ci(sample_check), (lo[0], hi[0]), rtol=1e-13)\n'
                "assert abs(results['Normal N(1, 1)'][0] - 0.95) < 0.005\n"
                "assert results['Exponential Exp(1)'][0] < 0.905\n"
                "assert results['Exponential Exp(1)'][2] > 5.0 * results['Exponential Exp(1)'][1]"
            ),
            md(
                '**Engineering Takeaway:** On normal bell-curve data at $n = 8$, the nominal 95 % '
                'Student $t$ interval captures the true mean 95.0 % of the time with balanced 2.5 % '
                'misses on each side. On right-skewed exponential data at $n = 8$, actual coverage '
                'drops below 90 % and fails mostly on one side: in nearly 10 % of batches the entire '
                'interval falls short of $\\mu = 1$ because eight draws missed the right tail and '
                'produced a simultaneously low $\\bar x$ and narrow $s$.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** While a confidence interval brackets the single average $\\mu$, '
                'a two-sided normal tolerance interval $\\bar X \\pm k_2 S$ must be wide enough to '
                'cover at least a proportion $p = 0.99$ (99 %) of *individual parts* in the population, '
                'and it must achieve that coverage with confidence $\\gamma = 0.95$ (95 %) despite '
                'random sampling error in both $\\bar X$ and $S$. If $\\mu$ and $\\sigma$ were known '
                'exactly in the $n \\to \\infty$ limit, we would only need the normal quantile '
                '$z_{(1+p)/2} = z_{0.995} = 2.5758$. For finite $n$, Odeh and Owen\'s exact formula '
                'solves for $k_2(n, p, \\gamma) > z_{(1+p)/2}$ by integrating over the normal '
                'distribution of $Z = (\\bar X - \\mu)/\\sigma$ and requiring $S^2$, distributed via '
                '$\\chi^2_{n-1}$, to stay wide enough with overall probability $\\gamma$:\n\n'
                '$$\n'
                '\\gamma = \\int_{-\\infty}^{\\infty} \\sqrt{n}\\phi(\\sqrt{n} z)\n'
                '\\mathbb{P}\\bigl(\\chi^2_{n-1} > (n - 1) r(z)^2 / k_2^2\\bigr)\\mathrm{d}z,\n'
                '\\qquad \\lim_{n \\to \\infty} k_2(n, p, \\gamma) = z_{(1+p)/2}.\n'
                '$$'
            ),
            code(
                '# Evaluate the exact two-sided 99 %/95 % normal tolerance factor across n = 5 .. 200\n'
                'ns = np.array([5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 60, 80, 100, 150, 200])\n'
                'k2 = np.array([describe.tolerance_factor(int(n), 0.99, 0.95, sides=2) for n in ns])\n'
                'z_lim = float(stats.norm.ppf(0.995))\n'
                'for n_val, k_val in zip(ns, k2):\n'
                '    if n_val in (5, 10, 30, 100, 200):\n'
                '        print(f"n = {int(n_val):>3}: k_2 = {k_val:.4f}   excess over z_0.995 = {k_val - z_lim:.4f}")\n'
                '\n'
                '# Confirm monotone decrease toward z_0.995 = 2.5758 from above\n'
                'assert bool(np.all(np.diff(k2) < 0.0))\n'
                'assert float(k2[-1]) > z_lim\n'
                'assert float(k2[0] / z_lim) > 2.0\n'
                '\n'
                '# Plot (a) k2 approaching z_0.995 and (b) the 1/sqrt(n) decay of the small-sample penalty\n'
                'fig, (ax1, ax2) = plotting.figure(1, 2)\n'
                "ax1.plot(ns, k2, 'o-', color=plotting.COLORS['cobalt'], label='Exact 99 %/95 % factor')\n"
                'ax1.axhline(\n'
                '    z_lim,\n'
                "    ls='--',\n"
                "    color=plotting.COLORS['crimson'],\n"
                "    label=f'Known-parameter limit ({z_lim:.4f})',\n"
                ')\n'
                "ax1.set_xlabel(r'Sample size $n$ (-)')\n"
                "ax1.set_ylabel(r'Two-sided tolerance factor $k_2$ (-)')\n"
                "ax1.legend(loc='upper right')\n"
                "plotting.panel_label(ax1, '(a)', r'Monotone convergence of $k_2$')\n"
                '\n'
                'excess = k2 - z_lim\n'
                "ax2.loglog(ns, excess, 'o-', color=plotting.COLORS['indigo'], label=r'$k_2(n) - z_{0.995}$')\n"
                "plotting.slope_triangle(ax2, 20.0, 0.55, slope=-0.5, width_decades=0.60, label=r'$n^{-1/2}$')\n"
                "ax2.set_yticks([0.25, 0.4, 0.6, 1.0, 2.0, 4.0], ['0.25', '0.4', '0.6', '1.0', '2.0', '4.0'])\n"
                'ax2.yaxis.set_minor_formatter(plt.NullFormatter())\n'
                "ax2.set_xlabel(r'Sample size $n$ (-)')\n"
                "ax2.set_ylabel(r'Uncertainty penalty $k_2 - z_{0.995}$ (-)')\n"
                "ax2.legend(loc='upper right')\n"
                "plotting.panel_label(ax2, '(b)', r'Asymptotic $\\mathcal{O}(n^{-1/2})$ penalty')\n"
                'plt.show()'
            ),
            md(
                '**How to Read the Figure:** Panel `(a)` traces the steep drop of the exact two-sided '
                '99 %/95 % tolerance multiplier $k_2$ (cobalt circles) from $6.60$ at $n = 5$ down '
                'toward the dashed large-sample normal limit $z_{0.995} = 2.5758$ (crimson). Panel `(b)` '
                'plots the excess finite-sample safety margin $k_2(n) - z_{0.995}$ on log-log axes, '
                'confirming clean $n^{-1/2}$ decay across $n = 5$ to $200$.\n\n'
                '**Engineering Takeaway:** The two-sided 99 %/95 % normal tolerance multiplier drops '
                'steadily from $k_2 = 6.598$ at $n = 5$ to $3.355$ at $n = 30$ and $2.816$ at '
                '$n = 200$, approaching the large-sample floor $z_{0.995} = 2.5758$ with an uncertainty '
                'margin that shrinks like $1 / \\sqrt{n}$. Qualifying a production lot on just $n = 5$ '
                'parts forces a safety multiplier $2.56\\times$ wider than the true process spread, '
                'comparing $6.598$ against $2.576$, and puts a clear dollar value on testing larger '
                'qualification samples.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** For a one-sided lower tolerance bound $L = \\bar X - k_1 S$, '
                'which guarantees with confidence $\\gamma$ that at least a fraction $p$ of all parts '
                'exceed $L$, we require $\\bar X - k_1 S \\le \\mu - z_p\\sigma$ with probability '
                '$\\gamma$, where $\\mu - z_p\\sigma$ is the bottom $1 - p$ quantile of the normal '
                'population. Multiplying by $\\sqrt{n}$ and dividing by $S$ puts the standardized '
                'mean error plus fixed shift $z_p\\sqrt{n}$ in the numerator and $S / \\sigma$ in the '
                'denominator, forming a noncentral $t$ random variable with $\\nu = n - 1$ degrees of '
                'freedom and shift $\\delta = z_p\\sqrt{n}$. Dividing its $\\gamma$ quantile by '
                '$\\sqrt{n}$ gives $k_1$ directly:\n\n'
                '$$\n'
                '\\mathbb{P}\\left(\\frac{\\sqrt{n}(\\bar{X} - \\mu)/\\sigma + z_p\\sqrt{n}}{S / \\sigma} \\le k_1\\sqrt{n}\\right) = \\gamma\n'
                '\\implies\n'
                'k_1(n, p, \\gamma) = \\frac{t^{\\prime}_{\\gamma}(n - 1, z_p\\sqrt{n})}{\\sqrt{n}}.\n'
                '$$'
            ),
            code(
                '# Compute one-sided 99 %/95 % normal tolerance factors from noncentral t quantiles\n'
                'n_test = np.array([5, 10, 30, 100, 200])\n'
                'z_99 = float(stats.norm.ppf(0.99))\n'
                'k1_hand = np.array([stats.nct.ppf(0.95, int(n) - 1, z_99 * np.sqrt(n)) / np.sqrt(n) for n in n_test])\n'
                'k1_lib = np.array([describe.tolerance_factor(int(n), 0.99, 0.95, sides=1) for n in n_test])\n'
                '\n'
                'for n_val, kh, kl in zip(n_test, k1_hand, k1_lib):\n'
                '    print(f"n = {int(n_val):>3}: noncentral-t = {kh:.8f}   library = {kl:.8f}   |diff| = {abs(kh - kl):.2e}")\n'
                '\n'
                'assert np.allclose(k1_hand, k1_lib, rtol=1e-13, atol=1e-14)\n'
                'assert bool(np.all(np.diff(k1_hand) < 0.0))\n'
                'assert float(k1_hand[-1]) > z_99'
            ),
            md(
                '**Engineering Takeaway:** Evaluating the noncentral $t$ quantile directly matches '
                '`describe.tolerance_factor(..., sides=1)` to $10^{-15}$ across all sample sizes and '
                'converges smoothly toward the one-sided normal cutoff $z_{0.99} = 2.3263$. Because '
                'all 95 % confidence protection is focused on a single specification floor (such as '
                'minimum yield strength) rather than two boundaries at once, one-sided multipliers '
                'such as $k_1 = 3.981$ at $n = 10$ and $k_1 = 3.064$ at $n = 30$ are noticeably '
                'tighter than two-sided multipliers.'
            ),
        ],
    ],
}

# ========================================================================================
# 04_solutions (04_bootstrap)
SOLUTIONS_00_09['04_bootstrap'] = {
    'title': '04 · Bootstrap Intervals When Formulas Fall Short',
    'imports': ['from scipy import stats', 'from engstat import describe'],
    'setup': '',
    'answers': [
        [
            md(
                '**Step-by-Step Plan:** A percentile bootstrap confidence interval for the median '
                'draws thousands of resamples of size $n$ with replacement from the sample, computes '
                'the median of each resample, and takes the 2.5th and 97.5th percentiles. In large '
                'samples, '
                'the standard error of the sample median $\\tilde X_n$ equals $1 / (2\\sqrt{n} f(m))$, '
                'where $f(m)$ in the denominator measures how densely observations cluster around the '
                'true median $m$ and $\\sqrt{n}$ reflects sample size. Multiplying that standard error '
                'by $2 z_{0.975}$ for a two-sided 95 % interval cancels the factor of 2, showing that '
                'average interval width $W_n$ shrinks with $1 / \\sqrt{n}$:\n\n'
                '$$\n'
                '\\mathrm{SE}(\\tilde{X}_n) \\approx \\frac{1}{2\\sqrt{n} f(m)}, \\qquad\n'
                '\\mathbb{E}[W_n] \\approx \\frac{z_{0.975}}{\\sqrt{n} f(m)} \\implies\n'
                '\\frac{\\mathbb{E}[W_{15}]}{\\mathbb{E}[W_{60}]} \\approx \\sqrt{\\frac{60}{15}} = 2.\n'
                '$$'
            ),
            code(
                '# True median and probability density f(m) of the skewed lognormal strength distribution\n'
                'rng = np.random.default_rng(8)\n'
                'mu_ln, sd_ln = 3.0, 0.5\n'
                'true_med = float(np.exp(mu_ln))\n'
                'f_med = float(stats.lognorm.pdf(true_med, s=sd_ln, scale=np.exp(mu_ln)))\n'
                '\n'
                '# Measure average 95 % bootstrap CI width across 45 trials at each sample size n\n'
                'n_list = np.array([15, 30, 60, 120, 240])\n'
                'mean_widths = {}\n'
                'for n in n_list:\n'
                '    ws = [\n'
                "        float(np.ptp(describe.bootstrap_ci(rng.lognormal(mu_ln, sd_ln, int(n)), np.median, n_resamples=2000, method='percentile', seed=i)))\n"
                '        for i in range(45)\n'
                '    ]\n'
                '    mean_widths[int(n)] = float(np.mean(ws))\n'
                '    asymp_w = float(stats.norm.ppf(0.975) / (np.sqrt(n) * f_med))\n'
                '    print(f"n = {int(n):>3}: mean bootstrap 95 % CI width = {mean_widths[int(n)]:6.2f} MPa   asymptotic = {asymp_w:6.2f} MPa")\n'
                '\n'
                'ratio_15_60 = mean_widths[15] / mean_widths[60]\n'
                'w_arr = np.array([mean_widths[int(n)] for n in n_list])\n'
                'slope_w, _ = np.polyfit(np.log(n_list), np.log(w_arr), 1)\n'
                'print(f"\\nWidth ratio W(15)/W(60) = {ratio_15_60:.3f} (theory = 2.000); log-log slope = {slope_w:.3f}")\n'
                '\n'
                'assert 1.75 < ratio_15_60 < 2.30\n'
                'assert abs(slope_w - (-0.5)) < 0.08\n'
                '\n'
                '# Visualize (a) the tighter resampling histogram at n = 60 vs n = 15 and (b) 1/sqrt(n) width scaling\n'
                'rng_vis = np.random.default_rng(80)\n'
                's15 = rng_vis.lognormal(mu_ln, sd_ln, 15)\n'
                's60 = rng_vis.lognormal(mu_ln, sd_ln, 60)\n'
                'b15 = np.median(rng_vis.choice(s15, size=(6000, 15), replace=True), axis=1)\n'
                'b60 = np.median(rng_vis.choice(s60, size=(6000, 60), replace=True), axis=1)\n'
                '\n'
                'fig, (ax1, ax2) = plotting.figure(1, 2)\n'
                "ax1.hist(b15, bins=32, density=True, alpha=0.50, color=plotting.COLORS['coral'], label='n = 15')\n"
                "ax1.hist(b60, bins=32, density=True, alpha=0.65, color=plotting.COLORS['cobalt'], label='n = 60')\n"
                "ax1.axvline(true_med, ls='--', color=plotting.COLORS['ink'], label='True median')\n"
                "ax1.set_xlabel('Bootstrap sample median (MPa)')\n"
                "ax1.set_ylabel(r'Probability density ($\\mathrm{MPa}^{-1}$)')\n"
                "ax1.legend(loc='upper right')\n"
                "plotting.panel_label(ax1, '(a)', 'Resampling distribution of median')\n"
                '\n'
                'n_dense = np.geomspace(13.0, 260.0, 150)\n'
                'ax2.loglog(\n'
                '    n_dense,\n'
                '    stats.norm.ppf(0.975) / (np.sqrt(n_dense) * f_med),\n'
                "    '--',\n"
                "    color=plotting.COLORS['crimson'],\n"
                "    label='Asymptotic width',\n"
                ')\n'
                "ax2.loglog(n_list, w_arr, 'o', color=plotting.COLORS['cobalt'], label='Bootstrap mean width')\n"
                "plotting.slope_triangle(ax2, 30.0, 7.5, slope=-0.5, width_decades=0.50, label=r'$n^{-1/2}$')\n"
                "ax2.set_xticks([15, 30, 60, 120, 240], ['15', '30', '60', '120', '240'])\n"
                "ax2.set_yticks([3, 4, 6, 8, 10, 14], ['3', '4', '6', '8', '10', '14'])\n"
                'ax2.xaxis.set_minor_formatter(plt.NullFormatter())\n'
                'ax2.yaxis.set_minor_formatter(plt.NullFormatter())\n'
                "ax2.set_xlabel(r'Sample size $n$ (-)')\n"
                "ax2.set_ylabel('Mean 95 % CI width (MPa)')\n"
                "ax2.legend(loc='upper right')\n"
                "plotting.panel_label(ax2, '(b)', r'$\\sqrt{n}$ interval width scaling')\n"
                'plt.show()'
            ),
            md(
                '**How to Read the Figure:** Panel `(a)` compares the 6000-resample median distributions '
                'at $n = 15$ (wide coral histogram) and $n = 60$ (tall cobalt histogram) centered around '
                'the dashed true population median. Panel `(b)` plots average 95 % bootstrap interval '
                'width across $n = 15$ to $240$ on log-log axes, where the cobalt points follow the '
                'dashed crimson $1 / \\sqrt{n}$ asymptotic line.\n\n'
                '**Engineering Takeaway:** Quadrupling the sample size from $n = 15$ to $n = 60$ cuts '
                'the average 95 % bootstrap interval width for the median nearly in half, with '
                '$W_{15} / W_{60} = 1.895 \\approx 2$, following the theoretical '
                '$z_{0.975} / (\\sqrt{n} f(m))$ curve with a log-log slope of ${-0.502}$. Resampling '
                'captures how tightly data cluster around the median automatically, without requiring '
                'you to assume a parametric formula or estimate $f(m)$ separately.'
            ),
        ],
        [
            md(
                "**Step-by-Step Plan:** On a right-skewed sample, a Student $t$ interval forces equal "
                'arms above and below $\\bar x$, while a plain percentile bootstrap reads off the raw '
                "2.5th and 97.5th percentiles of the resampled means. Efron's bias-corrected and "
                'accelerated (BCa) interval shifts which bootstrap percentiles it reads '
                'using median-bias score $\\hat z_0$ and skewness acceleration $\\hat a$. To compute '
                '$\\hat a$, we form $n$ leave-one-out (*jackknife*) averages $\\hat\\theta_{(i)}$ and '
                'their centered differences $d_i = \\bar\\theta_{(\\cdot)} - \\hat\\theta_{(i)}$: the '
                'numerator sums $d_i^3$ to measure skewness and the denominator normalizes by '
                '$6(\\sum d_i^2)^{3/2}$:\n\n'
                '$$\n'
                '\\hat{a} = \\frac{\\sum_{i=1}^{n} d_i^3}{6\\left(\\sum_{i=1}^{n} d_i^2\\right)^{3/2}}, \\qquad\n'
                '\\alpha_{\\mathrm{BCa}}(\\alpha) = \\Phi\\left(\\hat{z}_0\n'
                '{}+ \\frac{\\hat{z}_0 + z_{\\alpha}}{1 - \\hat{a}(\\hat{z}_0 + z_{\\alpha})}\\right).\n'
                '$$'
            ),
            code(
                '# Compare Student t, percentile bootstrap, and BCa bootstrap 95 % CIs on a skewed lognormal batch\n'
                'x = np.random.default_rng(9).lognormal(0.0, 1.0, 25)\n'
                'xbar = float(x.mean())\n'
                't_ci = describe.mean_ci(x)\n'
                "pct_ci = describe.bootstrap_ci(x, np.mean, method='percentile', seed=0)\n"
                "bca_ci = describe.bootstrap_ci(x, np.mean, method='BCa', seed=0)\n"
                '\n'
                '# Compute the leave-one-out jackknife acceleration parameter a_hat directly\n'
                'jack = np.array([np.delete(x, i).mean() for i in range(x.size)])\n'
                'd_jack = jack.mean() - jack\n'
                'accel_a = float(np.sum(d_jack**3) / (6.0 * (np.sum(d_jack**2) ** 1.5)))\n'
                '\n'
                'print(f"Sample mean = {xbar:.4f}, jackknife acceleration a_hat = {accel_a:+.4f}")\n'
                'for name, (lo, hi) in (\n'
                "    ('Student t', t_ci),\n"
                "    ('Bootstrap percentile', pct_ci),\n"
                "    ('Bootstrap BCa', bca_ci),\n"
                '):\n'
                '    asym = (hi - xbar) / (xbar - lo)\n'
                '    print(f"{name:<22} [{lo:.4f}, {hi:.4f}]   lower = {xbar - lo:.4f}, upper = {hi - xbar:.4f}, ratio = {asym:.3f}")\n'
                '\n'
                'assert np.isclose(xbar - t_ci[0], t_ci[1] - xbar, rtol=1e-12)\n'
                'assert accel_a > 0.0\n'
                'assert (bca_ci[1] - xbar) > (pct_ci[1] - xbar) > 0.0'
            ),
            md(
                '**Engineering Takeaway:** The Student $t$ interval enforces exact symmetry around '
                '$\\bar x$, with an upper-to-lower arm ratio of $1.000$, ignoring the long upper tail. '
                'Because right-skewed draws cause the uncertainty of $\\bar X$ to grow alongside its '
                'value, the jackknife skewness score is positive, $\\hat a > 0$, which shifts the '
                'BCa upper bound higher into the right tail than the plain 97.5th '
                'percentile. Even so, when $n = 25$ and skewness is severe with $\\sigma_{\\ln} = 1$, '
                'no bootstrap can invent extreme tail values missing from the sample, so log-scale '
                'parametric intervals or larger samples remain wise checks.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** Building an analytical confidence interval for a *ratio* of '
                'two population means, $\\rho = \\mu_1 / \\mu_2$, is awkward because random noise sits '
                'in both the numerator and denominator. In a two-sample bootstrap, we draw $B$ '
                'resamples of size $n_1$ from Group 1, independently draw $B$ resamples of size $n_2$ '
                'from Group 2, divide their resample averages $\\hat\\rho_b^{\\ast} = '
                '\\bar X_b^{\\ast} / \\bar Y_b^{\\ast}$, and take the 2.5th and 97.5th percentiles. As '
                'a verification check, we compare the bootstrap standard deviation against the linear '
                'error-propagation (*delta-method*) standard error, which combines the relative '
                'standard errors of both group averages under the square root:\n\n'
                '$$\n'
                '\\hat{\\rho}_b^{\\ast} = \\frac{\\bar{X}_b^{\\ast}}{\\bar{Y}_b^{\\ast}}, \\qquad\n'
                '\\mathrm{SE}_{\\mathrm{delta}}(\\hat{\\rho}) = \\lvert\\hat{\\rho}\\rvert\n'
                '\\sqrt{\\frac{s_1^2}{n_1 \\bar{x}^2} + \\frac{s_2^2}{n_2 \\bar{y}^2}}.\n'
                '$$'
            ),
            code(
                '# Resample Group A (n1 = 20) and Group B (n2 = 25) independently 12 000 times\n'
                'rng = np.random.default_rng(10)\n'
                'a = rng.normal(52.0, 6.0, 20)\n'
                'b = rng.normal(40.0, 5.0, 25)\n'
                'n_boot = 12_000\n'
                '\n'
                'a_means = rng.choice(a, size=(n_boot, a.size), replace=True).mean(axis=1)\n'
                'b_means = rng.choice(b, size=(n_boot, b.size), replace=True).mean(axis=1)\n'
                'boot_ratios = a_means / b_means\n'
                'lo, hi = np.percentile(boot_ratios, [2.5, 97.5])\n'
                '\n'
                '# Compare bootstrap spread against first-order linear error propagation (delta method)\n'
                'ratio_hat = float(a.mean() / b.mean())\n'
                'se_delta = float(\n'
                '    abs(ratio_hat)\n'
                '    * np.sqrt((a.var(ddof=1) / (a.size * a.mean() ** 2)) + (b.var(ddof=1) / (b.size * b.mean() ** 2)))\n'
                ')\n'
                'se_boot = float(boot_ratios.std(ddof=1))\n'
                'print(f"Point ratio mu_1 / mu_2 = {ratio_hat:.4f}, 95 % bootstrap CI = [{lo:.4f}, {hi:.4f}]")\n'
                'print(f"Bootstrap SE = {se_boot:.5f} vs delta-method SE = {se_delta:.5f}")\n'
                '\n'
                'assert float(lo) < ratio_hat < float(hi)\n'
                'assert np.isclose(se_boot, se_delta, rtol=0.04)'
            ),
            md(
                '**Engineering Takeaway:** Resampling each group separately preserves their distinct '
                'sample sizes $n_1 = 20$ and $n_2 = 25$ along with their group spreads while naturally '
                'capturing the mild right skew produced by random wiggle in the denominator '
                '$\\bar Y_b^{\\ast}$. Because the denominator mean near $40$ sits many standard '
                'errors above zero, the bootstrap standard error matches the delta-method formula '
                'within a few percent without needing manual calculus derivatives.'
            ),
        ],
    ],
}

# ========================================================================================
# 05_solutions (05_hypothesis_tests)
SOLUTIONS_00_09['05_hypothesis_tests'] = {
    'title': '05 · Comparing Groups with Hypothesis Tests',
    'imports': ['from scipy import stats', 'from engstat import datasets', 'from engstat import hypothesis as ht'],
    'setup': (
        '# Load NIST silver atomic-weight measurements from two mass spectrometers (24 runs each)\n'
        'ag = np.loadtxt(datasets.path("AtmWtAg.dat"), skiprows=60)\n'
        'inst1, inst2 = ag[ag[:, 0] == 1, 1], ag[ag[:, 0] == 2, 1]'
    ),
    'answers': [
        [
            md(
                "**Step-by-Step Plan:** Welch's two-sample $t$ test compares two group averages "
                'without assuming equal group spreads: the numerator $\\bar X_1 - \\bar X_2$ measures '
                'the observed difference between batch averages, and the denominator '
                '$\\sqrt{S_1^2 / n_1 + S_2^2 / n_2}$ measures combined random sampling noise. When '
                'both groups truly share the same mean under $H_0 \\colon \\Delta = 0$, the $p$ value '
                'follows a flat $\\mathrm{Uniform}(0, 1)$ distribution, so $p < \\alpha$ occurs with '
                'probability $\\alpha = 0.05$. When a real shift $\\Delta$ exists under $H_1$, the true '
                'signal-to-noise shift $\\delta$ grows with $\\sqrt{n}$ and concentrates $p$ values '
                'near zero:\n\n'
                '$$\n'
                'T_{\\mathrm{Welch}} = \\frac{\\bar{X}_1 - \\bar{X}_2}{\\sqrt{S_1^2/n_1 + S_2^2/n_2}}, \\qquad\n'
                '\\delta = \\frac{\\Delta}{\\sigma}\\sqrt{\\frac{n}{2}} \\quad (n_1 = n_2 = n).\n'
                '$$'
            ),
            code(
                '# Run 10 000 simulated Welch t tests (n = 20 per group) under H0 (Delta = 0) and H1 (Delta = 0.5 sigma)\n'
                'rng = np.random.default_rng(11)\n'
                'n_trials, n_grp = 10_000, 20\n'
                'p_h0 = stats.ttest_ind(\n'
                '    rng.normal(0.0, 1.0, (n_trials, n_grp)),\n'
                '    rng.normal(0.0, 1.0, (n_trials, n_grp)),\n'
                '    equal_var=False,\n'
                '    axis=1,\n'
                ').pvalue\n'
                'p_h1 = stats.ttest_ind(\n'
                '    rng.normal(0.0, 1.0, (n_trials, n_grp)),\n'
                '    rng.normal(0.5, 1.0, (n_trials, n_grp)),\n'
                '    equal_var=False,\n'
                '    axis=1,\n'
                ').pvalue\n'
                '\n'
                '# Measure empirical false-alarm rate under H0 and detection power under H1 at alpha = 0.05\n'
                'type1 = float(np.mean(p_h0 < 0.05))\n'
                'power_emp = float(np.mean(p_h1 < 0.05))\n'
                'power_exact = ht.power_t(n_grp, 0.5, 1.0, alpha=0.05)\n'
                'print(f"H0 (Delta = 0.0 sigma): empirical Type-I error = {type1:.4f} (nominal = 0.0500)")\n'
                'print(f"H1 (Delta = 0.5 sigma): empirical power        = {power_emp:.4f} (analytical = {power_exact:.4f})")\n'
                '\n'
                'assert abs(type1 - 0.05) < 0.008\n'
                'assert abs(power_emp - power_exact) < 0.02\n'
                '\n'
                '# Plot p-value histograms under H0 (flat Uniform(0, 1)) and H1 (piled near p = 0)\n'
                'fig, (ax1, ax2) = plotting.figure(1, 2, sharey=True)\n'
                'for ax, pv, col, lbl, title_str in (\n'
                "    (ax1, p_h0, plotting.COLORS['cobalt'], '(a)', rf'$H_0$ ($\\Delta = 0$): {100.0 * type1:.1f} % < 0.05'),\n"
                "    (ax2, p_h1, plotting.COLORS['coral'], '(b)', rf'$H_1$ ($\\Delta = 0.5\\sigma$): {100.0 * power_emp:.1f} % < 0.05'),\n"
                '):\n'
                "    ax.hist(pv, bins=20, range=(0.0, 1.0), density=True, color=col, alpha=0.80, edgecolor='white', lw=0.6)\n"
                "    ax.axhline(1.0, ls='--', lw=1.1, color=plotting.COLORS['ink'], label='Uniform(0, 1)')\n"
                "    ax.axvline(0.05, ls=':', lw=1.2, color=plotting.COLORS['crimson'], label=r'$\\alpha = 0.05$')\n"
                "    ax.set_xlabel(r'Welch two-sided $p$ value (-)')\n"
                '    plotting.panel_label(ax, lbl, title_str)\n'
                "ax1.set_ylabel('Probability density (-)')\n"
                "ax1.legend(loc='upper right')\n"
                'plt.show()'
            ),
            md(
                '**How to Read the Figure:** Panel `(a)` shows the Welch $p$ value histogram across '
                '10 000 null experiments with $\\Delta = 0$, tracking the dashed $\\mathrm{Uniform}(0, 1)$ '
                'height of $1.0$ so roughly 5 % of runs land left of the dotted crimson $\\alpha = 0.05$ '
                'cutoff. Panel `(b)` shows how a real $\\Delta = 0.5\\sigma$ shift piles $p$ values '
                'toward zero (coral bars), though a large tail still spills right of $0.05$ at $n = 20$.\n\n'
                '**Engineering Takeaway:** When the two populations have identical means with '
                '$\\Delta = 0$, the $p$ value histogram is completely flat across $[0, 1]$ and '
                'triggers a false alarm where $p < 0.05$ in right around 5.0 % of experiments. When the '
                'populations differ by $\\Delta = 0.5\\sigma$ with $n = 20$ parts per group, $p$ '
                'values pile up toward zero yet only about 34 % cross $0.05$ — confirming that '
                'comparing two 20-part batches misses a real half-sigma shift nearly two-thirds of the '
                'time.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** While a standard $t$ test checks for *any* non-zero offset, '
                'Two One-Sided Tests (TOST) reverses the burden of proof to show that two '
                'instruments agree *within* an engineering tolerance $\\pm\\Delta_{\\mathrm{eq}}$, '
                'testing $H_0 \\colon \\lvert\\mu_1 - \\mu_2\\rvert \\ge \\Delta_{\\mathrm{eq}}$ versus '
                '$H_1 \\colon {-\\Delta_{\\mathrm{eq}}} < \\mu_1 - \\mu_2 < +\\Delta_{\\mathrm{eq}}$. '
                'In $T_{\\mathrm{low}}$, the numerator measures how far $(\\bar x_1 - \\bar x_2)$ '
                'sits above the lower limit ${-\\Delta_{\\mathrm{eq}}}$; in $T_{\\mathrm{high}}$, it '
                'measures how far $(\\bar x_1 - \\bar x_2)$ sits below $+\\Delta_{\\mathrm{eq}}$; and '
                'both divide by the Welch standard error:\n\n'
                '$$\n'
                'T_{\\mathrm{low}} = \\frac{(\\bar{x}_1 - \\bar{x}_2) + \\Delta_{\\mathrm{eq}}}\n'
                '{\\mathrm{SE}_{\\mathrm{Welch}}}, \\qquad\n'
                'T_{\\mathrm{high}} = \\frac{\\Delta_{\\mathrm{eq}} - (\\bar{x}_1 - \\bar{x}_2)}\n'
                '{\\mathrm{SE}_{\\mathrm{Welch}}}, \\qquad\n'
                'p_{\\mathrm{TOST}} = \\max(p_{\\mathrm{low}}, p_{\\mathrm{high}}).\n'
                '$$'
            ),
            code(
                '# Set practical equivalence tolerance to +/- 0.5 parts per million of mean atomic weight\n'
                'mean_ag = float(np.mean(np.r_[inst1, inst2]))\n'
                'margin = 0.5e-6 * mean_ag\n'
                'r_diff = ht.t_test_2samp(inst1, inst2)\n'
                'r_tost = ht.tost(inst1, inst2, low=-margin, high=margin, conf=0.95)\n'
                '\n'
                '# Express observed offset and 90 % TOST confidence interval in ppm\n'
                'diff_ppm = 1e6 * r_diff.estimate / mean_ag\n'
                'ci90_ppm = (1e6 * r_tost.ci[0] / mean_ag, 1e6 * r_tost.ci[1] / mean_ag)\n'
                'print(f"Instrument difference : {r_diff.estimate:+.3e} g/mol ({diff_ppm:+.3f} ppm)")\n'
                'print(f"Equivalence margin    : +/-{margin:.3e} g/mol (+/-0.500 ppm)")\n'
                'print(f"90 % Welch TOST CI    : [{ci90_ppm[0]:+.3f}, {ci90_ppm[1]:+.3f}] ppm")\n'
                'print(r_diff.conclusion())\n'
                'print(r_tost.conclusion())\n'
                '\n'
                '# Both p < 0.01 (real non-zero offset) and p_TOST < 1e-7 (well inside +/- 0.5 ppm) hold at once\n'
                'assert r_diff.p_value < 0.01\n'
                'assert r_tost.p_value < 1e-7\n'
                'assert r_tost.ci[0] > -margin\n'
                'assert r_tost.ci[1] < margin'
            ),
            md(
                '**Engineering Takeaway:** Mass spectrometers 1 and 2 differ by $+1.741 \\times '
                '10^{-5}$ g/mol, or $+0.161$ ppm, which Welch\'s $t$ test flags as statistically '
                'detectable with $p = 2.49 \\times 10^{-4}$ because $n = 24$ ultra-precise replicates '
                'make the standard error tiny. At the same time, TOST proves practical '
                'equivalence with $p_{\\mathrm{TOST}} = 6.70 \\times 10^{-11}$ because the entire 90 % '
                'confidence interval, from $+0.093$ to $+0.229$ ppm, sits comfortably inside '
                '$\\pm 0.500$ ppm. Statistical significance tells an engineer an offset is real; '
                'equivalence testing tells you it is small enough for interchangeable service.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** A permutation test compares two groups without assuming '
                'bell-curve errors: if both spectrometers drew from the exact same measurement '
                'distribution under $H_0$, then every way of assigning 24 "Instrument 1" and 24 '
                '"Instrument 2" labels across the 48 readings would be equally likely. After '
                'subtracting the overall median via $u_k = x_k - \\mathrm{median}(x)$ so shared leading '
                'digits do not cause rounding loss, we shuffle the labels $B = 10^{4}$ times and '
                'compute each shuffled mean gap $\\Delta_b^{\\ast}$. In $\\hat p_{\\mathrm{perm}}$, '
                'the numerator counts shuffles at least as extreme as the observed gap '
                '$\\Delta_{\\mathrm{obs}}$ (plus 1 for the observed split itself), divided by $B + 1$ '
                'total splits:\n\n'
                '$$\n'
                '\\Delta_b^{\\ast} = \\lvert\\bar{u}_{1,b}^{\\ast} - \\bar{u}_{2,b}^{\\ast}\\rvert, \\qquad\n'
                '\\hat{p}_{\\mathrm{perm}} = \\frac{1 + \\sum_{b=1}^{B}\n'
                '\\mathbb{I}(\\Delta_b^{\\ast} \\ge \\Delta_{\\mathrm{obs}})}{B + 1}.\n'
                '$$'
            ),
            code(
                '# Pool and median-center all 48 readings before shuffling instrument labels\n'
                'rng = np.random.default_rng(12)\n'
                'pooled = np.r_[inst1, inst2]\n'
                'shifted = pooled - np.median(pooled)\n'
                'n1 = inst1.size\n'
                'obs_diff = abs(float(shifted[:n1].mean() - shifted[n1:].mean()))\n'
                '\n'
                '# Count how many of 10 000 random 24-vs-24 splits match or exceed the observed mean gap\n'
                'n_perm = 10_000\n'
                'exceed = 0\n'
                'for _ in range(n_perm):\n'
                '    perm = rng.permutation(shifted)\n'
                '    exceed += abs(float(perm[:n1].mean() - perm[n1:].mean())) >= obs_diff\n'
                '\n'
                'p_perm = (exceed + 1) / (n_perm + 1)\n'
                'p_welch = ht.t_test_2samp(inst1, inst2).p_value\n'
                'print(f"Permutation p value (10 000 shuffles) : {p_perm:.5f}")\n'
                'print(f"Welch two-sample t test p value       : {p_welch:.5f}")\n'
                '\n'
                'assert p_perm < 0.005\n'
                'assert abs(p_perm - p_welch) < 0.002'
            ),
            md(
                '**Engineering Takeaway:** Across 10 000 random label shuffles, the '
                'distribution-free permutation test gives $\\hat p_{\\mathrm{perm}} = 5.0 \\times '
                '10^{-4}$, matching Welch\'s $t$ test at $p = 2.5 \\times 10^{-4}$ closely without '
                'relying on normality assumptions. Using $(c + 1)/(B + 1)$ includes the actual '
                'experiment among the tested splits so a finite simulation never reports an '
                'overconfident zero $p$ value.'
            ),
        ],
    ],
}

# ========================================================================================
# 06_solutions (06_power_and_equivalence)
SOLUTIONS_00_09['06_power_and_equivalence'] = {
    'title': '06 · Sample Size, Power, and Proving Equivalence',
    'imports': ['from scipy import stats, optimize', 'from engstat import hypothesis as ht'],
    'setup': '',
    'answers': [
        [
            md(
                '**Step-by-Step Plan:** Statistical power, $1 - \\beta$, is the probability that an '
                'experiment will detect a true shift $\\Delta$ when one exists. For a balanced '
                'two-sample $t$ test with $n$ readings per group and $\\nu = 2n - 2$ degrees of '
                'freedom, a true standardized shift $d = \\Delta / \\sigma$ moves the test statistic '
                'onto a noncentral $t_{\\nu}^{\\prime}(\\delta)$ curve whose signal-to-noise parameter '
                '$\\delta = d\\sqrt{n / 2}$ climbs with $\\sqrt{n}$. Power sums the probabilities of '
                'crossing either $+t_{1-\\alpha/2, \\nu}$ or ${-t_{1-\\alpha/2, \\nu}}$, and '
                '`sample_size_t` finds the smallest integer $n^{\\ast}$ reaching at least 90 % '
                'detection:\n\n'
                '$$\n'
                '\\delta = \\frac{\\Delta}{\\sigma}\\sqrt{\\frac{n}{2}}, \\qquad\n'
                '1 - \\beta(n) = 1 - F_{t^{\\prime}_{\\nu}(\\delta)}(t_{1-\\alpha/2, \\nu})\n'
                '{}+ F_{t^{\\prime}_{\\nu}(\\delta)}(-t_{1-\\alpha/2, \\nu}), \\qquad\n'
                'n^{\\ast} = \\min\\{n \\in \\mathbb{Z}_{\\ge 2} \\colon 1 - \\beta(n) \\ge 0.90\\}.\n'
                '$$'
            ),
            code(
                '# Solve for the minimum per-group sample size n* giving >= 90 % power for Delta = 0.5 sigma\n'
                'n_req = ht.sample_size_t(delta=0.5, sd=1.0, power=0.90, alpha=0.05)\n'
                'pw_prev = ht.power_t(n_req - 1, 0.5, 1.0, alpha=0.05)\n'
                'pw_exact = ht.power_t(n_req, 0.5, 1.0, alpha=0.05)\n'
                '\n'
                '# Verify empirical detection rate across 25 000 simulated two-sample t tests at n = n*\n'
                'rng = np.random.default_rng(13)\n'
                'n_mc = 25_000\n'
                'p_vals = stats.ttest_ind(\n'
                '    rng.normal(0.0, 1.0, (n_mc, n_req)),\n'
                '    rng.normal(0.5, 1.0, (n_mc, n_req)),\n'
                '    equal_var=True,\n'
                '    axis=1,\n'
                ').pvalue\n'
                'pw_mc = float(np.mean(p_vals < 0.05))\n'
                'print(f"Required per-group sample size n* = {n_req} (power at n*-1 = {pw_prev:.4f}, at n* = {pw_exact:.4f})")\n'
                'print(f"Monte Carlo empirical power ({n_mc} trials) = {pw_mc:.4f}")\n'
                '\n'
                'assert pw_prev < 0.90 <= pw_exact\n'
                'assert abs(pw_mc - pw_exact) < 0.008'
            ),
            md(
                '**Engineering Takeaway:** Catching a moderate $0.5\\sigma$ shift 90 % of the time at '
                '$\\alpha = 0.05$ requires $n^{\\ast} = 86$ parts per group (172 measurements total), '
                'and 25 000 simulated experiments reproduce that 90 % detection rate within '
                '$\\pm 0.004$. Because required sample size scales roughly with $(\\sigma / \\Delta)^2$ '
                '— cutting the target shift in half quadruples the number of parts needed — sizing a '
                'validation run before testing prevents costly underpowered experiments.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** When sample size is already fixed at $n = 5$ readings per '
                'silicon probe with repeatability $\\hat\\sigma = 0.104$ $\\Omega\\cdot\\mathrm{cm}$ '
                'and $\\nu = 2n - 2 = 8$ degrees of freedom, we ask the reverse question: how large '
                'must '
                'a true offset $\\Delta$ between two probes be before an $\\alpha = 0.05$ test has an '
                '80 % chance of catching it? Because power rises smoothly from $0.05$ at $\\Delta = 0$ '
                'toward $1.00$ at large $\\Delta$, we solve for the unique root $\\Delta_{0.80} > 0$ '
                'where exact power equals $0.80$:\n\n'
                '$$\n'
                'g(\\Delta) = \\mathrm{Power}_t(n = 5, \\Delta, \\hat{\\sigma} = 0.104, \\alpha = 0.05) - 0.80 = 0.\n'
                '$$'
            ),
            code(
                "# Use Brent's root finder to invert power_t = 0.80 for n = 5 and sd = 0.104 ohm*cm\n"
                'sd_probe, n_probe = 0.104, 5\n'
                'delta_80 = float(\n'
                '    optimize.brentq(lambda d: ht.power_t(n_probe, d, sd_probe, alpha=0.05) - 0.80, 1e-4, 1.0)\n'
                ')\n'
                'print(\n'
                '    f"Minimum detectable pairwise difference (80 % power, alpha = 0.05): "\n'
                '    f"{delta_80:.4f} ohm*cm ({delta_80 / sd_probe:.2f} sigma)"\n'
                ')\n'
                '\n'
                'assert np.isclose(ht.power_t(n_probe, delta_80, sd_probe, alpha=0.05), 0.80, atol=1e-11)\n'
                'assert 1.95 < (delta_80 / sd_probe) < 2.15'
            ),
            md(
                '**Engineering Takeaway:** With only $n = 5$ readings per silicon probe, a pairwise '
                '$t$ test reaches 80 % detection power only when true probe bias reaches '
                '$\\Delta_{0.80} = 0.2105$ $\\Omega\\cdot\\mathrm{cm}$, or $2.02\\hat\\sigma$. Thus, '
                'seeing $p > 0.05$ on `SiRstv.dat` rules out large probe biases above $0.21$ '
                '$\\Omega\\cdot\\mathrm{cm}$, but smaller offsets could easily go unnoticed without '
                'more replicates and an explicit equivalence margin.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** Across standardized shifts $d = \\Delta / \\sigma \\in '
                '[0, 1.5]$ with $n = 15$ readings per group, we simulate $M = 10^{4}$ two-sample '
                'Welch $t$ tests at each grid point and compute the fraction of runs that reject $H_0$ '
                'with $p_{\\mathrm{Welch}} < 0.05$. Because each run is a yes/no detection trial with '
                'true detection probability $P(d)$, the simulated power estimate '
                '$\\widehat{\\mathrm{Power}}\\mathstrut_{\\mathrm{MC}}(d)$ has a binomial sampling '
                'standard error whose numerator is $\\sqrt{P(d)(1 - P(d))}$ and whose denominator '
                'shrinks with $\\sqrt{M}$:\n\n'
                '$$\n'
                '\\widehat{\\mathrm{Power}}_{\\mathrm{MC}}(d) = \\frac{1}{M}\\sum_{m=1}^{M}\n'
                '\\mathbb{I}\\bigl(p_{\\mathrm{Welch}, m}(d) < \\alpha\\bigr), \\qquad\n'
                '\\mathrm{SE}_{\\mathrm{MC}}(d) = \\sqrt{\\frac{P(d)\\bigl(1 - P(d)\\bigr)}{M}}.\n'
                '$$'
            ),
            code(
                '# Compare 10 000-trial Welch t-test detection rates against analytical power_t across [0, 1.5]\n'
                'rng = np.random.default_rng(14)\n'
                'n_grp, n_mc = 15, 10_000\n'
                'd_mc = np.linspace(0.0, 1.5, 13)\n'
                'mc_power = np.empty_like(d_mc)\n'
                'exact_power = np.array([ht.power_t(n_grp, float(d), 1.0) if d > 0 else 0.05 for d in d_mc])\n'
                '\n'
                'for idx, d in enumerate(d_mc):\n'
                '    x1 = rng.normal(0.0, 1.0, (n_mc, n_grp))\n'
                '    x2 = rng.normal(float(d), 1.0, (n_mc, n_grp))\n'
                '    pv = stats.ttest_ind(x1, x2, equal_var=False, axis=1).pvalue\n'
                '    mc_power[idx] = float(np.mean(pv < 0.05))\n'
                '\n'
                'for d_val, p_sim, p_th in zip(d_mc[::3], mc_power[::3], exact_power[::3]):\n'
                '    print(f"Delta/sigma = {d_val:4.2f}: Welch MC = {p_sim:.4f}, power_t = {p_th:.4f}, diff = {p_sim - p_th:+.4f}")\n'
                'max_err = float(np.max(np.abs(mc_power - exact_power)))\n'
                'print(f"\\nMax |MC - analytical| across [0, 1.5]: {max_err:.4f}")\n'
                '\n'
                'assert abs(mc_power[0] - 0.05) < 0.008\n'
                'assert max_err < 0.015\n'
                '\n'
                '# Plot (a) exact power curves with Welch MC points and (b) MC-minus-exact residuals inside 95 % band\n'
                'fig, (ax1, ax2) = plotting.figure(1, 2)\n'
                'd_fine = np.linspace(0.0, 1.5, 151)\n'
                'for n_curve, col in zip(\n'
                '    (10, 15, 30),\n'
                "    (plotting.COLORS['cerulean'], plotting.COLORS['cobalt'], plotting.COLORS['indigo']),\n"
                '):\n'
                '    pw_c = [ht.power_t(n_curve, float(d), 1.0) if d > 0 else 0.05 for d in d_fine]\n'
                "    ax1.plot(d_fine, pw_c, '-', color=col, label=f'Exact (n = {n_curve})')\n"
                "ax1.plot(d_mc, mc_power, 'o', color=plotting.COLORS['crimson'], ms=4.5, label='Welch MC (n = 15)')\n"
                "ax1.axhline(0.80, ls='--', lw=1.0, color=plotting.COLORS['muted'])\n"
                "ax1.set_xlabel(r'Standardized shift $\\Delta / \\sigma$ (-)')\n"
                "ax1.set_ylabel(r'Statistical power $1 - \\beta$ (-)')\n"
                "ax1.legend(loc='lower right')\n"
                "plotting.panel_label(ax1, '(a)', 'Two-sample t power curves')\n"
                '\n'
                'se_band = 1.96 * np.sqrt(exact_power * (1.0 - exact_power) / n_mc)\n'
                'ax2.fill_between(\n'
                '    d_mc,\n'
                '    -se_band,\n'
                '    se_band,\n'
                "    color=plotting.COLORS['sky'],\n"
                '    alpha=0.45,\n'
                "    label='95 % MC band',\n"
                ')\n'
                "ax2.axhline(0.0, ls='--', lw=1.0, color=plotting.COLORS['ink'])\n"
                "ax2.plot(d_mc, mc_power - exact_power, 'o-', color=plotting.COLORS['crimson'], label='MC - exact')\n"
                "ax2.set_xlabel(r'Standardized shift $\\Delta / \\sigma$ (-)')\n"
                "ax2.set_ylabel('Power discrepancy (-)')\n"
                "ax2.legend(loc='upper right')\n"
                "plotting.panel_label(ax2, '(b)', 'Welch MC verification residual')\n"
                'plt.show()'
            ),
            md(
                '**How to Read the Figure:** Panel `(a)` plots analytical two-sample $t$ power curves '
                'as per-group size grows, with 10 000-trial Welch Monte Carlo estimates at $n = 15$ '
                '(crimson circles) lying directly on the exact curve across the dashed 80 % power '
                'target. Panel `(b)` zooms into the difference between simulated Welch power and exact '
                'noncentral $t$ power, confirming every point stays inside the shaded 95 % binomial '
                'Monte Carlo noise band.\n\n'
                '**Engineering Takeaway:** Across all 13 shift levels from $0$ to $1.5\\sigma$, '
                'simulated Welch $t$ detection power stays right inside the $\\pm 1.96 '
                '\\mathrm{SE}\\mathstrut_{\\mathrm{MC}}$ simulation band around `hypothesis.power_t`, '
                'with a maximum difference under $0.015$. Even when both groups have equal '
                'spreads and equal sample sizes, Welch\'s $t$ test gives up essentially zero detection '
                'power compared with the pooled Student $t$ test while safeguarding you whenever '
                'group spreads differ.'
            ),
        ],
    ],
}

# ========================================================================================
# 07_solutions (07_linear_regression)
SOLUTIONS_00_09['07_linear_regression'] = {
    'title': '07 · Fitting Lines and Checking Regression Diagnostics',
    'imports': ['from engstat import datasets', 'from engstat import regression as rg'],
    'setup': (
        '# Load NIST Norris ozone calibration dataset (36 reference vs monitor pairs)\n'
        'nd = np.loadtxt(datasets.path("Norris.dat"), skiprows=60)\n'
        'y_mon, x_ref = nd[:, 0], nd[:, 1]'
    ),
    'answers': [
        [
            md(
                '**Step-by-Step Plan:** In straight-line regression $y_i = \\beta_0 + \\beta_1 x_i + '
                '\\varepsilon_i$ with $p = 2$ fitted parameters, two diagnostics flag points that pull '
                'strongly on the fitted line. *Leverage* $h_i$ combines baseline weight $1 / n$ with '
                'squared horizontal distance $(x_i - \\bar x)^2$ divided by total $x$ spread '
                '$S_{xx} = \\sum (x_j - \\bar x)^2$, measuring how far point $i$ sits toward either '
                'end of the $x$ axis. Dividing the vertical residual $e_i = y_i - \\hat y_i$ by its '
                'expected spread $s\\sqrt{1 - h_i}$ gives the standardized residual $r_i$, and '
                "*Cook's distance* $D_i$ multiplies $r_i^2 / p$ by $h_i / (1 - h_i)$ to measure how "
                'far the fitted line shifts if point $i$ is removed:\n\n'
                '$$\n'
                'h_i = \\frac{1}{n} + \\frac{(x_i - \\bar{x})^2}{S_{xx}}, \\qquad\n'
                'r_i = \\frac{e_i}{s\\sqrt{1 - h_i}}, \\qquad\n'
                'D_i = \\frac{r_i^2}{p}\\frac{h_i}{1 - h_i}.\n'
                '$$'
            ),
            code(
                "# Fit the ozone calibration line, locate the highest Cook's D point, and refit without it\n"
                'fit = rg.linear(x_ref, y_mon)\n'
                'lev, cook = fit.leverage, fit.cooks_distance\n'
                'i_max = int(np.argmax(cook))\n'
                'keep = np.arange(x_ref.size) != i_max\n'
                'refit = rg.linear(x_ref[keep], y_mon[keep])\n'
                '\n'
                'slope_shift = float(fit.coef[1] - refit.coef[1])\n'
                'shift_se = abs(slope_shift) / float(fit.se[1])\n'
                'print(f"Max leverage h_max = {lev.max():.4f} (mean p/n = {lev.mean():.4f}, sum = {lev.sum():.6f})")\n'
                'print(f"Max Cook\'s D       = {cook[i_max]:.4f} at index {i_max} (x = {x_ref[i_max]:.1f} ppb, 4/n = {4.0 / x_ref.size:.4f})")\n'
                'print(f"Full slope         = {fit.coef[1]:.7f} +/- {fit.se[1]:.7f}")\n'
                'print(f"Omit-max-D slope   = {refit.coef[1]:.7f} (shift = {slope_shift:+.2e}, {shift_se:.2f} SE)")\n'
                '\n'
                'assert np.isclose(lev.sum(), 2.0, rtol=1e-13)\n'
                'assert float(cook[i_max]) > 4.0 / x_ref.size\n'
                'assert 0.5 < shift_se < 1.2\n'
                '\n'
                "# Plot (a) parabolic leverage h_i across x and (b) Cook's influence D_i vs 4/n watch line\n"
                'fig, (ax1, ax2) = plotting.figure(1, 2)\n'
                'order = np.argsort(x_ref)\n'
                "ax1.plot(x_ref[order], lev[order], 'o-', color=plotting.COLORS['cobalt'], ms=4.2, label=r'Leverage $h_i$')\n"
                "ax1.axhline(2.0 / x_ref.size, ls='--', color=plotting.COLORS['muted'], label=r'Mean $p/n$')\n"
                "ax1.set_xlabel('Reference ozone concentration (ppb)')\n"
                "ax1.set_ylabel(r'Hat leverage $h_i$ (-)')\n"
                "ax1.legend(loc='upper center')\n"
                "plotting.panel_label(ax1, '(a)', 'Quadratic leverage profile')\n"
                '\n'
                "ax2.vlines(x_ref, 0.0, cook, color=plotting.COLORS['cerulean'], lw=1.2)\n"
                "ax2.plot(x_ref, cook, 'o', color=plotting.COLORS['cobalt'], ms=4.0)\n"
                "ax2.plot(x_ref[i_max], cook[i_max], 'o', color=plotting.COLORS['crimson'], ms=6.0, label=f'Max D ({x_ref[i_max]:.1f} ppb)')\n"
                "ax2.axhline(4.0 / x_ref.size, ls='--', color=plotting.COLORS['crimson'], label=r'Threshold $4/n$')\n"
                "ax2.set_xlabel('Reference ozone concentration (ppb)')\n"
                'ax2.set_ylabel(r"Cook\'s distance $D_i$ (-)")\n'
                "ax2.legend(loc='upper left')\n"
                "plotting.panel_label(ax2, '(b)', 'Observation influence on fit')\n"
                'plt.show()'
            ),
            md(
                '**How to Read the Figure:** Panel `(a)` shows hat-matrix leverage $h_i$ forming a '
                'symmetric U-shaped parabola around the average ozone concentration (crossing the '
                'dashed mean leverage $p / n = 2 / 36$ line) and peaking at the highest standard near '
                '$1000$ ppb. Panel `(b)` plots Cook\'s influence $D_i$ for each calibration run, '
                'flagging that top-of-range standard (crimson circle) well above the dashed $4 / n$ '
                'watch threshold.\n\n'
                '**Engineering Takeaway:** Leverage $h_i$ traces a clean parabola centered at '
                '$\\bar x$ (summing to $p = 2$ across all 36 standards) and peaks at '
                '$h_{\\max} = 0.1071$ at the highest concentration point. That top-of-range standard '
                'at $999.0$ ppb also carries the largest influence score, $D_{\\max} = 0.4748$ — more '
                'than four times the $4/n = 0.1111$ screening line — and dropping that single point '
                'moves the calibration slope by $0.84$ standard errors. Endpoint standards exert the '
                'longest lever arm on a calibration slope, which is why good metrology protocols '
                'replicate standards at both ends of the operating range.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** When predictors in a multiple regression move closely together '
                '(*collinearity*), the fit cannot cleanly separate which input drives $y$. The '
                '*Variance Inflation Factor*, $\\mathrm{VIF}\\mathstrut_j$, measures this overlap by '
                'fitting predictor $X_j$ from all the other predictors to obtain $R_j^2$: when '
                '$R_j^2$ approaches 1, the denominator $1 - R_j^2$ approaches zero and '
                '$\\mathrm{VIF}\\mathstrut_j$ blows up, multiplying the variance of slope '
                '$\\hat\\beta_j$ relative to an independent predictor of the same spread $s_{X_j}$:\n\n'
                '$$\n'
                '\\mathrm{VIF}_j = \\frac{1}{1 - R_j^2}, \\qquad\n'
                '\\mathrm{Var}(\\hat{\\beta}_j) = \\frac{\\sigma^2}{(n - 1) s_{X_j}^2}\\mathrm{VIF}_j.\n'
                '$$'
            ),
            code(
                '# Fit the full 6-predictor Longley model and identify the predictor with highest VIF\n'
                "d = datasets.load('longley')\n"
                "names = ['GNPDEFL', 'GNP', 'UNEMP', 'ARMED', 'POP', 'YEAR']\n"
                "full = rg.ols(np.column_stack([d[n] for n in names]), d['TOTEMP'], names)\n"
                'vif_full = full.vif()\n'
                'worst = max(vif_full, key=vif_full.get)\n'
                '\n'
                '# Drop the most collinear predictor, refit, and compare every remaining slope standard error\n'
                'kept = [n for n in names if n != worst]\n'
                "reduced = rg.ols(np.column_stack([d[n] for n in kept]), d['TOTEMP'], kept)\n"
                'vif_red = reduced.vif()\n'
                '\n'
                'print(f"Removed highest-VIF predictor: {worst} (VIF = {vif_full[worst]:.1f})")\n'
                'se_ratios = {}\n'
                'for nm in kept:\n'
                '    se_f = float(full.se[names.index(nm) + 1])\n'
                '    se_r = float(reduced.se[kept.index(nm) + 1])\n'
                '    se_ratios[nm] = se_r / se_f\n'
                '    print(\n'
                '        f"{nm:<8} VIF: {vif_full[nm]:7.1f} -> {vif_red[nm]:6.1f} | "\n'
                '        f"SE: {se_f:11.4f} -> {se_r:11.4f} ({100.0 * (se_r / se_f - 1.0):+6.1f} %)"\n'
                '    )\n'
                '\n'
                "assert worst == 'GNP'\n"
                "assert vif_full['GNP'] > 1700.0\n"
                'assert all(r < 1.0 for r in se_ratios.values())\n'
                "assert se_ratios['UNEMP'] < 0.35\n"
                "assert se_ratios['YEAR'] < 0.65"
            ),
            md(
                '**Engineering Takeaway:** In NIST `Longley`, `GNP` reaches $\\mathrm{VIF} = 1788.5$ '
                '(meaning $R_j^2 = 0.99944$ of its variation is duplicated by the other five '
                'predictors), inflating its slope standard error more than fortyfold. Dropping `GNP` '
                'shrinks every remaining standard error: `UNEMP` uncertainty plunges by 67.2 % as its '
                '$\\mathrm{VIF}$ drops from $33.6$ to $3.6$, `POP` drops by 44.3 %, and `YEAR` drops '
                'by 39.8 %. Notice that `YEAR` and `POP` still sit above $\\mathrm{VIF} = 120$ because '
                'both trend upward together over time — illustrating why planned factorial experiments '
                '(Chapter 10) isolate physical effects much more cleanly than passive historical data.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** Leave-one-out cross-validation holds out point $i$, refits '
                'the line on the other $n - 1$ points to predict $\\hat y_{(i)}$, and measures the '
                'out-of-sample error $e_{(i)} = y_i - \\hat y_{(i)}$. Because including point $i$ in '
                'the full fit pulls the fitted value $\\hat y_i$ toward $y_i$ by a fraction equal to '
                'its leverage $h_i$, dividing the ordinary residual $e_i$ in the numerator by '
                '$1 - h_i$ in the denominator recovers the exact leave-one-out error $e_{(i)}$ from '
                'one single fit. Summing $e_{(i)}^2$ gives the Predicted Residual Error Sum of Squares '
                '(PRESS):\n\n'
                '$$\n'
                'e_{(i)} = y_i - \\mathbf{x}_i^{\\mathsf{T}}\\hat{\\boldsymbol{\\beta}}_{(i)}\n'
                '= \\frac{e_i}{1 - h_i}, \\qquad\n'
                '\\mathrm{PRESS} = \\sum_{i=1}^{n}\\left(\\frac{e_i}{1 - h_i}\\right)^2 > \\mathrm{SSE}.\n'
                '$$'
            ),
            code(
                '# Compute leave-one-out errors via the one-line e_i / (1 - h_i) shortcut, then via 36 explicit refits\n'
                'fit = rg.linear(x_ref, y_mon)\n'
                'press_resid = fit.residuals / (1.0 - fit.leverage)\n'
                'direct_resid = np.empty_like(press_resid)\n'
                'n_obs = x_ref.size\n'
                'for i in range(n_obs):\n'
                '    mask = np.arange(n_obs) != i\n'
                '    fi = rg.linear(x_ref[mask], y_mon[mask])\n'
                '    direct_resid[i] = y_mon[i] - (fi.coef[0] + fi.coef[1] * x_ref[i])\n'
                '\n'
                'max_diff = float(np.max(np.abs(press_resid - direct_resid)))\n'
                'press_ss = float(np.sum(press_resid**2))\n'
                'for idx in (0, 7, 35):\n'
                '    print(f"obs {idx:>2}: shortcut = {press_resid[idx]:+11.8f}   LOO refit = {direct_resid[idx]:+11.8f}")\n'
                'print(f"\\nMax |shortcut - LOO refit| = {max_diff:.2e} ppb")\n'
                'print(f"PRESS = {press_ss:.4f} ppb^2 vs in-sample SSE = {fit.sse:.4f} ppb^2")\n'
                '\n'
                'assert max_diff < 1e-11\n'
                'assert press_ss > fit.sse'
            ),
            md(
                '**Engineering Takeaway:** Across all $n = 36$ separate leave-one-out refits on '
                '`Norris.dat`, the shortcut $e_i / (1 - h_i)$ matches explicit deletion refitting to '
                'within $2.7 \\times 10^{-13}$ ppb. Because dividing by $1 - h_i < 1$ amplifies errors '
                'at high-leverage boundary points, out-of-sample $\\mathrm{PRESS} = 30.48$ '
                '$\\mathrm{ppb}^2$ exceeds in-sample $\\mathrm{SSE} = 26.62$ $\\mathrm{ppb}^2$, giving '
                'an honest cross-validation score that penalizes overfitting.'
            ),
        ],
    ],
}

# ========================================================================================
# 08_solutions (08_calibration_and_nonlinear)
SOLUTIONS_00_09['08_calibration_and_nonlinear'] = {
    'title': '08 · Sensor Calibration and Nonlinear Curve Fitting',
    'imports': ['from engstat import datasets', 'from engstat import regression as rg'],
    'setup': '',
    'answers': [
        [
            md(
                '**Step-by-Step Plan:** In linear calibration we fit sensor signal $y = \\hat\\beta_0 + '
                '\\hat\\beta_1 x$ against reference concentration $x$, then *invert* the line at the '
                'mean $\\bar y_0$ of $m$ repeat readings on an unknown sample to get '
                '$\\hat x_0 = \\bar x + d_0$, where $d_0 = (\\bar y_0 - \\bar y) / \\hat\\beta_1$. '
                'Setting $v_0 = 1/m + 1/n$ combines new-reading noise $1/m$ with calibration-height '
                'uncertainty $1/n$, while $d_0^2 / S_{xx}$ adds slope uncertainty away from '
                '$\\bar x$. The delta-method interval divides $t_{\\mathrm{crit}} s$ by '
                '$\\lvert\\hat\\beta_1\\rvert$ directly, whereas Fieller\'s exact interval accounts '
                'for random error in the denominator $\\hat\\beta_1$ via '
                '$g = (t_{\\mathrm{crit}}\\mathrm{SE}(\\hat\\beta_1) / \\hat\\beta_1)^2$:\n\n'
                '$$\n'
                '\\mathrm{CI}_{\\mathrm{delta}} = \\hat{x}_0 \\pm \\frac{t_{\\mathrm{crit}} s}{\\lvert\\hat{\\beta}_1\\rvert}\n'
                '\\sqrt{v_0 + \\frac{d_0^2}{S_{xx}}},\n'
                '$$\n\n'
                '$$\n'
                '\\mathrm{CI}_{\\mathrm{Fieller}} = \\bar{x} + \\frac{d_0 \\pm\n'
                '(t_{\\mathrm{crit}} s / \\lvert\\hat{\\beta}_1\\rvert)\\sqrt{(1 - g)v_0 + d_0^2 / S_{xx}}}{1 - g}.\n'
                '$$'
            ),
            code(
                '# Invert the Norris ozone calibration line at y0 = 200.0 for m = 1 vs m = 3 unknown-sample readings\n'
                "nd = np.loadtxt(datasets.path('Norris.dat'), skiprows=60)\n"
                'cal = rg.Calibration(nd[:, 1], nd[:, 0])\n'
                'y0 = 200.0\n'
                'd0 = (y0 - cal.ybar) / cal.slope\n'
                't_crit = float(cal.fit.conf_int(0.95)[1, 1] - cal.slope) / float(cal.fit.se[1])\n'
                'g_fieller = float((t_crit * cal.fit.se[1] / cal.slope) ** 2)\n'
                'print(f"Calibration slope t = {cal.fit.t[1]:.1f}, Fieller index g = {g_fieller:.3e}")\n'
                '\n'
                'intervals = {}\n'
                'for m in (1, 3):\n'
                "    for meth in ('delta', 'fieller'):\n"
                '        x_hat, lo, hi = cal.concentration(y0, replicates=m, method=meth)\n'
                '        intervals[(m, meth)] = (x_hat, lo, hi, hi - lo)\n'
                '        print(\n'
                '            f"replicates = {m}, method = {meth:<7} -> x0 = {x_hat:.4f} ppb, "\n'
                '            f"95 % CI = [{lo:.4f}, {hi:.4f}] (width = {hi - lo:.6f} ppb)"\n'
                '        )\n'
                '\n'
                "w_d1, w_f1 = intervals[(1, 'delta')][3], intervals[(1, 'fieller')][3]\n"
                "w_d3, w_f3 = intervals[(3, 'delta')][3], intervals[(3, 'fieller')][3]\n"
                'expected_ratio = np.sqrt((1.0 / 3.0 + 1.0 / cal.w_sum + d0**2 / cal.sxx) / (1.0 + 1.0 / cal.w_sum + d0**2 / cal.sxx))\n'
                'print(f"\\nWidth ratio W(m=3)/W(m=1) = {w_f3 / w_f1:.4f} (exact formula = {expected_ratio:.4f})")\n'
                '\n'
                'assert g_fieller < 1e-5\n'
                'assert np.isclose(w_d1, w_f1, rtol=1e-5)\n'
                'assert np.isclose(w_d3, w_f3, rtol=1e-5)\n'
                'assert np.isclose(w_d3 / w_d1, expected_ratio, rtol=1e-12)'
            ),
            md(
                "**Engineering Takeaway:** At a monitor reading of $y_0 = 200.0$ ppb, inverting the "
                'calibration line gives $\\hat x_0 = 199.839$ ppb, removing the instrument\'s slight '
                'positive offset. Because the calibration slope is pinned down sharply at $t = 2331.6$, '
                'giving $g = 7.60 \\times 10^{-7} \\ll 1$, the delta-method and exact Fieller '
                'intervals agree to six significant figures, with half-width $\\pm 1.829$ ppb at '
                '$m = 1$. Averaging '
                '$m = 3$ repeat readings on the unknown specimen cuts the $1 / m$ noise term and '
                'narrows the 95 % uncertainty band by 40.1 % to $\\pm 1.095$ ppb without running new '
                'calibration standards.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** In NIST `Chwirut2.dat`, ultrasonic echo amplitude '
                '$y_i = \\exp(-b_1 x_i)/(b_2 + b_3 x_i) + \\varepsilon_i$ carries wider scatter at '
                'tall short-path echoes than at quiet far-field echoes. Passing relative noise '
                'scales $\\sigma_i$ divides every residual $\\tilde e_i = (y_i - \\hat y_i)/\\sigma_i$ '
                'and every row of the sensitivity matrix (*Jacobian*) '
                '$\\tilde{\\mathbf J} = \\mathrm{diag}(1/\\sigma_i)\\mathbf J$ so all measurements '
                'receive equal-noise weight. Taking the singular value decomposition '
                '$\\tilde{\\mathbf J} = \\mathbf U\\mathbf S\\mathbf V^{\\mathsf T}$ yields local '
                'leverages $h_i = \\sum_{k=1}^{p} U_{ik}^2$, from which we form internally '
                'standardized residuals $r_i$ and externally studentized residuals $t_i$ across '
                '$\\nu = n - p = 51$ residual degrees of freedom:\n\n'
                '$$\n'
                '\\tilde{e}_i = \\frac{y_i - \\hat{y}_i}{\\sigma_i}, \\qquad\n'
                'r_i = \\frac{\\tilde{e}_i}{s\\sqrt{1 - h_i}}, \\qquad\n'
                't_i = r_i\\sqrt{\\frac{\\nu - 1}{\\nu - r_i^2}}.\n'
                '$$'
            ),
            code(
                '# Load NIST Chwirut2 ultrasonic echo attenuation data (54 distance-amplitude pairs)\n'
                "cd = np.loadtxt(datasets.path('Chwirut2.dat'), skiprows=60)\n"
                'yc, xc = cd[:, 0], cd[:, 1]\n'
                '\n'
                '\n'
                'def chwirut_model(x, b1, b2, b3):\n'
                '    return np.exp(-b1 * x) / (b2 + b3 * x)\n'
                '\n'
                '\n'
                '# Compute linearized leverages and externally studentized residuals from the weighted Jacobian\n'
                'def studentized_nl(fit, sigma_vec):\n'
                '    b1, b2, b3 = fit.params\n'
                '    denom = b2 + b3 * xc\n'
                '    yhat = np.exp(-b1 * xc) / denom\n'
                '    J = np.column_stack([-xc * yhat, -yhat / denom, -xc * yhat / denom])\n'
                '    Jw = J / sigma_vec[:, None]\n'
                '    U, _, _ = np.linalg.svd(Jw, full_matrices=False)\n'
                '    h = np.sum(U * U, axis=1)\n'
                '    ew = (yc - yhat) / sigma_vec\n'
                '    r_int = ew / (fit.sigma * np.sqrt(1.0 - h))\n'
                '    nu = fit.df_resid\n'
                '    t_ext = r_int * np.sqrt((nu - 1.0) / (nu - r_int**2))\n'
                '    return h, t_ext\n'
                '\n'
                '\n'
                '# Compare unweighted OLS against proportional weights (sigma ~ yhat) and square-root weights (sigma ~ sqrt(yhat))\n'
                "fit_ols = rg.nonlinear(chwirut_model, xc, yc, [0.1, 0.01, 0.02], names=['b1', 'b2', 'b3'])\n"
                'sig_prop = fit_ols.predict(xc)\n'
                "fit_wls = rg.nonlinear(chwirut_model, xc, yc, fit_ols.params, names=['b1', 'b2', 'b3'], sigma=sig_prop)\n"
                'sig_sqrt = np.sqrt(sig_prop)\n'
                "fit_sqrt = rg.nonlinear(chwirut_model, xc, yc, fit_ols.params, names=['b1', 'b2', 'b3'], sigma=sig_sqrt)\n"
                '\n'
                'h_ols, t_ols = studentized_nl(fit_ols, np.ones_like(yc))\n'
                'h_wls, t_wls = studentized_nl(fit_wls, sig_prop)\n'
                '_, t_sqrt = studentized_nl(fit_sqrt, sig_sqrt)\n'
                '\n'
                'near, far = xc < 1.0, xc > 3.0\n'
                'ratio_ols = float(t_ols[near].std(ddof=1) / t_ols[far].std(ddof=1))\n'
                'ratio_wls = float(t_wls[near].std(ddof=1) / t_wls[far].std(ddof=1))\n'
                'ratio_sqrt = float(t_sqrt[near].std(ddof=1) / t_sqrt[far].std(ddof=1))\n'
                '\n'
                'for idx, nm in enumerate(fit_ols.names):\n'
                '    print(\n'
                '        f"{nm}: OLS = {fit_ols.params[idx]:.5f} +/- {fit_ols.se[idx]:.5f} | "\n'
                '        f"WLS (sigma ~ yhat) = {fit_wls.params[idx]:.5f} +/- {fit_wls.se[idx]:.5f}"\n'
                '    )\n'
                'print(\n'
                '    f"\\nNear/far (x < 1 in / x > 3 in) studentized residual SD ratio -> "\n'
                '    f"OLS: {ratio_ols:.2f}, WLS (sigma ~ yhat): {ratio_wls:.2f}, WLS (sigma ~ yhat^0.5): {ratio_sqrt:.2f}"\n'
                ')\n'
                '\n'
                'assert np.isclose(h_ols.sum(), 3.0, rtol=1e-13)\n'
                'assert np.isclose(h_wls.sum(), 3.0, rtol=1e-13)\n'
                'assert ratio_ols > 2.5\n'
                'assert ratio_wls < 0.7\n'
                'assert 0.85 < ratio_sqrt < 1.25\n'
                'assert float(fit_wls.se[0]) < 0.60 * float(fit_ols.se[0])\n'
                '\n'
                '# Plot (a) unweighted funnel residuals vs (b) weighted studentized residuals\n'
                'fig, (ax1, ax2) = plotting.figure(1, 2, sharey=True)\n'
                "ax1.scatter(xc, t_ols, s=22, color=plotting.COLORS['cobalt'], alpha=0.85, label='Unweighted OLS')\n"
                "for ref_y, ls in ((0.0, '-'), (2.0, '--'), (-2.0, '--')):\n"
                "    ax1.axhline(ref_y, ls=ls, lw=0.9, color=plotting.COLORS['muted'])\n"
                "ax1.set_ylim(-3.6, 4.9)\n"
                "ax1.set_xlabel('Metal distance (in)')\n"
                "ax1.set_ylabel(r'Studentized residual $t_i$ (-)')\n"
                "ax1.legend(loc='upper right')\n"
                "plotting.panel_label(ax1, '(a)', 'Unweighted OLS funnel')\n"
                '\n'
                "ax2.scatter(xc, t_wls, s=22, color=plotting.COLORS['crimson'], alpha=0.85, label=r'$\\sigma_i \\propto \\hat{y}_i$')\n"
                'ax2.scatter(\n'
                '    xc,\n'
                '    t_sqrt,\n'
                '    s=22,\n'
                "    marker='^',\n"
                "    facecolors='none',\n"
                "    edgecolors=plotting.COLORS['cerulean'],\n"
                '    lw=1.2,\n'
                "    label=r'$\\sigma_i \\propto \\hat{y}_i^{1/2}$',\n"
                ')\n'
                "for ref_y, ls in ((0.0, '-'), (2.0, '--'), (-2.0, '--')):\n"
                "    ax2.axhline(ref_y, ls=ls, lw=0.9, color=plotting.COLORS['muted'])\n"
                "ax2.set_xlabel('Metal distance (in)')\n"
                "ax2.legend(loc='upper center', ncol=2)\n"
                "plotting.panel_label(ax2, '(b)', 'Weighted studentized residuals')\n"
                'plt.show()'
            ),
            md(
                '**How to Read the Figure:** Panel `(a)` shows unweighted studentized residuals fanning '
                'into a wide megaphone at short metal distances under $1$ in where ultrasonic echoes are '
                'loudest, with three points breaking above $+2$ while far-field residuals past $3$ in '
                'sit compressed near zero. Panel `(b)` compares proportional weighting '
                '$\\sigma_i \\propto \\hat y_i$ (crimson circles, which reverses the funnel and magnifies '
                'far-field scatter) against square-root weighting $\\sigma_i \\propto \\hat y_i^{1/2}$ '
                '(open cerulean triangles, which keeps residual spread nearly uniform inside $\\pm 2.5$ '
                'across all travel depths).\n\n'
                '**Engineering Takeaway:** Unweighted fitting produces a distinct funnel: studentized '
                'residuals at short paths under $1$ in spread $3.61\\times$ wider than at long paths '
                'above $3$ in because tall echoes carry larger raw noise. Weighting with '
                '$\\sigma_i \\propto \\hat y_i$ gives quiet far-field echoes stronger leverage on exponential '
                'decay, cutting the uncertainty on attenuation rate $\\hat b_1$ by 45.7 %, from '
                '$0.03830$ down to $0.02079$ $\\mathrm{in}^{-1}$, and shifting $\\hat b_1$ from '
                '$0.16658$ to $0.11217$ $\\mathrm{in}^{-1}$, though it over-corrects the spread ratio '
                'to $0.32$. '
                'Weighting with $\\sigma_i \\propto \\hat y_i^{1/2}$ balances the near-to-far spread '
                'ratio to $1.07$, revealing that echo noise in this transducer scales roughly with the '
                'square root of signal amplitude.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** Under ICH Q2 linear calibration guidelines, the Limit of '
                'Detection (LOD) and Limit of Quantitation (LOQ) convert '
                'baseline signal noise into concentration units. First we compute the residual '
                'standard deviation $s$ by dividing the sum of squared vertical residuals around the '
                'fitted line by $n - 2$ degrees of freedom and taking the square root. Dividing noise '
                '$s$ in the numerator by sensor sensitivity $\\lvert\\hat b_1\\rvert$ (signal per unit '
                'concentration) in the denominator gives concentration thresholds at $3.3\\sigma$ for '
                'reliable detection and $10\\sigma$ for 10 %-precision quantitation:\n\n'
                '$$\n'
                's = \\sqrt{\\frac{1}{n - 2}\\sum_{i=1}^{n}(y_i - \\hat{b}_0 - \\hat{b}_1 x_i)^2}, \\qquad\n'
                '\\mathrm{LOD} = \\frac{3.3 s}{\\lvert\\hat{b}_1\\rvert}, \\qquad\n'
                '\\mathrm{LOQ} = \\frac{10 s}{\\lvert\\hat{b}_1\\rvert}.\n'
                '$$'
            ),
            code(
                '# Fit a 6-point linear calibration curve from plain NumPy dot products\n'
                'conc = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])\n'
                'sig = np.array([0.05, 2.10, 4.02, 6.11, 7.95, 10.06])\n'
                '\n'
                'dx = conc - conc.mean()\n'
                'dy = sig - sig.mean()\n'
                'b1_hand = float(np.dot(dx, dy) / np.dot(dx, dx))\n'
                'b0_hand = float(sig.mean() - b1_hand * conc.mean())\n'
                'resid_hand = sig - (b0_hand + b1_hand * conc)\n'
                's_hand = float(np.sqrt(np.dot(resid_hand, resid_hand) / (conc.size - 2)))\n'
                'lod_hand = 3.3 * s_hand / abs(b1_hand)\n'
                'loq_hand = 10.0 * s_hand / abs(b1_hand)\n'
                '\n'
                '# Verify exact agreement with engstat.regression.Calibration\n'
                'cal = rg.Calibration(conc, sig)\n'
                'print(f"First principles : LOD = {lod_hand:.6f} mg/L, LOQ = {loq_hand:.6f} mg/L")\n'
                'print(f"Calibration API  : LOD = {cal.lod():.6f} mg/L, LOQ = {cal.loq():.6f} mg/L")\n'
                '\n'
                'assert np.isclose(lod_hand, cal.lod(), rtol=1e-13, atol=1e-15)\n'
                'assert np.isclose(loq_hand, cal.loq(), rtol=1e-13, atol=1e-15)\n'
                'assert np.isclose(loq_hand / lod_hand, 10.0 / 3.3, rtol=1e-14)'
            ),
            md(
                '**Engineering Takeaway:** Computing slope, residual scatter $s$, $\\mathrm{LOD}$, '
                'and $\\mathrm{LOQ}$ from first principles matches `Calibration.lod()` and '
                '`Calibration.loq()` to $10^{-15}$ mg/L. Below $\\mathrm{LOD} = 0.208$ mg/L, sensor '
                'readings cannot be separated reliably from a blank zero sample; between '
                '$\\mathrm{LOD}$ and $\\mathrm{LOQ} = 0.629$ mg/L, trace analyte is detectable as '
                'present, but relative uncertainty is still wider than the 10 % precision target '
                'needed to report a numerical concentration.'
            ),
        ],
    ],
}

# ========================================================================================
# 09_solutions (09_anova)
SOLUTIONS_00_09['09_anova'] = {
    'title': '09 · Comparing Three or More Groups (ANOVA)',
    'imports': ['from scipy import stats', 'from engstat import anova, datasets', 'from engstat import hypothesis as ht'],
    'setup': (
        '# Split NIST SiRstv.dat into five lists of n = 5 resistivity readings per probe\n'
        'si = np.loadtxt(datasets.path("SiRstv.dat"), skiprows=60)\n'
        'groups = [si[si[:, 0] == p, 1] for p in np.unique(si[:, 0])]\n'
        'labels = [f"probe {int(p)}" for p in np.unique(si[:, 0])]'
    ),
    'answers': [
        [
            md(
                '**Step-by-Step Plan:** One-way ANOVA tests whether $k = 5$ probe means agree under '
                '$H_0 \\colon \\mu_1 = \\dots = \\mu_k$ using a single ratio '
                '$F = \\mathrm{MS}\\mathstrut_B / \\mathrm{MS}\\mathstrut_W$: the numerator '
                '$\\mathrm{MS}\\mathstrut_B$ measures how widely the probe averages spread apart, and '
                'the denominator $\\mathrm{MS}\\mathstrut_W$ measures pooled repeat-reading variance '
                'within each probe (after checking equal spreads with median-centered Levene\'s test). '
                'To compare all $\\binom{5}{2} = 10$ probe pairs at once while holding the overall '
                'false-alarm risk at $\\alpha = 0.05$, Tukey–Kramer intervals scale the pooled '
                'standard error by the Studentized range quantile $q_{1-\\alpha, k, N-k}$:\n\n'
                '$$\n'
                'F = \\frac{\\mathrm{MS}_B}{\\mathrm{MS}_W}, \\qquad\n'
                '(\\bar{y}_i - \\bar{y}_j) \\pm q_{1-\\alpha, k, N-k}\n'
                '\\sqrt{\\frac{\\mathrm{MS}_W}{2}\\left(\\frac{1}{n_i} + \\frac{1}{n_j}\\right)}.\n'
                '$$'
            ),
            code(
                "# Run one-way ANOVA, print all 10 Tukey-Kramer pairwise intervals, and check Levene's equal-spread test\n"
                'res = anova.one_way(*groups, labels=labels)\n'
                'lev = ht.levene(*groups)\n'
                'print(res)\n'
                "print('\\n' + anova.tukey_table(res))\n"
                "print('\\n' + lev.conclusion())\n"
                '\n'
                '# Verify exact agreement with NIST certified F = 1.18046237440255\n'
                'certified_f = 1.18046237440255\n'
                "tukey_rows = res.extra['tukey']\n"
                'assert np.isclose(res.f_stat, certified_f, rtol=1e-11)\n'
                'assert res.p_value > 0.30\n'
                'assert lev.p_value > 0.50\n'
                'assert all(lo < 0.0 < hi for _, _, _, lo, hi, _ in tukey_rows)\n'
                '\n'
                '# Plot (a) probe averages with pooled 95 % CIs and (b) all 10 simultaneous Tukey-Kramer intervals\n'
                'fig, (ax1, ax2) = plotting.figure(1, 2)\n'
                'probe_idx = np.arange(1, len(groups) + 1)\n'
                'ms_w = float(res.rows[1][3])\n'
                'ci_pool = float(stats.t.isf(0.025, int(res.rows[1][1]))) * np.sqrt(ms_w / 5.0)\n'
                'means = np.array([g.mean() for g in groups])\n'
                'for idx_p, g_vals in zip(probe_idx, groups):\n'
                "    ax1.scatter(np.full(g_vals.size, idx_p), g_vals, s=18, alpha=0.45, color=plotting.COLORS['cerulean'])\n"
                'ax1.errorbar(\n'
                '    probe_idx,\n'
                '    means,\n'
                '    yerr=ci_pool,\n'
                "    fmt='o',\n"
                "    color=plotting.COLORS['cobalt'],\n"
                '    capsize=3.5,\n'
                "    label='Mean +/- pooled 95 % CI',\n"
                ')\n'
                "ax1.axhline(float(np.concatenate(groups).mean()), ls='--', color=plotting.COLORS['muted'], label='Grand mean')\n"
                'ax1.set_xticks(probe_idx)\n'
                "ax1.set_xlabel('Probe index (-)')\n"
                "ax1.set_ylabel(r'Silicon resistivity ($\\Omega\\cdot\\mathrm{cm}$)')\n"
                "ax1.legend(loc='lower left')\n"
                "plotting.panel_label(ax1, '(a)', 'Probe means and replicates')\n"
                '\n'
                'y_pairs = np.arange(len(tukey_rows))[::-1]\n'
                'pair_names = [f"{a[-1]}-{b[-1]}" for a, b, *_ in tukey_rows]\n'
                'diffs = np.array([r[2] for r in tukey_rows])\n'
                'los = np.array([r[3] for r in tukey_rows])\n'
                'his = np.array([r[4] for r in tukey_rows])\n'
                'ax2.errorbar(\n'
                '    diffs,\n'
                '    y_pairs,\n'
                '    xerr=[diffs - los, his - diffs],\n'
                "    fmt='o',\n"
                '    ms=4.0,\n'
                "    color=plotting.COLORS['indigo'],\n"
                '    capsize=2.8,\n'
                ')\n'
                "ax2.axvline(0.0, ls='--', color=plotting.COLORS['crimson'], lw=1.1)\n"
                'ax2.set_yticks(y_pairs, pair_names)\n'
                "ax2.set_xlabel(r'Tukey-Kramer difference ($\\Omega\\cdot\\mathrm{cm}$)')\n"
                "ax2.set_ylabel('Probe pair (-)')\n"
                "plotting.panel_label(ax2, '(b)', '95 % simultaneous HSD intervals')\n"
                'plt.show()'
            ),
            md(
                '**How to Read the Figure:** Panel `(a)` overlays the five replicate wafer readings '
                '(cerulean dots) with each probe\'s sample mean and pooled 95 % confidence bar around '
                'the dashed grand mean, showing every interval overlapping the wafer average. Panel '
                '`(b)` plots all 10 simultaneous 95 % Tukey–Kramer pairwise difference intervals, every '
                'one of which straddles the dashed zero-bias line.\n\n'
                '**Engineering Takeaway:** One-way ANOVA matches NIST\'s certified $F = 1.1805$ '
                'with $p = 0.3494$ to 12 digits, Levene\'s check confirms uniform repeatability across '
                'probes with $p = 0.9203$, and all 10 simultaneous 95 % Tukey–Kramer intervals cross '
                'zero. Combined with Chapter 06 Exercise 2, the engineering conclusion is clear: no '
                'pair of probes shows detectable systematic bias above random repeatability scatter, '
                'and any hidden probe offset is smaller than roughly $0.21$ $\\Omega\\cdot\\mathrm{cm}$.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** In NIST `AtmWtAg.dat`, every silver atomic-weight reading '
                'shares seven leading digits near $\\bar x \\approx 107.8682$ g/mol while the true '
                'between-group sum of squares is tiny, $\\mathrm{SS}\\mathstrut_B \\approx 3.638 '
                '\\times 10^{-9}$ $\\mathrm{g}^2/\\mathrm{mol}^2$. The old calculator shortcut '
                '$\\sum n_i \\bar x_i^2 - N\\bar x^2$ squares the full values first — forming two '
                'huge terms near $5.585 \\times 10^{5}$ that agree in their first 14 digits — and '
                'subtracts them, wiping out $\\log_{10}(N\\bar x^2 / \\mathrm{SS}\\mathstrut_B) '
                '\\approx 14.2$ of standard 64-bit floating-point\'s 16 decimal digits. Subtracting '
                'the median first via $u_{ij} = x_{ij} - \\mathrm{median}(x)$ strips away the shared '
                'baseline before averaging or squaring:\n\n'
                '$$\n'
                '\\mathrm{SS}_B^{\\mathrm{naive}} = \\sum_{i=1}^{k} n_i \\bar{x}_i^2 - N\\bar{x}^2, \\qquad\n'
                '\\mathrm{SS}_B^{\\mathrm{shifted}} = \\sum_{i=1}^{k} n_i (\\bar{u}_i - \\bar{u})^2, \\quad\n'
                'u_{ij} = x_{ij} - \\mathrm{median}(x).\n'
                '$$'
            ),
            code(
                '# Compare naive one-pass, unshifted two-pass, and median-shifted SS_B on NIST AtmWtAg.dat\n'
                "ag = np.loadtxt(datasets.path('AtmWtAg.dat'), skiprows=60)\n"
                'g_ag = [ag[ag[:, 0] == i, 1] for i in (1, 2)]\n'
                'N_ag = sum(x.size for x in g_ag)\n'
                'grand_ag = float(np.concatenate(g_ag).mean())\n'
                '\n'
                'one_pass = float(sum(x.size * float(x.mean()) ** 2 for x in g_ag) - N_ag * grand_ag**2)\n'
                'two_pass = float(sum(x.size * (float(x.mean()) - grand_ag) ** 2 for x in g_ag))\n'
                'shifted_lib = float(anova.one_way(*g_ag).rows[0][2])\n'
                'certified = 3.63834187500000e-09\n'
                'full_digits = -np.log10(np.finfo(float).eps)\n'
                '\n'
                'for label, val in (\n'
                "    ('Naive one-pass formula', one_pass),\n"
                "    ('Unshifted two-pass deviations', two_pass),\n"
                "    ('Median-shifted engstat.anova', shifted_lib),\n"
                '):\n'
                '    rel_err = abs(val - certified) / certified\n'
                '    kept_digits = -np.log10(rel_err)\n'
                '    lost_digits = max(0.0, full_digits - kept_digits)\n'
                '    print(\n'
                '        f"{label:<30} SS_B = {val: .10e} | "\n'
                '        f"rel err = {rel_err:.2e} | kept ~{kept_digits:4.1f} digits (lost ~{lost_digits:4.1f})"\n'
                '    )\n'
                '\n'
                'err_naive = abs(one_pass - certified) / certified\n'
                'err_lib = abs(shifted_lib - certified) / certified\n'
                'digits_lost_naive = full_digits - (-np.log10(err_naive))\n'
                'assert err_naive > 0.02\n'
                'assert digits_lost_naive > 13.5\n'
                'assert err_lib < 1e-9'
            ),
            md(
                '**Engineering Takeaway:** The textbook one-pass shortcut loses more than 14 decimal '
                'digits to catastrophic cancellation, surviving with barely 1.4 accurate digits (a '
                '4 % relative error on an exact sum, and capable of returning negative variance '
                'estimates when eight or more leading digits match). Subtracting the sample median '
                'before forming group means removes the $107.868$ g/mol offset and preserves roughly '
                '10 accurate digits — the full precision limit of the 10-digit NIST input table.'
            ),
        ],
        [
            md(
                '**Step-by-Step Plan:** A permutation $F$ test checks multi-group differences without '
                'assuming bell-curve errors: if all five probes share the same underlying measurement '
                'distribution, every shuffle $\\pi$ of the $N = 25$ median-centered values '
                '$u_m = y_m - \\mathrm{median}(y)$ into five groups of 5 is equally likely. Because '
                'shuffling labels never changes the total sum of squares $\\mathrm{SS}\\mathstrut_T = '
                '\\mathrm{SS}\\mathstrut_B(\\pi) + \\mathrm{SS}\\mathstrut_W(\\pi)$, each shuffle only '
                'needs $\\mathrm{SS}\\mathstrut_B(\\pi) / (k - 1)$ in the numerator while '
                'the denominator obtains $(\\mathrm{SS}\\mathstrut_T - \\mathrm{SS}\\mathstrut_B(\\pi)) '
                '/ (N - k)$ by instant subtraction:\n\n'
                '$$\n'
                'F(\\pi) = \\frac{\\mathrm{SS}_B(\\pi)/(k - 1)}{(\\mathrm{SS}_T - \\mathrm{SS}_B(\\pi))/(N - k)}, \\qquad\n'
                '\\hat{p}_{\\mathrm{perm}} = \\frac{1 + \\sum_{b=1}^{B}\n'
                '\\mathbb{I}\\bigl(F(\\pi_b) \\ge F_{\\mathrm{obs}}\\bigr)}{B + 1}.\n'
                '$$'
            ),
            code(
                '# Precompute median-shifted values and invariant total sum of squares SS_T once\n'
                'all_vals = np.concatenate(groups)\n'
                'u_all = all_vals - np.median(all_vals)\n'
                'u_grand = float(u_all.mean())\n'
                'ss_tot = float(np.sum((u_all - u_grand) ** 2))\n'
                'k_grp = len(groups)\n'
                'n_tot = u_all.size\n'
                'sizes = [g.size for g in groups]\n'
                'cuts = np.cumsum(sizes)[:-1]\n'
                '\n'
                '\n'
                '# Evaluate one-way F from SS_B alone using SS_W = SS_T - SS_B\n'
                'def fast_f(u_vec: np.ndarray) -> float:\n'
                '    parts = np.split(u_vec, cuts)\n'
                '    ss_b = sum(p.size * (float(p.mean()) - u_grand) ** 2 for p in parts)\n'
                '    ss_w = ss_tot - ss_b\n'
                '    return float((ss_b / (k_grp - 1)) / (ss_w / (n_tot - k_grp)))\n'
                '\n'
                '\n'
                '# Run 10 000 shuffles and compare empirical p value against the F_{4, 20} table value\n'
                'rng = np.random.default_rng(15)\n'
                'f_obs = fast_f(u_all)\n'
                'n_perm = 10_000\n'
                'count = sum(fast_f(rng.permutation(u_all)) >= f_obs for _ in range(n_perm))\n'
                'p_perm = (count + 1) / (n_perm + 1)\n'
                'res_param = anova.one_way(*groups)\n'
                'print(f"F_obs = {f_obs:.8f} (library = {res_param.f_stat:.8f})")\n'
                'print(f"Permutation p value (10 000 shuffles) = {p_perm:.4f} vs parametric F_{k_grp-1},{n_tot-k_grp} p = {res_param.p_value:.4f}")\n'
                '\n'
                'assert np.isclose(f_obs, res_param.f_stat, rtol=1e-13)\n'
                'assert abs(p_perm - res_param.p_value) < 0.02'
            ),
            md(
                '**Engineering Takeaway:** Across 10 000 random partitions of the 25 silicon '
                'resistivity readings, the distribution-free permutation $p$ value of $0.3478$ '
                'matches the standard $F_{4, 20}$ table value of $p = 0.3494$ well within simulation '
                'noise. Roughly one out of every three random shuffles produces probe-to-probe '
                'variation at least as wide as the real experiment, confirming that the observed '
                'differences across probes look just like ordinary repeat-reading noise.'
            ),
        ],
    ],
}
