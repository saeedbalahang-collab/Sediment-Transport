"""Transferability of machine-learning bed-load models: Snake and Clearwater Rivers.

Script version of notebooks/Transferability_Part1_v3.ipynb (same cells, in order).
Run from the repository root:  python scripts/run_analysis.py
Outputs are written to results_part1/ and results_part1.zip. The hydroclimatic part (CONFIG["run_climate"]) needs internet."""
# ===== CELL 1 | Setup, configuration, logging, helpers =====
import os, sys, json, random, hashlib, platform, zipfile, shutil, subprocess, warnings, datetime as dt
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn, scipy
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import RepeatedKFold
warnings.filterwarnings('ignore')
try:
    import xgboost
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False            # falls back to sklearn GradientBoostingRegressor (same hyper-parameters)
try:
    import optuna
except ImportError:
    try:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'optuna'], check=True, capture_output=True)
        import optuna
    except Exception:
        optuna = None
HAS_OPTUNA = optuna is not None
if HAS_OPTUNA: optuna.logging.set_verbosity(optuna.logging.WARNING)

CONFIG = dict(
    data_path='data/DataMM.csv', out_dir='results_part1', seed=42,
    hist_last_year=1981,                       # samples <= this year = "hist", otherwise "mod"
    theta_c=0.047,
    short_ton_units=True,                 # modern Qb: USGS 'ton' = short ton (0.9072 t); see CELL 2 audit
    gbm=dict(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, min_child_weight=2, reg_lambda=5.0),
    cv_splits=5, cv_repeats=10,                # in-domain reference CV
    bootstrap_B=3000,                          # period-offset bootstrap
    fewshot_reps=100, fewshot_w_target=10.0,   # few-shot experiment
    fewshot_k={'Snake-mod': [0, 2, 3, 5, 8, 10], 'Clearwater-hist': [0, 2, 3, 5, 8, 10, 15], 'Clearwater-mod': [0, 2, 3, 5]},
    tune=dict(n_trials=40, inner_splits=5, inner_repeats=2, outer_repeats=3),   # Optuna (TPE, seeded); tuning sees ONLY the training samples
    sens=dict(n_multipliers=[0.8, 0.9, 1.0, 1.1, 1.2], mc_draws=200, mc_cv=0.2, boot=1000),
    run_climate=True,                          # hydroclimatic analysis (CELL 7 and CELL 10); needs internet
)

# --- data file (Colab upload if missing)
if not os.path.exists(CONFIG['data_path']):
    try:
        from google.colab import files
        print('Upload DataMM.csv to data/'); files.upload()
    except ImportError:
        raise FileNotFoundError('Put DataMM.csv next to the notebook.')

# --- reproducibility: seeds
SEED = CONFIG['seed']
os.environ['PYTHONHASHSEED'] = str(SEED); random.seed(SEED); np.random.seed(SEED)

# --- clean output folder
OUT = CONFIG['out_dir']
shutil.rmtree(OUT, ignore_errors=True)
for sub in ('figures', 'tables', 'logs', 'config'):
    os.makedirs(f'{OUT}/{sub}', exist_ok=True)

# --- log everything that is printed to logs/run_log.txt (and still show it)
class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, x):
        for s in self.streams: s.write(x)
    def flush(self):
        for s in self.streams: s.flush()
_STDOUT0 = sys.stdout.streams[0] if isinstance(sys.stdout, Tee) else sys.stdout
_LOG = open(f'{OUT}/logs/run_log.txt', 'w')
sys.stdout = Tee(_STDOUT0, _LOG)

def save_table(df, name, index=False):
    df.to_csv(f'{OUT}/tables/{name}.csv', index=index); return df
MM = 1 / 25.4                                   # Elsevier widths: 90 mm (single), 140 mm (1.5), 190 mm (double column)
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM
def save_fig(fig, name):
    # figures are drawn at their final printed width; PNG at 600 dpi (combination art) and vector PDF with embedded fonts
    for ext in ('png', 'pdf'): fig.savefig(f'{OUT}/figures/{name}.{ext}', dpi=600, bbox_inches='tight', pad_inches=0.02)
    if 'FIG_CHECK' in globals(): FIG_CHECK(fig, f'{OUT}/figures/{name}.png')   # optional layout check (not needed to run)
    plt.show()
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()

plt.rcParams.update({'figure.dpi': 110, 'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'sans', 'mathtext.cal': 'sans', 'mathtext.it': 'sans:italic', 'mathtext.bf': 'sans:bold',
                     'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.titlelocation': 'left', 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,
                     'lines.linewidth': 1.0, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.unicode_minus': True, 'pdf.fonttype': 42, 'ps.fonttype': 42})
# group colours and markers shared by every figure: historical = dark filled circles, modern = light triangles with dark edge
GCOL = {'Snake-hist': '#08519c', 'Snake-mod': '#6baed6', 'Clearwater-hist': '#a50f15', 'Clearwater-mod': '#fc9272'}
GEDGE = {'Snake-hist': '#08519c', 'Snake-mod': '#08519c', 'Clearwater-hist': '#a50f15', 'Clearwater-mod': '#a50f15'}
GMRK = {'Snake-hist': 'o', 'Snake-mod': '^', 'Clearwater-hist': 'o', 'Clearwater-mod': '^'}
RCOL = {'Snake': '#08519c', 'Clearwater': '#a50f15'}
def panel_tag(ax, tag, dx=-0.13, dy=1.03):
    ax.text(dx, dy, f'({tag})', transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')
print('XGBoost available:', HAS_XGB, '| Optuna available:', HAS_OPTUNA, '| output folder:', OUT)
# ===== CELL 2 | Load data, provenance record, data audit =====
COLS = ['Date','W','Q','Qb','D','V','n','S','R','d50mm','d50m','logphi','Fr','Frd','WD',
        'theta','thetan','dstar','Dd50','River']
df = pd.read_csv(CONFIG['data_path'], encoding='cp1252')
assert df.shape[1] == len(COLS), df.shape
df.columns = COLS
df['Q'] = df['Q'].astype(str).str.replace(',', '').astype(float)
df['Date'] = pd.to_datetime(df['Date'])
df['yr'] = df.Date.dt.year
df['river'] = df.River.str.replace(' River', '')
df['period'] = np.where(df.yr <= CONFIG['hist_last_year'], 'hist', 'mod')
df['grp'] = df.river + '-' + df.period
df['split'] = np.select(          # chronological hold-out design used in scenarios A4-A5
    [(df.river == 'Snake') & (df.yr <= 2009), (df.river == 'Snake'), (df.river == 'Clearwater') & (df.period == 'mod')],
    ['source (Snake <= 2009)', 'target time (Snake 2010-11)', 'target place+time (Clearwater-mod)'], 'not used in split')
assert not df.isna().any().any() and not df.duplicated().any()

# ---- unit audit against USGS SIR 2013-5083 (Clark et al., 2013), Table 8: Q in ft3/s, bedload in SHORT tons/day
CLARK_T8 = pd.DataFrame(
    [('Snake', d, w, q, b) for d, w, q, b in [
        ('2008-05-06',560,49800,110),('2008-06-10',597,73200,271),('2008-07-08',550,40900,14.2),('2009-04-16',570,46600,16),
        ('2009-04-23',590,83000,214),('2009-05-20',630,105000,89.8),('2009-06-16',600,72100,165),('2010-05-20',580,62500,176),
        ('2010-06-04',617,105000,195),('2010-06-14',622,93700,170),('2011-04-04',570,68000,406),('2011-04-05',570,79900,317),
        ('2011-05-14',589,102000,20.4),('2011-05-16',608,142000,346),('2011-05-17',608,125000,183),('2011-06-21',590,110000,491)]] +
    [('Clearwater', d, w, q, b) for d, w, q, b in [
        ('2008-05-05',440,29300,11.9),('2008-05-19',460,78900,841),('2008-05-28',450,46700,149),('2008-06-11',440,49700,155),
        ('2008-07-07',440,28000,6.0),('2009-04-15',440,37700,15.2),('2009-04-23',450,56300,43.3),('2009-05-19',450,60600,12),
        ('2009-06-03',450,51100,383),('2010-05-20',444,46200,126),('2011-06-15',432,54500,21)]],
    columns=['river', 'Date', 'W_ft', 'Q_cfs', 'bedload_short_ton_per_day'])
CLARK_T8['Date'] = pd.to_datetime(CLARK_T8.Date)
chk8 = df[df.yr >= 2008].merge(CLARK_T8, on=['river', 'Date'], how='left', validate='one_to_one')
assert chk8.bedload_short_ton_per_day.notna().all(), 'modern rows do not match Clark Table 8'
chk8['W_ratio'] = chk8.W / (chk8.W_ft * 0.3048); chk8['Q_ratio'] = chk8.Q / (chk8.Q_cfs * 0.0283168)
chk8['Qb_ratio_if_metric_ton'] = chk8.Qb / (chk8.bedload_short_ton_per_day * 1000 / 86400)
chk8['Qb_ratio_if_short_ton'] = chk8.Qb / (chk8.bedload_short_ton_per_day * 907.18474 / 86400)
print('Unit audit vs Clark et al. (2013) Table 8 (n = %d modern rows):' % len(chk8))
print(chk8[['W_ratio', 'Q_ratio', 'Qb_ratio_if_metric_ton', 'Qb_ratio_if_short_ton']].describe().loc[['mean', 'min', 'max']].round(4))
save_table(chk8[['river', 'Date', 'W_ratio', 'Q_ratio', 'Qb_ratio_if_metric_ton', 'Qb_ratio_if_short_ton']], 'audit_unit_check_vs_Clark2013')
df['Qb_as_supplied'] = df.Qb
df['logphi_as_supplied'] = df.logphi
if CONFIG['short_ton_units'] and abs(chk8.Qb_ratio_if_metric_ton.median() - 1) < 0.01:
    f = 907.18474 / 1000                                     # short ton -> metric ton
    df.loc[df.yr >= 2008, 'Qb'] *= f
    df.loc[df.yr >= 2008, 'logphi'] += np.log10(f)
    print('Modern Qb converted from metric to short tons: factor %.4f (%.4f in log10)' % (f, np.log10(f)))
elif abs(chk8.Qb_ratio_if_short_ton.median() - 1) < 0.01:         # the data file already holds short-ton values
    f = 907.18474 / 1000
    df.loc[df.yr >= 2008, 'Qb_as_supplied'] = df.Qb / f               # what the values would be if tons had been treated as metric (sensitivity analysis)
    df.loc[df.yr >= 2008, 'logphi_as_supplied'] = df.logphi - np.log10(f)
    print('Modern Qb agrees with the short-ton values of Clark et al. (2013), Table 8.')

# ---- provenance: config, environment, data hash
json.dump(CONFIG, open(f'{OUT}/config/config.json', 'w'), indent=2)
pip_freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout
open(f'{OUT}/logs/pip_freeze.txt', 'w').write(pip_freeze)
env = dict(created_utc=dt.datetime.utcnow().isoformat(timespec='seconds'), python=sys.version.split()[0],
           platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
           sklearn=sklearn.__version__, matplotlib=matplotlib.__version__,
           xgboost=xgboost.__version__ if HAS_XGB else 'not installed (sklearn GBM used)',
           optuna=optuna.__version__ if HAS_OPTUNA else 'not installed (random-search fallback used)',
           data_file=CONFIG['data_path'], data_sha256=sha256(CONFIG['data_path']), data_rows=int(len(df)))
json.dump(env, open(f'{OUT}/config/environment.json', 'w'), indent=2)
print('Data SHA-256:', env['data_sha256'][:16], '... | rows:', len(df))
save_table(df.drop(columns=['River']), 'data_clean')

# ---- group sizes
counts = pd.crosstab(df.grp, df.yr); print(counts); print(); print(df.split.value_counts())
save_table(counts, 'audit_counts_group_by_year', index=True)

# ---- internal consistency of derived columns
g = 9.81
phi_std = df.Qb / df.W / (2650 * np.sqrt(1.65 * g * df.d50m**3))     # standard Einstein q*
PHI_OFFSET = float(np.median(df.logphi - np.log10(phi_std)))          # constant built into the dataset's log(phi)
print('\nlog(phi) = log10(q*) + %.4f   (spread %.1e)' % (PHI_OFFSET, (df.logphi - np.log10(phi_std)).std()))
print('theta = R*S/(1.65*d50): max rel. deviation = %.1e' % np.abs(df.R*df.S/(1.65*df.d50m)/df.theta - 1).max())
print('theta/theta_c uses theta_c = %.4f' % (df.theta/df.thetan).median())

# ---- grain-size composition
comp = df.assign(coarse=df.d50mm >= 2).groupby('grp').agg(
    n=('coarse', 'size'), n_coarse_d50_ge_2mm=('coarse', 'sum'), d50_median_mm=('d50mm', 'median')).reset_index()
print('\n', comp)
dom = df.assign(coarse=df.d50mm >= 2).groupby('split').coarse.agg(['sum', 'size']).reset_index()
dom.columns = ['split', 'n_coarse', 'n']; print('\n', dom)
save_table(comp, 'audit_grain_size_by_group'); save_table(dom, 'audit_grain_size_by_split')

# ---- Table 1: data summary by source / period / river
def _rng(s, f='{:.3g}'): return f.format(s.min()) + ' - ' + f.format(s.max())
t1 = (df.groupby(['river', 'period'])
        .apply(lambda g: pd.Series({'years': f'{g.yr.min()}-{g.yr.max()}', 'n': len(g), 'Q_m3_s': _rng(g.Q, '{:.0f}'), 'W_m': _rng(g.W, '{:.0f}'),
                                   'D_m': _rng(g.D, '{:.2f}'), 'V_m_s': _rng(g.V, '{:.2f}'), 'S': _rng(g.S, '{:.2g}'),
                                   'd50_mm_range': _rng(g.d50mm, '{:.2f}'), 'd50_mm_median': '{:.2f}'.format(g.d50mm.median()),
                                   'Qb_kg_s': _rng(g.Qb, '{:.2g}'), 'Qb_kg_s_median': '{:.2f}'.format(g.Qb.median())})).reset_index())
print('\n', t1.to_string(index=False)); save_table(t1, 'table1_data_summary')

# ---- Figure 1: workflow
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(W2 - 0.06, 4.9)); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 10); fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
def _box(x, y, w, h, t, fc='#EAF1FB'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=fc, ec='#334', lw=0.8)); ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=8, linespacing=1.3)
def _arr(x1, y1, x2, y2): ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color='#334', lw=0.8))
_ng = df.grp.value_counts()
_box(0.3, 8.4, 4.2, 1.2, 'Williams & Rosgen (1989)\n1972\u20131979: Snake $n$ = %d, Clearwater $n$ = %d' % (_ng['Snake-hist'], _ng['Clearwater-hist']))
_box(5.5, 8.4, 4.2, 1.2, 'Clark et al. (2013), Table 8\n2008\u20132011: Snake $n$ = %d, Clearwater $n$ = %d' % (_ng['Snake-mod'], _ng['Clearwater-mod']))
_box(2.0, 6.6, 6.0, 1.3, 'Data audit: units (short tons), $d_{50}$ definition,\nrating-derived hydraulics, reconstruction validation', '#FFF3D6')
_box(2.0, 4.9, 6.0, 1.1, 'Four groups: Snake-hist, Snake-mod, Clearwater-hist, Clearwater-mod')
_box(0.1, 2.5, 2.3, 1.7, 'Period offset\n(least squares +\nbootstrap)')
_box(2.6, 2.5, 2.3, 1.7, 'Experiment A\nzero-shot transfer\n(held-out groups)')
_box(5.1, 2.5, 2.3, 1.7, 'Experiment B\nfew-shot adaptation\n(separate calibration\nand evaluation sets)')
_box(7.6, 2.5, 2.3, 1.7, 'Hydroclimatic analysis,\nShapley values,\nsensitivity analyses')
_box(1.5, 0.3, 7.0, 1.3, 'Outputs: CSV tables, figures, logs, configuration, package versions,\nSHA-256 manifest $\\rightarrow$ results_part1.zip', '#E3F4E1')
for x in (2.4, 7.6): _arr(x, 8.4, 5.0, 7.9)
_arr(5, 6.6, 5, 6.0)
for x in (1.25, 3.75, 6.25, 8.75): _arr(5, 4.9, x, 4.2); _arr(x, 2.5, 5, 1.6)
save_fig(fig, 'fig01_workflow')
# ===== CELL 3 | Reconstruction validation + period-effect analysis =====
# (a) Independent validation of the hydraulic reconstruction on HISTORICAL data (D, S measured):
#     leave-one-out: fit D = a Q^b and mean Manning n on the other samples, rebuild D, V, R, S, theta for the left-out sample.
def rebuild(Q, W, d50m, a, b, n):
    D = a * Q**b; V = Q / (W * D); R = W * D / (W + 2 * D); S = (n * V)**2 / R**(4/3)
    return D, S, R * S / (1.65 * d50m)

rows = []
for river, h in df[df.period == 'hist'].groupby('river'):
    h = h.reset_index(drop=True)
    for i in range(len(h)):
        tr = h.drop(i); b, la = np.polyfit(np.log(tr.Q), np.log(tr.D), 1)
        D, S_, th = rebuild(h.Q[i], h.W[i], h.d50m[i], np.exp(la), b, tr.n.mean())
        rows.append(dict(river=river, eD=np.log10(D/h.D[i]), eS=np.log10(S_/h.S[i]), eTheta=np.log10(th/h.theta[i])))
rec = pd.DataFrame(rows)
rec_sum = rec.groupby('river').agg(['mean', 'std']).round(4)
rec_sum.columns = ['_'.join(c) for c in rec_sum.columns]; rec_sum = rec_sum.reset_index()
print('LOO reconstruction error on historical data (log10 units; 0.043 ~ 10 %)'); print(rec_sum.to_string(index=False))
save_table(rec, 'reconstruction_loo_errors'); save_table(rec_sum, 'reconstruction_loo_summary')

chk = []
for river, grp_ in df.groupby('river'):
    h = grp_[grp_.period == 'hist']; m = grp_[grp_.period == 'mod']
    b, la = np.polyfit(np.log(h.Q), np.log(h.D), 1)
    chk.append(dict(river=river, a=np.exp(la), b=b, n_mean_hist=h.n.mean(), n_in_file_modern=float(m.n.unique()[0]),
                    modern_D_file_over_powerlaw=float((m.D/(np.exp(la)*m.Q**b)).mean())))
chk = pd.DataFrame(chk); print('\n', chk.round(4).to_string(index=False)); save_table(chk, 'reconstruction_parameters_check')

# (b) Is the transfer failure a river effect or a period effect?  Offset of modern vs historical at equal mobility.
rng = np.random.default_rng(SEED)
def offset(g_, xcol, ycol, B):
    x = np.log10(g_[xcol].values); y = g_[ycol].values if ycol == 'logphi' else np.log10(g_[ycol].values)
    m = (g_.period == 'mod').values.astype(float)
    def fit(ix):
        X = np.column_stack([np.ones(len(ix)), x[ix], m[ix]]); return np.linalg.lstsq(X, y[ix], rcond=None)[0][-1]
    est = fit(np.arange(len(y))); bs = [fit(rng.integers(0, len(y), len(y))) for _ in range(B)]
    return est, np.percentile(bs, [2.5, 97.5])

res = []
for river, g_ in df.groupby('river'):
    for xcol, ycol, lab in [('theta', 'logphi', 'log10(phi) at equal theta'), ('Q', 'Qb', 'log10(Qb) at equal Q')]:
        est, ci = offset(g_, xcol, ycol, CONFIG['bootstrap_B'])
        res.append(dict(river=river, quantity=lab, modern_minus_hist=round(est, 3), CI95_low=round(ci[0], 3),
                        CI95_high=round(ci[1], 3), factor=round(10**est, 3)))
res = pd.DataFrame(res); print('\n', res.to_string(index=False)); save_table(res, 'period_offset')

colors = {'Snake-hist': '#1f77b4', 'Snake-mod': '#aec7e8', 'Clearwater-hist': '#d62728', 'Clearwater-mod': '#ff9896'}
nice = {'Snake-hist': 'Snake, 1972$-$1979', 'Snake-mod': 'Snake, 2008$-$2011', 'Clearwater-hist': 'Clearwater, 1972$-$1979', 'Clearwater-mod': 'Clearwater, 2008$-$2011'}
fig, ax = plt.subplots(2, 2, figsize=(W2, 5.2))
for j, river in enumerate(['Snake', 'Clearwater']):
    for gname in [k for k in colors if k.startswith(river)]:
        s = df[df.grp == gname]; per = '1972\u20131979' if gname.endswith('hist') else '2008\u20132011'
        kw = dict(s=16, marker=GMRK[gname], facecolor=GCOL[gname], edgecolor=GEDGE[gname], linewidth=0.6, zorder=3 if gname.endswith('mod') else 2)
        ax[0, j].scatter(np.log10(s.theta), s.logphi, label=f'{per} ($n$ = {len(s)})', **kw)
        ax[1, j].scatter(np.log10(s.Q), np.log10(s.Qb), label=f'{per} ($n$ = {len(s)})', **kw)
    ax[0, j].set_title(f'{river} River'); ax[0, j].set_xlabel(r'$\log_{10}\theta$'); ax[0, j].set_ylabel(r'$\log_{10}\Phi$'); ax[0, j].legend(loc='upper left')
    ax[1, j].set_xlabel(r'$\log_{10}Q$ ($Q$ in m$^3$ s$^{-1}$)'); ax[1, j].set_ylabel(r'$\log_{10}Q_b$ ($Q_b$ in kg s$^{-1}$)')
for a_, tag in zip(ax.ravel(), 'abcd'): a_.margins(0.05); panel_tag(a_, tag, dx=-0.17)
plt.tight_layout(h_pad=1.2, w_pad=2.0); save_fig(fig, 'fig02_period_effect')
# ===== CELL 4 | Models, metrics, in-domain reference =====
LOG2, LOG5 = np.log10(2), np.log10(5)
def metrics(y, p):
    d = p - y; ss = ((y - y.mean())**2).sum()
    return dict(n=len(y), RMSE=np.sqrt((d**2).mean()), MAE=np.abs(d).mean(), bias=d.mean(),
                R2=1 - (d**2).sum() / ss if ss > 0 else np.nan,
                GMR=10**d.mean(),                        # geometric-mean ratio pred/obs on the Qb scale
                within2=(np.abs(d) <= LOG2).mean(),      # share of predictions within a factor 2 of observed Qb
                within5=(np.abs(d) <= LOG5).mean(),
                MdAPE_Qb=np.median(np.abs(10**d - 1)) * 100)   # median absolute % error on the ORIGINAL Qb scale

TC = CONFIG['theta_c']
def X_tree(d): return d[['theta', 'Frd', 'Dd50', 'WD', 'dstar']].values
def X_lin1(d): return np.log10(d[['theta']].values)
def X_lin2(d): return np.log10(d[['theta', 'dstar']].values)

def make_gbm():
    p = CONFIG['gbm']
    if HAS_XGB:
        return XGBRegressor(n_estimators=p['n_estimators'], max_depth=p['max_depth'], learning_rate=p['learning_rate'],
                            subsample=p['subsample'], min_child_weight=p['min_child_weight'], reg_lambda=p['reg_lambda'],
                            random_state=SEED, n_jobs=1, verbosity=0)
    return GradientBoostingRegressor(n_estimators=p['n_estimators'], max_depth=p['max_depth'], learning_rate=p['learning_rate'],
                                     subsample=p['subsample'], min_samples_leaf=3, random_state=SEED)

class LinM:
    def __init__(self, xf): self.xf = xf
    def fit(self, d, w=None):
        X = np.column_stack([np.ones(len(d)), self.xf(d)]); y = d.logphi.values
        w = np.ones(len(d)) if w is None else np.asarray(w, float); sw = np.sqrt(w)
        self.b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]; return self
    def predict(self, d): return np.column_stack([np.ones(len(d)), self.xf(d)]) @ self.b
class TreeM:
    def fit(self, d, w=None): self.m = make_gbm(); self.m.fit(X_tree(d), d.logphi.values, sample_weight=w); return self
    def predict(self, d): return self.m.predict(X_tree(d))
class MPM:                      # uncalibrated reference: q* = 8 (theta - 0.047)^1.5 (floored to avoid log 0)
    def fit(self, d, w=None): return self
    def predict(self, d): return np.log10(8 * np.clip(d.theta.values - TC, 1e-6, None)**1.5) + PHI_OFFSET

def build_gbm(p):
    if HAS_XGB:
        return XGBRegressor(n_estimators=p['n_estimators'], max_depth=p['max_depth'], learning_rate=p['learning_rate'], subsample=p['subsample'],
                            min_child_weight=p['min_child_weight'], reg_lambda=p['reg_lambda'], random_state=SEED, n_jobs=1, verbosity=0)
    return GradientBoostingRegressor(n_estimators=p['n_estimators'], max_depth=p['max_depth'], learning_rate=p['learning_rate'],
                                     subsample=p['subsample'], min_samples_leaf=max(1, int(p['min_child_weight'])), random_state=SEED)

def _suggest(trial):
    return dict(n_estimators=trial.suggest_int('n_estimators', 50, 400), max_depth=trial.suggest_int('max_depth', 1, 3),
                learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True), subsample=trial.suggest_float('subsample', 0.5, 1.0),
                min_child_weight=trial.suggest_int('min_child_weight', 1, 6), reg_lambda=trial.suggest_float('reg_lambda', 0.1, 20.0, log=True))

class TunedTreeM:
    """XGBoost tuned with Optuna (TPE sampler, fixed seed). The objective is the RMSE of repeated k-fold CV *inside the training samples*,
    so no target sample is ever seen during tuning (nested design). Falls back to seeded random search if Optuna is unavailable."""
    def fit(self, d, w=None):
        X, y = X_tree(d), d.logphi.values; T = CONFIG['tune']
        cv = list(RepeatedKFold(n_splits=min(T['inner_splits'], max(2, len(d) // 5)), n_repeats=T['inner_repeats'], random_state=SEED).split(X))
        def objective(trial):
            p = _suggest(trial); e = []
            for tr, te in cv: e.append((build_gbm(p).fit(X[tr], y[tr]).predict(X[te]) - y[te])**2)
            return float(np.sqrt(np.mean(np.concatenate(e))))
        if HAS_OPTUNA:
            st = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=SEED)); st.optimize(objective, n_trials=T['n_trials'])
            self.params, self.cv_rmse = st.best_params, st.best_value
        else:
            rs = np.random.default_rng(SEED); best = (np.inf, None)
            class _T:
                def suggest_int(s, n, lo, hi): return int(rs.integers(lo, hi + 1))
                def suggest_float(s, n, lo, hi, log=False): return float(np.exp(rs.uniform(np.log(lo), np.log(hi)))) if log else float(rs.uniform(lo, hi))
            for _ in range(T['n_trials']):
                tr_ = _T(); v = objective(tr_)
                if v < best[0]: best = (v, None)
            # re-draw deterministically to recover the best parameter set
            rs = np.random.default_rng(SEED); bp = None; bv = np.inf
            for _ in range(T['n_trials']):
                tr_ = _T(); p = _suggest(tr_); e = [(build_gbm(p).fit(X[a], y[a]).predict(X[b_]) - y[b_])**2 for a, b_ in cv]
                v = float(np.sqrt(np.mean(np.concatenate(e))))
                if v < bv: bv, bp = v, p
            self.params, self.cv_rmse = bp, bv
        self.m = build_gbm(self.params).fit(X, y); return self
    def predict(self, d): return self.m.predict(X_tree(d))

MODELS = {'MPM': lambda: MPM(), 'Lin: log theta': lambda: LinM(X_lin1),
          'Lin: log theta + log d*': lambda: LinM(X_lin2), 'GBM (5 predictors)': lambda: TreeM(),
          'GBM tuned (Optuna)': lambda: TunedTreeM()}
PRETTY = {'MPM': 'Meyer-Peter & M\u00fcller (uncalibrated)', 'Rating curve (log Qb ~ log Q)': 'Rating curve',
          'Lin: log theta': r'Log-linear ($\log_{10}\theta$)', 'Lin: log theta + log d*': r'Log-linear ($\log_{10}\theta$, $\log_{10}d_{\ast}$)',
          'GBM (5 predictors)': 'XGBoost (fixed)', 'GBM tuned (Optuna)': 'XGBoost (Optuna-tuned)'}

# in-domain reference: repeated k-fold CV inside Snake-hist (interpolation skill)
sh = df[df.grp == 'Snake-hist'].reset_index(drop=True); ref = []
for name, mk in MODELS.items():
    P = np.zeros(len(sh)); C = np.zeros(len(sh))
    reps = CONFIG['tune']['outer_repeats'] if 'tuned' in name else CONFIG['cv_repeats']      # nested tuning is costly: fewer outer repeats
    for tr, te in RepeatedKFold(n_splits=CONFIG['cv_splits'], n_repeats=reps, random_state=SEED).split(sh):
        P[te] += mk().fit(sh.iloc[tr]).predict(sh.iloc[te]); C[te] += 1
    ref.append({'model': name, **metrics(sh.logphi.values, P / C)})
ref = pd.DataFrame(ref)
print('In-domain reference (Snake-hist, repeated %d-fold CV; tuned model: nested tuning inside every training fold)' % CONFIG['cv_splits'])
print(ref.round(3).to_string(index=False)); save_table(ref.round(5), 'in_domain_reference')
# ===== CELL 5 | Experiment A: 2x2 (river x period) transfer, no target data used =====
S = lambda g_: df[df.grp == g_]
scen = [('A1 time: S-hist -> S-mod', S('Snake-hist'), S('Snake-mod')),
        ('A2 space: S-hist -> C-hist', S('Snake-hist'), S('Clearwater-hist')),
        ('A3 space+time: S-hist -> C-mod', S('Snake-hist'), S('Clearwater-mod')),
        ('A4 chronological: Snake <=2009 -> 2010-11', df[df.split.str.startswith('source')], df[df.split.str.startswith('target time')]),
        ('A5 chronological+place: Snake <=2009 -> C-mod', df[df.split.str.startswith('source')], df[df.split.str.startswith('target place')])]
scen += [(f'LOGO: all others -> {g_}', df[df.grp != g_], S(g_)) for g_ in sorted(df.grp.unique())]
order = [s[0] for s in scen]

rows = []; tuned_rows = []
for label, tr, te in scen:
    for name, mk in MODELS.items():
        m_ = mk().fit(tr)
        rows.append({'scenario': label, 'model': name, 'n_train': len(tr), **metrics(te.logphi.values, m_.predict(te))})
        if hasattr(m_, 'params'): tuned_rows.append({'scenario': label, 'n_train': len(tr), 'inner_cv_rmse': m_.cv_rmse, **m_.params})
save_table(pd.DataFrame(tuned_rows).round(5), 'experimentA_tuned_hyperparameters')
A = pd.DataFrame(rows); save_table(A.round(5), 'experimentA_all_metrics')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
for m_, note in [('RMSE', 'RMSE (log10 phi)'), ('bias', 'bias = mean(pred - obs), log10 units; negative = under-prediction'),
                 ('within2', 'share of predictions within a factor 2 of observed Qb'),
                 ('MdAPE_Qb', 'median absolute % error on the original Qb scale')]:
    pv = A.pivot(index='scenario', columns='model', values=m_).loc[order]
    print(f'\n{note}'); print(pv.round(2).to_string()); save_table(pv.round(4), f'experimentA_{m_}', index=True)
# ===== CELL 6 | Experiment B: few-shot adaptation with an explicit calibration subset =====
# For each target group, k samples form the calibration set; evaluation uses ONLY the remaining target samples.
def rmse(d): return float(np.sqrt(np.mean(d**2)))
def few_shot(src, tgt, ks, R, w_tgt, seed):
    rng = np.random.default_rng(seed); y = tgt.logphi.values; n = len(tgt)
    key = {'Lin': 'Lin: log theta', 'GBM': 'GBM (5 predictors)', 'GBMt': 'GBM tuned (Optuna)'}
    pred = {m: MODELS[key[m]]().fit(src).predict(tgt) for m in key}
    out = []
    for k in ks:
        for r in range(1 if k == 0 else R):
            idx = rng.permutation(n); cal, ev = idx[:k], idx[k:]
            for m in key:
                p = pred[m]
                out.append(dict(k=k, rep=r, method=f'{m} none', rmse=rmse(p[ev] - y[ev]), bias=(p[ev] - y[ev]).mean()))
                if k > 0:
                    sh_ = (y[cal] - p[cal]).mean()
                    out.append(dict(k=k, rep=r, method=f'{m} + shift', rmse=rmse(p[ev] + sh_ - y[ev]), bias=(p[ev] + sh_ - y[ev]).mean()))
                    if m == 'GBMt': continue                      # tuned base: shift only (no re-tuning inside the draws)
                    comb = pd.concat([src, tgt.iloc[cal]]); w = np.r_[np.ones(len(src)), np.full(k, w_tgt)]
                    pr = MODELS[key[m]]().fit(comb, w).predict(tgt.iloc[ev])
                    out.append(dict(k=k, rep=r, method=f'{m} + pooled refit', rmse=rmse(pr - y[ev]), bias=(pr - y[ev]).mean()))
    return pd.DataFrame(out)

src = S('Snake-hist'); FS = {}
styles = {'Lin none': ('#0072B2', ':', None), 'Lin + shift': ('#0072B2', '-', 'o'), 'Lin + pooled refit': ('#56B4E9', '-.', 'o'),
          'GBM none': ('#D55E00', ':', None), 'GBM + shift': ('#D55E00', '-', 's'), 'GBM + pooled refit': ('#E69F00', '-.', 's'),
          'GBMt none': ('#7B3294', ':', None), 'GBMt + shift': ('#7B3294', '-', '^')}
MLAB = {'Lin none': 'Log-linear', 'Lin + shift': 'Log-linear + shift', 'Lin + pooled refit': 'Log-linear + pooled refit',
        'GBM none': 'XGBoost (fixed)', 'GBM + shift': 'XGBoost (fixed) + shift', 'GBM + pooled refit': 'XGBoost (fixed) + pooled refit',
        'GBMt none': 'XGBoost (tuned)', 'GBMt + shift': 'XGBoost (tuned) + shift'}
titles = {'Snake-mod': 'Snake-mod (time)', 'Clearwater-hist': 'Clearwater-hist (place)', 'Clearwater-mod': 'Clearwater-mod (place and time)'}
fig, axs = plt.subplots(1, 3, figsize=(W2, 3.3), sharey=True)
for j, (ax, (tname, ks)) in enumerate(zip(axs, CONFIG['fewshot_k'].items())):
    tgt = S(tname)
    d = few_shot(src, tgt, ks, CONFIG['fewshot_reps'], CONFIG['fewshot_w_target'], SEED + j); FS[tname] = d
    for meth, (c, ls, mk) in styles.items():
        s_ = d[d.method == meth].groupby('k').rmse
        if meth.endswith('none'):
            ax.axhline(s_.median().iloc[0], color=c, ls=ls, lw=1.2, label=MLAB[meth] + ' (unadapted)')
        else:
            med, lo, hi = s_.median(), s_.quantile(.1), s_.quantile(.9)
            ax.plot(med.index, med.values, color=c, ls=ls, marker=mk, ms=3.5, lw=1.1, label=MLAB[meth])
            ax.fill_between(med.index, lo, hi, color=c, alpha=.08, lw=0)
    ax.set_title(f'{titles[tname]}, $n$ = {len(tgt)}'); ax.set_xlabel('Calibration samples, $k$'); ax.set_xticks([k_ for k_ in ks if k_ > 0])
    panel_tag(ax, 'abc'[j], dx=-0.08 if j else -0.2, dy=1.07)
axs[0].set_ylabel(r'RMSE, held-out target ($\log_{10}$ units)')
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower center', ncol=3, frameon=False, columnspacing=1.5, handlelength=2.6)
plt.tight_layout(rect=[0, 0.17, 1, 1], w_pad=0.8); save_fig(fig, 'fig05_fewshot_curves')

allB = pd.concat(FS, names=['target']).reset_index(level=0)
save_table(allB, 'experimentB_all_draws')
gB = allB.groupby(['target', 'method', 'k'])
summ = pd.concat({'rmse_median': gB.rmse.median(), 'rmse_p10': gB.rmse.quantile(.1), 'rmse_p90': gB.rmse.quantile(.9),
                  'bias_median': gB.bias.median(), 'bias_p10': gB.bias.quantile(.1), 'bias_p90': gB.bias.quantile(.9)},
                 axis=1).reset_index()
save_table(summ.round(4), 'experimentB_summary')
print('Median RMSE / bias at k = 5 calibration samples')
print(summ[summ.k == 5][['target', 'method', 'rmse_median', 'bias_median']].round(2).to_string(index=False))
# ===== CELL 7 | OPTIONAL: hydroclimatic covariates (needs internet) =====
# Set CONFIG['run_climate'] = True in CELL 1 first. Exposure/association analysis only - not climate-change attribution.
if CONFIG['run_climate']:
    try:
        from dataretrieval import nwis
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'dataretrieval'], check=True)
        from dataretrieval import nwis
    from scipy.stats import kendalltau, theilslopes, spearmanr
    SITES = {'Snake': '13334300', 'Clearwater': '13342500'}
    daily = {}
    for rv, site in SITES.items():
        d = nwis.get_dv(sites=site, parameterCd='00060', start='1950-01-01', end='2012-12-31')[0]
        col = [c for c in d.columns if c.startswith('00060') and not c.endswith('_cd')][0]
        q = d[col] * 0.0283168                                        # cfs -> m3/s
        idx = pd.to_datetime(q.index); q.index = idx.tz_localize(None) if getattr(idx, 'tz', None) else idx
        daily[rv] = q.sort_index()
        save_table(daily[rv].rename('Q_m3s').reset_index(), f'climate_daily_discharge_{rv}')

    def annual_metrics(q):
        wy = q.index.year + (q.index.month >= 10); out = []
        for y, s in q.groupby(wy):
            if len(s) < 330: continue
            doy = np.asarray((s.index - pd.Timestamp(year=y - 1, month=10, day=1)).days)
            out.append(dict(wy=y, peak=s.max(), mean=s.mean(), ct=float((s.values * doy).sum() / s.sum()),
                            snowmelt_vol=s[(s.index.month >= 4) & (s.index.month <= 7)].sum()))
        return pd.DataFrame(out).set_index('wy')
    ann = {rv: annual_metrics(q) for rv, q in daily.items()}
    tr_rows = []
    for rv, a_ in ann.items():
        for c in ['peak', 'mean', 'ct', 'snowmelt_vol']:
            tau, p = kendalltau(a_.index, a_[c]); sl = theilslopes(a_[c], a_.index)[0]
            tr_rows.append(dict(river=rv, variable=c, kendall_tau=tau, p_value=p, theil_sen_slope_per_yr=sl))
    trend = pd.DataFrame(tr_rows); print(trend.round(4).to_string(index=False)); save_table(trend, 'climate_trend_tests')

    def sample_covariates(r):
        q = daily[r.river]; t = r.Date; wy = t.year + (t.month >= 10); a_ = ann[r.river]
        win = q[abs(q.index.dayofyear - t.dayofyear) <= 15]
        return pd.Series(dict(prev_peak=a_.peak.get(wy - 1, np.nan), wy_peak=a_.peak.get(wy, np.nan), ct=a_.ct.get(wy, np.nan),
                              q30=q[t - pd.Timedelta(days=30): t].mean(),
                              dQ3=q.get(t, np.nan) - q.get(t - pd.Timedelta(days=3), np.nan),
                              flow_pct_for_season=(win < q.get(t, np.nan)).mean()))
    cov = df.apply(sample_covariates, axis=1); dfc = pd.concat([df, cov], axis=1)
    base = MODELS['Lin: log theta']().fit(S('Snake-hist')); dfc['resid'] = dfc.logphi - base.predict(dfc)   # obs - pred
    save_table(dfc.drop(columns=['River']), 'climate_samples_with_covariates')
    cr = []
    for g_ in ['Snake-mod', 'Clearwater-hist', 'Clearwater-mod']:
        sub = dfc[dfc.grp == g_]
        for c in ['q30', 'dQ3', 'flow_pct_for_season']:      # varies within a water year; year-level covariates are tested in CELL 10
            rho, p = spearmanr(sub[c], sub.resid, nan_policy='omit'); cr.append(dict(group=g_, covariate=c, spearman_rho=rho, p_value=p, n=len(sub)))
    cr = pd.DataFrame(cr); print(cr.round(3).to_string(index=False)); save_table(cr, 'climate_residual_correlations')
else:
    print('Climate block skipped (CONFIG["run_climate"] = False).')
# ===== CELL 8 | Robustness: sediment-rating-curve baseline and grain-size classes =====
# (a) A plain sediment rating curve, log10 Qb ~ log10 Q, uses NO grain-size or hydraulic information.
def rating_fit(d): return np.polyfit(np.log10(d.Q), np.log10(d.Qb), 1)
def rating_pred(b, d): return np.polyval(b, np.log10(d.Q))

rows = []
for label, tr, te in scen:
    b = rating_fit(tr); y_ = np.log10(te.Qb.values)
    rows.append({'scenario': label, 'model': 'Rating curve (log Qb ~ log Q)', 'n_train': len(tr), **metrics(y_, rating_pred(b, te))})
RC = pd.DataFrame(rows); save_table(RC.round(5), 'robustness_rating_curve_zero_shot')
cmp_ = pd.concat([A[['scenario', 'model', 'RMSE', 'bias', 'within2']], RC[['scenario', 'model', 'RMSE', 'bias', 'within2']]])
pv = cmp_.pivot(index='scenario', columns='model', values='RMSE').loc[order]
print('RMSE (log10): rating curve vs the other models'); print(pv.round(2).to_string()); save_table(pv.round(4), 'robustness_rmse_incl_rating_curve', index=True)


def pretty_sc(s):
    for a, b_ in [('S-hist', 'Snake-hist'), ('S-mod', 'Snake-mod'), ('C-hist', 'Clearwater-hist'), ('C-mod', 'Clearwater-mod'), ('->', '\u2192'), ('<=', '\u2264'),
                  ('LOGO: all others', 'LOGO: others'), (' space+time:', ' place and time:'), (' space:', ' place:'),
                  ('chronological+place:', 'chronological, place:'), ('2010-11', '2010\u201311')]: s = s.replace(a, b_)
    return s
PLOT_MODELS = ['Rating curve (log Qb ~ log Q)', 'Lin: log theta', 'Lin: log theta + log d*', 'GBM (5 predictors)', 'GBM tuned (Optuna)']
for metric, fname, xl in [('RMSE', 'fig03_zero_shot_rmse', r'RMSE ($\log_{10}$ units)'), ('bias', 'fig04_zero_shot_bias', r'Bias, mean of predicted $-$ observed ($\log_{10}$ units)')]:
    pv_ = pd.concat([A[['scenario', 'model', metric]], RC[['scenario', 'model', metric]]]).pivot(index='scenario', columns='model', values=metric).loc[order, PLOT_MODELS]
    pv_.index = [pretty_sc(s) for s in pv_.index]; pv_.columns = [PRETTY[c] for c in pv_.columns]
    fig, ax = plt.subplots(figsize=(W2, 4.6))
    MSTY = [('#000000', 's'), ('#0072B2', 'o'), ('#009E73', 'D'), ('#D55E00', '^'), ('#7B3294', 'v')]
    nm = len(pv_.columns); off = np.linspace(-0.32, 0.32, nm)
    for r_i in range(len(pv_.index)):
        if r_i % 2 == 0: ax.axhspan(r_i - 0.5, r_i + 0.5, color='#f2f2f2', lw=0, zorder=0)
    for m_i, (col, (c, mk)) in enumerate(zip(pv_.columns, MSTY)):
        yv = np.arange(len(pv_.index)) + off[m_i]
        ax.hlines(yv, 0, pv_[col].values, color=c, lw=0.8, alpha=0.6, zorder=1)
        ax.scatter(pv_[col].values, yv, color=c, marker=mk, s=16, zorder=3, label=col)
    ax.axvline(0, color='k', lw=0.6)
    ax.set_yticks(range(len(pv_.index))); ax.set_yticklabels(pv_.index); ax.set_ylim(len(pv_.index) - 0.5, -0.5)
    ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
    ax.set_xlabel(xl); ax.set_ylabel(''); ax.legend(loc='upper center', bbox_to_anchor=(0.35, -0.12), ncol=3, handletextpad=0.3)
    plt.tight_layout(); save_fig(fig, fname)

b_in = np.zeros(len(sh)); cnt = np.zeros(len(sh))
for tr_, te_ in RepeatedKFold(n_splits=CONFIG['cv_splits'], n_repeats=CONFIG['cv_repeats'], random_state=SEED).split(sh):
    b_in[te_] += rating_pred(rating_fit(sh.iloc[tr_]), sh.iloc[te_]); cnt[te_] += 1
m_in = metrics(np.log10(sh.Qb.values), b_in / cnt)
print('\nRating curve, in-domain (Snake-hist, repeated CV): RMSE %.3f  within2 %.2f' % (m_in['RMSE'], m_in['within2']))
save_table(pd.DataFrame([{'model': 'Rating curve (log Qb ~ log Q)', **m_in}]).round(5), 'robustness_rating_curve_in_domain')

# few-shot (log-space shift) for the rating curve, same draws logic as CELL 6
rng_ = np.random.default_rng(SEED + 10); out = []
for tname, ks in CONFIG['fewshot_k'].items():
    tgt = S(tname); yy = np.log10(tgt.Qb.values); p = rating_pred(rating_fit(src), tgt); n = len(tgt)
    for k in ks:
        r_ = []
        for _ in range(1 if k == 0 else CONFIG['fewshot_reps']):
            idx = rng_.permutation(n); cal, evi = idx[:k], idx[k:]
            sh_ = (yy[cal] - p[cal]).mean() if k > 0 else 0.0
            r_.append(rmse(p[evi] + sh_ - yy[evi]))
        out.append(dict(target=tname, k=k, rmse_median=np.median(r_), rmse_p10=np.quantile(r_, .1), rmse_p90=np.quantile(r_, .9)))
RCfs = pd.DataFrame(out); save_table(RCfs.round(4), 'robustness_rating_curve_fewshot_shift')
print('\nRating curve + shift, median RMSE by k'); print(RCfs.pivot(index='k', columns='target', values='rmse_median').round(2).to_string())

# (b) grain-size classes: the dataset's d50 is the median of the bedload sample (bimodal sand / gravel)
gs = (df.assign(d50_class=np.where(df.d50mm >= 2, 'coarse (d50 >= 2 mm)', 'sand (d50 < 2 mm)'))
        .groupby(['grp', 'd50_class']).agg(n=('logphi', 'size'), median_log_phi=('logphi', 'median'),
                                            median_Qb_kg_s=('Qb', 'median'), median_d50_mm=('d50mm', 'median')).reset_index())
print('\n', gs.round(2).to_string(index=False)); save_table(gs.round(4), 'robustness_grain_size_classes')

# (c) how much of the variance of log(phi) is just grain size? (phi contains d50^-1.5; theta contains d50^-1)
def _vs(g_):
    return pd.Series({'n': len(g_), 'var_log_phi': g_.logphi.var(), 'var_log_Qb': np.log10(g_.Qb).var(),
                      'var_1.5_log_d50': (1.5 * np.log10(g_.d50m)).var(),
                      'r2_log_phi_vs_log_d50': np.corrcoef(g_.logphi, np.log10(g_.d50m))[0, 1]**2,
                      'r2_log_Qb_vs_log_d50': np.corrcoef(np.log10(g_.Qb), np.log10(g_.d50m))[0, 1]**2})
vs = pd.concat([df.groupby('grp').apply(_vs), _vs(df).to_frame('all').T]).reset_index().rename(columns={'index': 'group'})
print('\n', vs.round(3).to_string(index=False)); save_table(vs.round(4), 'robustness_d50_variance_share')

# (d) rank-order skill under transfer (Spearman between predicted and observed; log phi for the theta models, log Qb for the rating curve)
from scipy.stats import spearmanr
rk = []
for label, tr_, te_ in scen:
    for name, mk in list(MODELS.items())[1:]:
        rk.append(dict(scenario=label, model=name, spearman=spearmanr(mk().fit(tr_).predict(te_), te_.logphi.values)[0]))
    rk.append(dict(scenario=label, model='Rating curve (log Qb ~ log Q)', spearman=spearmanr(rating_pred(rating_fit(tr_), te_), np.log10(te_.Qb.values))[0]))
rk = pd.DataFrame(rk); print('\n', rk.pivot(index='scenario', columns='model', values='spearman').loc[order].round(2).to_string())
save_table(rk.round(4), 'robustness_rank_correlation')
# ===== CELL 9 | Interpretation (exact Shapley values) and sensitivity analyses =====
from itertools import combinations
from math import factorial
FEATS = ['theta', 'Frd', 'Dd50', 'WD', 'dstar']
FLAB = {'theta': r'$\theta$', 'Frd': r'$Fr_d$', 'Dd50': r'$D/d_{50}$', 'WD': r'$W/D$', 'dstar': r'$d_{\ast}$'}

def exact_shapley(predict, Xbg, Xex):
    """Exact interventional Shapley values (the quantity computed by SHAP's interventional TreeExplainer), by full enumeration of the
    2^p feature subsets (p = 5). v(S) = mean over background rows of f(x_S, b_rest). Efficiency is asserted."""
    p = Xbg.shape[1]; n, m = len(Xex), len(Xbg)
    subsets = [s for r in range(p + 1) for s in combinations(range(p), r)]; v = {}
    for s in subsets:
        Z = np.repeat(Xbg[None, :, :], n, axis=0)
        if s: Z[:, :, list(s)] = Xex[:, None, list(s)]
        v[s] = predict(Z.reshape(-1, p)).reshape(n, m).mean(axis=1)
    phi = np.zeros((n, p))
    for j in range(p):
        for s in subsets:
            if j in s: continue
            w = factorial(len(s)) * factorial(p - len(s) - 1) / factorial(p)
            phi[:, j] += w * (v[tuple(sorted(s + (j,)))] - v[s])
    assert np.allclose(phi.sum(1) + v[()], v[tuple(range(p))], atol=1e-6), 'Shapley efficiency violated'
    return phi, v[()]

src = S('Snake-hist'); Xbg = X_tree(src)
shap_rows, shap_store = [], {}
for mname in ['GBM (5 predictors)', 'GBM tuned (Optuna)']:
    mdl = MODELS[mname]().fit(src); pred = lambda Z, m_=mdl: m_.m.predict(Z)
    for gname in ['Snake-hist', 'Snake-mod', 'Clearwater-hist', 'Clearwater-mod']:
        tg = S(gname); phi, base = exact_shapley(pred, Xbg, X_tree(tg)); shap_store[(mname, gname)] = (phi, tg)
        ma = np.abs(phi).mean(0)
        for f, a_ in zip(FEATS, ma): shap_rows.append(dict(model=mname, group=gname, feature=f, mean_abs_shapley=a_, share=a_ / ma.sum()))
SH = pd.DataFrame(shap_rows); save_table(SH.round(5), 'interpretation_shapley_mean_abs')
gsz = (SH.assign(grain=SH.feature != 'WD').groupby(['model', 'group', 'grain']).share.sum().unstack().rename(columns={True: 'share_of_grain_size_derived_predictors'}))
print('Mean |Shapley| share by predictor (fixed XGBoost, source = Snake-hist)'); print(SH[SH.model == 'GBM (5 predictors)'].pivot(index='feature', columns='group', values='share').round(2).to_string())
print('\nShare of attribution carried by predictors that contain d50 (all except W/D)'); print(gsz.round(2).to_string()); save_table(gsz.round(4).reset_index(), 'interpretation_grain_size_share')
corr = pd.DataFrame(np.corrcoef(np.log10(df[FEATS].values).T), index=FEATS, columns=FEATS); print('\nPearson correlation of log10 predictors (all samples)'); print(corr.round(2).to_string())
save_table(corr.round(4).reset_index().rename(columns={'index': 'predictor'}), 'interpretation_predictor_correlations')

# dependence plot (supplementary figure)
fig, ax = plt.subplots(figsize=(W1, 2.9)); cols = GCOL
for gname in cols:
    phi, tg = shap_store[('GBM (5 predictors)', gname)]
    ax.scatter(np.log10(tg.theta), phi[:, 0], s=12, marker=GMRK[gname], facecolor=GCOL[gname], edgecolor=GEDGE[gname], linewidth=0.5, label=gname, zorder=3 if gname.endswith('mod') else 2)
ax.axhline(0, color='k', lw=0.6); ax.set_xlabel(r'$\log_{10}\theta$'); ax.set_ylabel(r'Shapley value of $\theta$ ($\log_{10}\Phi$ units)'); ax.legend(loc='upper left', handletextpad=0.2)
ax.margins(0.05); plt.tight_layout(); save_fig(fig, 'figS01_shapley_dependence')

# ---- sensitivity analyses ------------------------------------------------------------------------------------------------------
rngS = np.random.default_rng(SEED + 7); BS = CONFIG['sens']['boot']
def off_est(x, y, m, B=0):
    def fit(ix): X_ = np.column_stack([np.ones(len(ix)), x[ix], m[ix]]); return np.linalg.lstsq(X_, y[ix], rcond=None)[0][-1]
    est = fit(np.arange(len(y)))
    if B == 0: return est, (np.nan, np.nan)
    bs = [fit(rngS.integers(0, len(y), len(y))) for _ in range(B)]; return est, tuple(np.percentile(bs, [2.5, 97.5]))
rows = []
def add(variant, river, rel, est, lo=np.nan, hi=np.nan): rows.append(dict(variant=variant, river=river, relation=rel, offset=est, ci_low=lo, ci_high=hi))
for river, g_ in df.groupby('river'):
    m = (g_.period == 'mod').values.astype(float); lt = np.log10(g_.theta.values); y = g_.logphi.values; lq = np.log10(g_.Q.values); yq = np.log10(g_.Qb.values)
    e, (lo, hi) = off_est(lt, y, m, BS); add('Baseline', river, 'theta', e, lo, hi)
    e, (lo, hi) = off_est(lq, yq, m, BS); add('Baseline', river, 'Q', e, lo, hi)
    e, (lo, hi) = off_est(lt, g_.logphi_as_supplied.values, m, BS); add('Tons read as metric tons', river, 'theta', e, lo, hi)
    e, (lo, hi) = off_est(lq, np.log10(g_.Qb_as_supplied.values), m, BS); add('Tons read as metric tons', river, 'Q', e, lo, hi)
    for mult in (0.8, 1.2):                                              # systematic Manning-n error in the modern reconstruction (theta ~ n^2)
        e, (lo, hi) = off_est(lt + np.where(m == 1, 2 * np.log10(mult), 0), y, m, BS); add(f'Modern Manning n x{mult}', river, 'theta', e, lo, hi)
    dr = [off_est(lt + np.where(m == 1, 2 * np.log10(rngS.lognormal(0, CONFIG['sens']['mc_cv'], len(g_))), 0), y, m)[0] for _ in range(CONFIG['sens']['mc_draws'])]
    add('Random Manning n (CV 20%), median and 2.5-97.5% of draws', river, 'theta', np.median(dr), *np.percentile(dr, [2.5, 97.5]))
    X3 = np.column_stack([np.ones(len(y)), lt, m, (g_.d50mm.values >= 2).astype(float)])
    def f3(ix): return np.linalg.lstsq(X3[ix], y[ix], rcond=None)[0][2]
    bs = [f3(rngS.integers(0, len(y), len(y))) for _ in range(BS)]; add('Adjusted for sand/gravel class', river, 'theta', f3(np.arange(len(y))), *np.percentile(bs, [2.5, 97.5]))
    sand = g_.d50mm.values < 2; e, (lo, hi) = off_est(lt[sand], y[sand], m[sand], BS); add('Sand-mode samples only', river, 'theta', e, lo, hi)
    if river == 'Snake':
        co = ~sand; e, (lo, hi) = off_est(lt[co], y[co], m[co], BS); add('Gravel-mode samples only', river, 'theta', e, lo, hi)
    else:
        keep = ~((g_.Date == pd.Timestamp('2011-06-15')).values); e, (lo, hi) = off_est(lt[keep], y[keep], m[keep], BS); add('Without the Elwha-sampler sample', river, 'theta', e, lo, hi)
    for rel, xx, yy in [('theta', lt, y), ('Q', lq, yq)]:                # leave-one-year-out (modern years)
        est_ = [off_est(xx[(g_.yr != yr).values], yy[(g_.yr != yr).values], m[(g_.yr != yr).values])[0] for yr in sorted(g_[g_.yr >= 2008].yr.unique())]
        add('Leave-one-modern-year-out (min)', river, rel, min(est_)); add('Leave-one-modern-year-out (max)', river, rel, max(est_))
SENS = pd.DataFrame(rows); save_table(SENS.round(4), 'sensitivity_period_offset')
print('\nPeriod offset (modern minus historical, log10 units) under analysis variants'); print(SENS[SENS.relation == 'theta'].pivot(index='variant', columns='river', values='offset').round(2).to_string())

# Manning-n sensitivity of the transfer errors (modern theta scaled by n-multiplier^2)
rowsM = []
for mult in CONFIG['sens']['n_multipliers']:
    d_ = df.copy(); mo = d_.yr >= 2008; d_.loc[mo, 'theta'] = d_.loc[mo, 'theta'] * mult**2; d_.loc[mo, 'thetan'] = d_.loc[mo, 'thetan'] * mult**2
    for lab, a, b_ in [('A1 time', 'Snake-hist', 'Snake-mod'), ('A2 place', 'Snake-hist', 'Clearwater-hist'), ('A3 place+time', 'Snake-hist', 'Clearwater-mod')]:
        tr_, te_ = d_[d_.grp == a], d_[d_.grp == b_]
        for name in ['Lin: log theta', 'GBM (5 predictors)']:
            mt = metrics(te_.logphi.values, MODELS[name]().fit(tr_).predict(te_)); rowsM.append(dict(n_multiplier=mult, scenario=lab, model=name, RMSE=mt['RMSE'], bias=mt['bias']))
SM = pd.DataFrame(rowsM); save_table(SM.round(4), 'sensitivity_manning_transfer')
print('\nTransfer RMSE vs modern Manning-n multiplier'); print(SM.pivot_table(index=['model', 'scenario'], columns='n_multiplier', values='RMSE').round(2).to_string())

# calibration order: earliest k target samples (chronological) versus random draws
rowsC = []
for tname in ['Snake-mod', 'Clearwater-hist', 'Clearwater-mod']:
    tgt = S(tname).sort_values('Date').reset_index(drop=True)
    for mname in ['Lin: log theta', 'Rating curve']:
        if mname == 'Rating curve': p = rating_pred(rating_fit(src), tgt); y_ = np.log10(tgt.Qb.values)
        else: p = MODELS[mname]().fit(src).predict(tgt); y_ = tgt.logphi.values
        for k in (3, 5):
            if len(tgt) - k < 5: continue
            cal, ev = np.arange(k), np.arange(k, len(tgt)); sh_ = (y_[cal] - p[cal]).mean(); rr = []
            for _ in range(200):
                idx = rngS.permutation(len(tgt)); c_, e_ = idx[:k], idx[k:]; rr.append(rmse(p[e_] + (y_[c_] - p[c_]).mean() - y_[e_]))
            rowsC.append(dict(target=tname, model=mname, k=k, rmse_unadapted=rmse(p[ev] - y_[ev]), rmse_chronological=rmse(p[ev] + sh_ - y_[ev]), rmse_random_median=np.median(rr)))
SC_ = pd.DataFrame(rowsC); save_table(SC_.round(4), 'sensitivity_calibration_order'); print('\nCalibration order'); print(SC_.round(2).to_string(index=False))

# input-set sensitivity: XGBoost without any grain-size information, and with theta only
class TreeQb:
    def fit(self, d, w=None): self.m = make_gbm(); self.m.fit(d[['Q', 'W', 'D', 'V', 'S']].values, np.log10(d.Qb.values)); return self
    def predict(self, d): return self.m.predict(d[['Q', 'W', 'D', 'V', 'S']].values)
class TreeTheta:
    def fit(self, d, w=None): self.m = make_gbm(); self.m.fit(np.log10(d[['theta']].values), d.logphi.values); return self
    def predict(self, d): return self.m.predict(np.log10(d[['theta']].values))
rowsI = []
for label, tr_, te_ in scen[:5]:
    for name, mdl_, y_ in [('XGBoost, no grain size (Q, W, D, V, S)', TreeQb(), np.log10(te_.Qb.values)), ('XGBoost, theta only', TreeTheta(), te_.logphi.values)]:
        rowsI.append({'scenario': label, 'model': name, **metrics(y_, mdl_.fit(tr_).predict(te_))})
IS = pd.DataFrame(rowsI); save_table(IS.round(5), 'sensitivity_input_sets'); print('\nInput-set sensitivity'); print(IS[['scenario', 'model', 'RMSE', 'bias']].round(2).to_string(index=False))

# ---- Figure 6: (a) Shapley attribution, (b) robustness of the period offset ----
fig, ax = plt.subplots(1, 2, figsize=(W2, 3.4), gridspec_kw={'width_ratios': [1, 1.15]})
w_ = 0.2
for i, gname in enumerate(['Snake-hist', 'Snake-mod', 'Clearwater-hist', 'Clearwater-mod']):
    d_ = SH[(SH.model == 'GBM (5 predictors)') & (SH.group == gname)].set_index('feature').loc[FEATS]
    ax[0].bar(np.arange(5) + (i - 1.5) * w_, d_.mean_abs_shapley.values, w_, label=gname, color=GCOL[gname], edgecolor=GEDGE[gname], linewidth=0.5,
              hatch='//////' if gname.endswith('mod') else None)
ax[0].set_xticks(range(5)); ax[0].set_xticklabels([FLAB[f] for f in FEATS]); ax[0].set_ylabel(r'Mean |Shapley value| ($\log_{10}\Phi$ units)')
ax[0].set_title('XGBoost (fixed), source Snake-hist'); ax[0].legend(loc='upper right'); panel_tag(ax[0], 'a', dx=-0.2)
sel = ['Baseline', 'Tons read as metric tons', 'Modern Manning n x0.8', 'Modern Manning n x1.2', 'Random Manning n (CV 20%), median and 2.5-97.5% of draws',
       'Adjusted for sand/gravel class', 'Sand-mode samples only', 'Without the Elwha-sampler sample', 'Gravel-mode samples only']
lab_ = {'Random Manning n (CV 20%), median and 2.5-97.5% of draws': 'Random Manning $n$ (CV 20%)', 'Modern Manning n x0.8': 'Modern Manning $n$ \u00d7 0.8', 'Modern Manning n x1.2': 'Modern Manning $n$ \u00d7 1.2',
        'Adjusted for sand/gravel class': 'Adjusted for sand/gravel mode', 'Without the Elwha-sampler sample': 'Without Elwha-sampler sample',
        'Sand-mode samples only': 'Sand-mode samples only', 'Gravel-mode samples only': 'Gravel-mode samples only (Snake)'}
yt = []; ylab = []; k_ = 0
for variant in sel:
    for river, colr, dy in [('Snake', RCOL['Snake'], -0.15), ('Clearwater', RCOL['Clearwater'], 0.15)]:
        r_ = SENS[(SENS.variant == variant) & (SENS.river == river) & (SENS.relation == 'theta')]
        if r_.empty: continue
        r_ = r_.iloc[0]; ax[1].errorbar(r_.offset, k_ + dy, xerr=[[r_.offset - r_.ci_low], [r_.ci_high - r_.offset]] if not np.isnan(r_.ci_low) else None, fmt='o' if river == 'Snake' else 's', color=colr, ms=3.5, capsize=1.5, elinewidth=0.8, label=f'{river} River' if k_ == 0 else None)
    yt.append(k_); ylab.append(lab_.get(variant, variant)); k_ += 1
ax[1].axvline(0, color='k', lw=0.6); ax[1].set_yticks(yt); ax[1].set_yticklabels(ylab); ax[1].invert_yaxis(); ax[1].set_xlim(right=0.08)
ax[1].set_xlabel('Offset, 2008–2011 minus 1972–1979\n' + r'($\log_{10}\Phi$ at equal $\theta$)'); ax[1].set_title('Robustness of the period offset')
ax[1].set_ylim(len(yt) - 0.4, -1.5); ax[1].legend(loc='upper center', ncol=2, handletextpad=0.2, columnspacing=1.0); ax[1].tick_params(axis='y', length=0); panel_tag(ax[1], 'b', dx=-0.62)
plt.tight_layout(w_pad=1.5); save_fig(fig, 'fig06_interpretation_sensitivity')
# ===== CELL 10 | Hydroclimatic figures and year-level association (needs CELL 7 with run_climate=True) =====
# Year-level analysis avoids pseudo-replication: prev_peak, wy_peak and ct take one value per water year.
if CONFIG['run_climate']:
    fig, ax = plt.subplots(2, 2, figsize=(W2, 4.3), sharex=True)
    for j, rv in enumerate(['Snake', 'Clearwater']):
        a_ = ann[rv]; years = df[df.river == rv].yr.unique()
        for i, (c, lab) in enumerate([('peak', 'Annual peak discharge\n(m$^3$ s$^{-1}$)'), ('ct', 'Centre-of-mass timing\n(days after 1 October)')]):
            for y in years: ax[i, j].axvspan(y - 0.5, y + 0.5, color='#9ecae1', alpha=0.5, lw=0, zorder=0)   # water years with bed-load samples
            ax[i, j].plot(a_.index, a_[c], 'o-', ms=2.5, lw=0.6, color='#4d4d4d', zorder=2)
            sl, ic = theilslopes(a_[c], a_.index)[:2]; ax[i, j].plot(a_.index, ic + sl * a_.index, '-', color='#cb181d', lw=1.3, zorder=3)
            if j == 0: ax[i, j].set_ylabel(lab)
            if i == 0: ax[i, j].set_title(f'{rv} River')
            panel_tag(ax[i, j], 'abcd'[2 * i + j], dx=-0.2 if j == 0 else -0.13)
    for a_ in ax[1]: a_.set_xlabel('Water year')
    plt.tight_layout(h_pad=1.0, w_pad=1.5); save_fig(fig, 'fig07_hydroclimatic_trends')

    yr_tab = (dfc.groupby(['river', 'period', 'yr'])
                 .agg(n=('resid', 'size'), mean_resid=('resid', 'mean'), prev_peak=('prev_peak', 'first'), wy_peak=('wy_peak', 'first'),
                      ct=('ct', 'first'), q30=('q30', 'mean'), flow_pct=('flow_pct_for_season', 'mean')).reset_index())
    save_table(yr_tab.round(4), 'climate_year_level_table')
    modern = yr_tab[yr_tab.period == 'mod']; rows = []
    for c in ['prev_peak', 'wy_peak', 'ct', 'q30', 'flow_pct']:
        rho, p = spearmanr(modern[c], modern.mean_resid)
        rows.append(dict(scope=f'modern river-years (n={len(modern)})', covariate=c, spearman_rho=rho, p_value=p))
    for (rv, per), g_ in yr_tab.groupby(['river', 'period']):
        rho, p = spearmanr(g_.prev_peak, g_.mean_resid)
        rows.append(dict(scope=f'{rv}-{per} (n={len(g_)} years)', covariate='prev_peak', spearman_rho=rho, p_value=p))
    yl = pd.DataFrame(rows); print(yl.round(3).to_string(index=False)); save_table(yl.round(4), 'climate_year_level_association')

    # out-of-sample check of the previous-peak association: leave one river-year out; permutation test of the year-level correlation
    ms_ = dfc[dfc.period == 'mod'].copy(); ms_['key'] = ms_.river + '-' + ms_.yr.astype(str); ms_['lp'] = np.log10(ms_.prev_peak)
    errs = {'Constant shift': [], 'Constant shift + log previous peak': [], 'River-specific shift': [], 'River-specific shift + log previous peak': []}
    for k_ in ms_.key.unique():
        tr_, te_ = ms_[ms_.key != k_], ms_[ms_.key == k_]; y_ = tr_.resid.values; rv_ = te_.river.iloc[0]
        errs['Constant shift'].append(te_.resid.values - y_.mean())
        b1 = np.linalg.lstsq(np.column_stack([np.ones(len(tr_)), tr_.lp]), y_, rcond=None)[0]
        errs['Constant shift + log previous peak'].append(te_.resid.values - (b1[0] + b1[1] * te_.lp.values))
        errs['River-specific shift'].append(te_.resid.values - tr_[tr_.river == rv_].resid.mean())
        b2 = np.linalg.lstsq(np.column_stack([np.ones(len(tr_)), (tr_.river == 'Snake').astype(float), tr_.lp]), y_, rcond=None)[0]
        errs['River-specific shift + log previous peak'].append(te_.resid.values - (b2[0] + b2[1] * float(rv_ == 'Snake') + b2[2] * te_.lp.values))
    loyo = pd.DataFrame([{'model': k_, 'rmse_leave_one_river_year_out': float(np.sqrt(np.mean(np.concatenate(v) ** 2))), 'n_samples': int(len(np.concatenate(v)))} for k_, v in errs.items()])
    print(loyo.round(3).to_string(index=False)); save_table(loyo.round(5), 'climate_loyo_previous_peak')
    kk = ms_.groupby('key').agg(r=('resid', 'mean'), p=('prev_peak', 'first')); rho_obs = spearmanr(kk.p, kk.r)[0]
    rp = np.random.default_rng(SEED); perm = [spearmanr(kk.p, rp.permutation(kk.r.values))[0] for _ in range(20000)]
    pperm = pd.DataFrame([{'spearman_rho': rho_obs, 'p_permutation_two_sided': float(np.mean(np.abs(perm) >= abs(rho_obs))), 'n_river_years': int(len(kk)), 'n_permutations': 20000}])
    print(pperm.round(4).to_string(index=False)); save_table(pperm.round(5), 'climate_previous_peak_permutation')

    # ---- decomposition: how much of the change in bed-load yield can the change of flow regime explain? ----
    # Yield = sum over days of the rating curve (log10 Qb ~ log10 Q) applied to daily mean discharge, restricted to the discharge range covered by the samples.
    # Total ratio T = F x R, with F = flow-regime part (modern flows, historical rating / historical flows, historical rating)
    # and R = rating part (modern rating / historical rating, both on modern flows).
    rngD = np.random.default_rng(SEED + 11); dec_rows = []; dec_boot = {}
    def rating_b(g_): return np.polyfit(np.log10(g_.Q), np.log10(g_.Qb), 1)
    for river in ['Snake', 'Clearwater']:
        q = daily[river]; wy = q.index.year + (q.index.month >= 10); g_ = df[df.river == river]
        hist_, mod_ = g_[g_.period == 'hist'], g_[g_.period == 'mod']; lo, hi = g_.Q.min(), g_.Q.max()
        full = [y for y in sorted(g_.yr.unique()) if (wy == y).sum() >= 330]
        hy, my = [y for y in full if y <= CONFIG['hist_last_year']], [y for y in full if y > CONFIG['hist_last_year']]
        def yld(qs, b):
            qs = qs[(qs >= lo) & (qs <= hi)]; return float((10 ** np.polyval(b, np.log10(qs.values)) * 86400).sum() / 1e6)      # kt per water year
        def parts(bh, bm):
            Yhh = np.mean([yld(q[wy == y], bh) for y in hy]); Ymh = np.mean([yld(q[wy == y], bh) for y in my]); Ymm = np.mean([yld(q[wy == y], bm) for y in my])
            return Yhh, Ymh, Ymm
        bh, bm = rating_b(hist_), rating_b(mod_); Yhh, Ymh, Ymm = parts(bh, bm)
        bs = []
        for _ in range(CONFIG['sens']['boot']):
            a_, b_, c_ = parts(rating_b(hist_.iloc[rngD.integers(0, len(hist_), len(hist_))]), rating_b(mod_.iloc[rngD.integers(0, len(mod_), len(mod_))])); bs.append((c_ / a_, b_ / a_, c_ / b_))
        bs = np.array(bs); dec_boot[river] = bs
        for k_, (name, est) in enumerate([('Total (modern / historical)', Ymm / Yhh), ('Flow-regime part (modern flows, historical rating)', Ymh / Yhh), ('Rating part (modern / historical rating)', Ymm / Ymh)]):
            dec_rows.append(dict(river=river, component=name, ratio=est, p05=np.percentile(bs[:, k_], 5), p95=np.percentile(bs[:, k_], 95),
                                 mean_yield_hist_kt=Yhh, mean_yield_modern_kt=Ymm, n_hist_years=len(hy), n_modern_years=len(my), q_min=lo, q_max=hi))
    DEC = pd.DataFrame(dec_rows); print(DEC.round(3).to_string(index=False)); save_table(DEC.round(5), 'climate_decomposition')

    fig, ax = plt.subplots(1, 2, figsize=(W2, 3.2), gridspec_kw={'width_ratios': [1, 1]})
    yt_g = yr_tab.assign(grp=yr_tab.river + '-' + yr_tab.period)
    for gname in ['Snake-hist', 'Snake-mod', 'Clearwater-hist', 'Clearwater-mod']:
        g_ = yt_g[yt_g.grp == gname]
        ax[0].scatter(g_.prev_peak, g_.mean_resid, s=8 + 3 * g_.n, marker=GMRK[gname], facecolor=GCOL[gname], edgecolor=GEDGE[gname], linewidth=0.6, label=gname, zorder=3)
    ax[0].axhline(0, color='k', lw=0.6); ax[0].set_xlabel(r'Previous water-year peak discharge (m$^3$ s$^{-1}$)')
    ax[0].set_ylabel(r'Mean residual ($\log_{10}\Phi$, observed $-$ predicted)'); ax[0].legend(loc='upper right', handletextpad=0.2, markerscale=0.8)
    ax[0].set_title('Residual versus previous-year peak'); ax[0].margins(0.06); panel_tag(ax[0], 'a', dx=-0.2)
    ypos = 0; yt = []; yl_ = []
    for river, colr in [('Snake', RCOL['Snake']), ('Clearwater', RCOL['Clearwater'])]:
        for comp, short in [('Total (modern / historical)', 'total'), ('Flow-regime part (modern flows, historical rating)', 'flow regime'), ('Rating part (modern / historical rating)', 'rating')]:
            r_ = DEC[(DEC.river == river) & (DEC.component == comp)].iloc[0]
            ax[1].errorbar(r_.ratio, ypos, xerr=[[r_.ratio - r_.p05], [r_.p95 - r_.ratio]], fmt='o' if river == 'Snake' else 's', color=colr, capsize=1.5, ms=3.5, elinewidth=0.8); yt.append(ypos); yl_.append(f'{river}: {short}'); ypos += 1
        ypos += 0.6
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    ax[1].axvline(1, color='k', lw=0.6); ax[1].set_xscale('log'); ax[1].set_xlim(0.08, 1.6)
    ax[1].xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1])); ax[1].xaxis.set_major_formatter(FixedFormatter(['0.1', '0.2', '0.5', '1']))
    ax[1].xaxis.set_minor_locator(NullLocator())
    ax[1].set_yticks(yt); ax[1].set_yticklabels(yl_); ax[1].invert_yaxis(); ax[1].tick_params(axis='y', length=0)
    ax[1].set_xlabel('Yield ratio, 2008\u20132011 / 1972\u20131979 (90% interval)'); ax[1].set_title('Change in mean annual bed-load yield')
    panel_tag(ax[1], 'b', dx=-0.4)
    plt.tight_layout(w_pad=1.5); save_fig(fig, 'fig08_residual_and_decomposition')
else:
    print('Skipped (CONFIG["run_climate"] = False).')
# ===== CELL 11 | Finalise: README, file manifest (SHA-256), zip, download =====
readme = f'''PART 1 - TRANSFERABILITY ANALYSIS (bed-load ML)  |  run created (UTC): {env["created_utc"]}

CONTENTS
  config/config.json        all parameters of this run (seed, hyper-parameters, experiment settings)
  config/environment.json   Python / package versions, platform, SHA-256 of the input data file
  figures/                  fig01..fig08 and figS01 (numbered as in the manuscript) as PNG (600 dpi) and PDF
  tables/                   every table as CSV (data_clean, audit, reconstruction, period_offset, experimentA_*, experimentB_*)
  logs/run_log.txt          everything printed during the run
  logs/pip_freeze.txt       full package list
  MANIFEST.csv              every file with size and SHA-256

HOW TO REPRODUCE
  1. Use the same data file, data/DataMM.csv (check SHA-256 in config/environment.json: {env["data_sha256"][:16]}...).
  2. Run the notebook cells 1-11 in order with the same CONFIG (seed = {SEED}).
  3. Compare MANIFEST.csv hashes of the CSV tables. Package versions are in config/environment.json;
     the model is {"XGBoost " + env["xgboost"] if HAS_XGB else "the sklearn GradientBoostingRegressor fallback"}.
'''
open(f'{OUT}/README.txt', 'w').write(readme)

_LOG.flush()
files_ = []
for root, _, fs in os.walk(OUT):
    for f in sorted(fs):
        if f == 'MANIFEST.csv': continue
        p = os.path.join(root, f); files_.append(dict(file=os.path.relpath(p, OUT), bytes=os.path.getsize(p), sha256=sha256(p)))
pd.DataFrame(files_).sort_values('file').to_csv(f'{OUT}/MANIFEST.csv', index=False)

ZIP = f'{OUT}.zip'
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk(OUT):
        for f in sorted(fs):
            p = os.path.join(root, f); z.write(p, arcname=os.path.join(os.path.basename(OUT), os.path.relpath(p, OUT)))
print(f'\nDone. {len(files_) + 1} files -> {ZIP} ({os.path.getsize(ZIP)/1024:.0f} KB)')
for r_ in sorted(files_, key=lambda r: r['file']): print('  ', r_['file'])
try:
    from google.colab import files as colab_files
    colab_files.download(ZIP)
except ImportError:
    pass
