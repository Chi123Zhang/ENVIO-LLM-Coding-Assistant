"""H5 count likelihood with optional joint county-year count constraints."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

from .engine import AuditError
from .h3_sources import mortality

NYC_FIPS = ('36005', '36047', '36061', '36081')
YEARS = ('2020', '2021', '2022')


def count_bounds(value):
    if str(value).strip() == 'Suppressed':
        return 1, 9
    number = pd.to_numeric(value, errors='coerce')
    if pd.isna(number) or not np.isfinite(number) or number < 0 or number % 1:
        raise AuditError('CDC Counts must be exact nonnegative integers or marked Suppressed.')
    return int(number), int(number)


def load_annual(source, counties):
    annual = mortality(source, 'Year Code', r'\d{4}', ['Population', 'Deaths'])
    annual['year'] = annual['Year Code'].astype(str)
    annual = annual[annual.year.isin(YEARS) & annual.county.isin(counties)].copy()
    annual[['annual_lo', 'annual_hi']] = annual.Deaths.map(count_bounds).tolist()
    population = pd.to_numeric(annual.Population, errors='coerce')
    if len(annual) != 3 * len(counties) or not population.gt(0).all() or not np.isfinite(population).all():
        raise AuditError('H5 needs a positive annual population and one CDC record per study county and year, 2020–2022.')
    annual['population'] = population
    annual['rate_per_100k'] = (annual.annual_lo / population * 100000).where(annual.annual_lo == annual.annual_hi)
    return annual


def monthly_panel(source, annual, county):
    monthly = mortality(source, 'Month Code', r'\d{4}/(0[1-9]|1[0-2])', ['Deaths'])
    monthly['month'] = monthly['Month Code'].astype(str).str.replace('/', '-', regex=False)
    monthly['year'] = monthly.month.str[:4]
    monthly = monthly[monthly.year.isin(YEARS)].copy()
    nyc = monthly[monthly.fips.isin(NYC_FIPS)].copy()
    nyc['count'] = pd.to_numeric(nyc.Deaths, errors='coerce')
    if (len(nyc) != 144 or not nyc['count'].ge(0).all() or not nyc['count'].mod(1).eq(0).all()):
        raise AuditError('The monthly H5 model needs exact counts for Bronx, Kings, New York and Queens in all 36 months.')
    trend = nyc.groupby('month')['count'].sum()
    if not trend.gt(0).all():
        raise AuditError('The four-county monthly trend must be positive.')
    study = monthly[monthly.county.isin(county.county)].copy()
    study[['lo', 'hi']] = study.Deaths.map(count_bounds).tolist()
    study = study.merge(annual[['county', 'fips', 'year', 'population', 'annual_lo', 'annual_hi']],
                        on=['county', 'fips', 'year'], validate='many_to_one')
    study = study.merge(county[['county', 'approval_month', 'more_early']], on='county', validate='many_to_one')
    if (len(study) != 36 * len(county) or study.duplicated(['county', 'month']).any()
            or study.approval_month.isna().any()):
        raise AuditError('The monthly model needs 36 aligned months and a recorded approval month for each county.')
    if not study.more_early.any() or study.more_early.all():
        raise AuditError('H5 requires counties in both early-start groups.')
    study['trend_count'] = study.month.map(trend)
    study['after'] = study.month.gt(study.approval_month)
    study['interaction'] = study.after & study.more_early
    if not study.groupby('county').after.nunique().eq(2).all():
        raise AuditError('Each county needs both pre- and post-approval months.')
    return study.sort_values(['county', 'month']).rename(columns={'_source_row': 'monthly_source_row'})


def joint_log_probability(pmf, lower, upper):
    """Convolve interval-restricted (unnormalized) monthly masses."""
    total = np.array([1.])
    for month in pmf:
        total = np.convolve(total, month)
    return np.log(max(float(total[max(0, lower):upper + 1].sum()), np.finfo(float).tiny))


def _likelihood(panel, design, annual_constraints):
    left = panel.lo.to_numpy(dtype=int)
    right = panel.hi.to_numpy(dtype=int)
    support = left[:, None] + np.arange(9)
    valid = support <= right[:, None]
    factorial = gammaln(support + 1)
    offset = np.log(panel.population.to_numpy() / 100000)
    groups = []
    for (_, _), group in panel.groupby(['county', 'year'], sort=False):
        idx = panel.index.get_indexer(group.index)
        lo = int(group.annual_lo.iloc[0]) - int(left[idx].sum())
        hi = int(group.annual_hi.iloc[0]) - int(left[idx].sum())
        width = int((right[idx] - left[idx]).sum())
        if annual_constraints and (lo > width or hi < 0):
            raise AuditError('Monthly and annual count bounds conflict for at least one county-year.')
        if annual_constraints and (lo > 0 or hi < width):
            groups.append((idx[right[idx] > left[idx]], lo, hi))

    def neglog(theta):
        eta = np.clip(offset + design @ theta[:-1], -35, 35)
        log_size = -theta[-1]
        size = np.exp(log_size)
        log_total = np.logaddexp(log_size, eta)
        logpmf = (gammaln(support + size) - gammaln(size) - factorial
                  + size * (log_size - log_total[:, None])
                  + support * (eta - log_total)[:, None])
        logpmf = np.where(valid, logpmf, -np.inf)
        log_mass = logsumexp(logpmf, axis=1)
        log_likelihood = log_mass.sum()
        for idx, lo, hi in groups:
            scaled = np.exp(logpmf[idx] - log_mass[idx, None])
            log_likelihood += joint_log_probability(scaled, lo, hi)
        return -float(log_likelihood)

    return neglog, len(groups)


def observed_information(objective, theta, step=0.0005):
    """Central second differences at the fitted maximum."""
    directions = np.eye(len(theta)) * step
    center = objective(theta)
    hessian = np.empty((len(theta), len(theta)))
    for i, di in enumerate(directions):
        hessian[i, i] = (objective(theta + di) + objective(theta - di) - 2 * center) / step**2
        for j, dj in enumerate(directions[:i]):
            hessian[i, j] = hessian[j, i] = (
                objective(theta + di + dj) - objective(theta + di - dj)
                - objective(theta - di + dj) + objective(theta - di - dj)
            ) / (4 * step**2)
    return hessian


def fit_monthly(panel, *, annual_constraints=True):
    panel = panel.reset_index(drop=True)
    county_effects = pd.get_dummies(panel.county, dtype=float).to_numpy()
    log_trend = np.log(panel.trend_count)
    trend = (log_trend - log_trend.mean()) / log_trend.std(ddof=0)
    design = np.column_stack([county_effects, trend, panel.after.astype(float), panel.interaction.astype(float)])
    if not np.isfinite(design).all() or np.linalg.matrix_rank(design) < design.shape[1]:
        raise AuditError('The H5 model terms are not identifiable in these inputs.')
    objective, constrained_groups = _likelihood(panel, design, annual_constraints)
    start = np.zeros(design.shape[1] + 1)
    start[:county_effects.shape[1]] = np.log(max(panel.lo.mean(), 0.1) / (panel.population.mean() / 100000))
    start[-1] = -3.5
    fit = minimize(objective, start, method='L-BFGS-B', jac='3-point',
                   bounds=[(-25, 25)] * design.shape[1] + [(-9, 3)],
                   options={'ftol': 1e-12, 'gtol': 1e-5, 'maxiter': 350})
    if not fit.success or not np.isfinite(fit.fun) or np.linalg.norm(fit.jac[:-1], np.inf) > .01:
        raise AuditError('The H5 negative-binomial fit did not converge to a stable estimate.')
    boundary = not -8.99 < fit.x[-1] < 2.99
    # Conditional on the fitted dispersion bound when the likelihood is nearly Poisson.
    if boundary:
        information = observed_information(lambda beta: objective(np.r_[beta, fit.x[-1]]), fit.x[:-1])
    else:
        information = observed_information(objective, fit.x)
    if np.linalg.eigvalsh(information).min() <= 0:
        raise AuditError('The H5 fit did not yield positive-definite information for intervals.')
    inverse = np.linalg.inv(information)
    post, interaction = design.shape[1] - 2, design.shape[1] - 1
    output = []
    for label, coefficients in [('Fewer early starts, after/before', [post]),
                                ('More early starts, after/before', [post, interaction]),
                                ('H5 between groups, more/fewer', [interaction])]:
        contrast = np.zeros(len(inverse))
        contrast[coefficients] = 1
        beta = contrast @ fit.x[:len(contrast)]
        se = np.sqrt(contrast @ inverse @ contrast)
        output.append(dict(contrast=label, rate_ratio=np.exp(beta), lower_95=np.exp(beta-1.96*se),
                           upper_95=np.exp(beta+1.96*se), p_value=2*norm.sf(abs(beta/se))))
    return pd.DataFrame(output), dict(county_months=len(panel), counties=panel.county.nunique(),
        constrained_county_years=constrained_groups, log_likelihood=-float(fit.fun),
        alpha=float(np.exp(fit.x[-1])), conditional_on_boundary_dispersion=boundary)
