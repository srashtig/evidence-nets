import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
rng = np.random.default_rng()
from scipy.special import erf
from scipy.stats import uniform, loguniform
from scipy.optimize import minimize
import nautilus

SNR_threshold = 8.
    
def waveform_standard(t, A, sig):
    s = np.sin(100. * t)
    g = np.exp(-0.5 * (t / sig)**2.0)
    return A * s * g
    
def waveform_exotic(t, A, sig, tau):
    s = np.sin(100. * t)
    g = np.exp(-0.5 * (t / sig)**2.0)
    r = (t > 0) * np.exp(-t.clip(0,None) / tau) + (t <= 0)
    return A * s * g * r
    
def generate_signal(params, waveform_generator, duration=None, fs=1024.0):
    if duration is None: duration = 10 * params[1] # 10 sigma duration
    t = np.arange(0, duration + 1. / fs, 1. / fs) - duration * 0.5
    h = waveform_generator(t, *params)
    n = rng.normal(0, 1, len(t))
    d = h + n
    return t, d, h, n

def inner_product(a, b):
    # a and b are assumed to be at the same sample times
    # white noise with unit standard deviation
    return np.sum(a * b)

def optimal_SNR(params, waveform_generator, fs=1024.0):
    duration = 10 * params[1] # 10 sigma duration
    t = np.arange(0, duration + 1. / fs, 1. / fs) - duration * 0.5
    h = waveform_generator(t, *params)
    return inner_product(h, h)**0.5

def optimal_SNR_fast(params, fs=1024.0):
    if len(params) == 2: A, sig = params
    else: A, sig, tau = params
    dominant = A * (0.5 * np.pi**0.5 * sig * fs)**0.5
    exp_factor = np.exp(-4 * (50. * sig)**2.0)
    standard_SNR = dominant * (1 - exp_factor)**0.5
    if len(params) == 2: return standard_SNR

    # this one is only correct up to 10%
    ratio = sig / tau
    exp_factor2 = np.exp((0.5 * ratio**2.0).clip(None,3))
    cos_factor = np.cos(-200. * ratio)
    sqrt_factor = 1 - exp_factor * cos_factor - erf(ratio)
    exotic_SNR = 0.5 * dominant * exp_factor2 * sqrt_factor.clip(0,None)**0.5
    return 2**-0.5 * (standard_SNR + 0.84 * exotic_SNR)

def matched_filter(t, d, params, waveform_generator):
    h = waveform_generator(t, *params)
    dh = inner_product(d, h)
    hh = inner_product(h, h)
    return dh / hh**0.5

def log_likelihood(t, d, params, waveform_generator, SNR_threshold=SNR_threshold):
    h = waveform_generator(t, *params)
    # return -0.5 * inner_product(d-h, d-h, 1. / (t[1] - t[0]))
    hh = inner_product(h, h)
    if hh < SNR_threshold**2.0: return -np.inf
    dh = inner_product(d, h)
    return dh - 0.5 * hh

def maximum_likelihood_fit(t, d, params0, waveform_generator, prior=None, return_cov=False):
    if prior is not None:
        low = prior.low
        high = prior.high
    else:
        low = np.array(params0) * 0
        high = low + np.inf

    def loss(params):
        for i,p in enumerate(params):
            if p >= high[i] or p <= low[i]: return np.inf
        return -log_likelihood(t, d, params, waveform_generator)

    with np.errstate(invalid='ignore'):
        soln = minimize(loss, params0)
    if not return_cov: return soln.x, -soln.fun
    else: return soln.x, -soln.fun, soln.hess_inv

def fitting_factor_data(t, d, params0, waveform_generator, prior):
    dd = inner_product(d, d)

    if prior is not None:
        low = prior.low
        high = prior.high
    else:
        low = np.array(params0) * 0
        high = low + np.inf

    def loss(params):
        for i,p in enumerate(params):
            if p >= high[i] or p <= low[i]: return np.inf
        h = waveform_generator(t, *params)
        dh = inner_product(d, h)
        hh = inner_product(h, h)
        return -dh / hh**0.5

    with np.errstate(invalid='ignore'):
        soln = minimize(loss, params0)
    FF = -soln.fun / dd**0.5
    return FF, soln.x

def fitting_factor(params_exotic, prior_standard, fs=1024.0):
    duration = 10 * params_exotic[1] # 10 sigma duration
    t = np.arange(0, duration + 1. / fs, 1. / fs) - duration * 0.5
    h_exotic = waveform_exotic(t, *params_exotic)
    return fitting_factor_data(t, h_exotic, params_exotic[:-1], waveform_standard, prior_standard)

def Fisher_covariance(t, d, p_ML, wf, dx=1e-5):
    lnL_ML = log_likelihood(t, d, p_ML, wf)
    
    Fisher = np.zeros((len(p_ML), len(p_ML)))
    for i in range(len(p_ML)):
        for j in range(len(p_ML)):
            if i == j:
                pl, pr = p_ML.copy(), p_ML.copy()
                pl[i] = pl[i] - dx
                pr[i] = pr[i] + dx
                Fisher[i,j] = log_likelihood(t, d, pr, wf) + log_likelihood(t, d, pl, wf) - 2 * lnL_ML
            else:
                px, py, pxy = p_ML.copy(), p_ML.copy(), p_ML.copy()
                px[i] = px[i] + dx
                py[j] = py[j] + dx
                pxy[i] = pxy[i] + dx
                pxy[j] = pxy[j] + dx
                Fisher[i,j] = log_likelihood(t, d, pxy, wf) + lnL_ML - log_likelihood(t, d, px, wf) - log_likelihood(t, d, py, wf)

    Fisher = -Fisher / dx**2.0
    return np.linalg.inv(Fisher)

class Prior:
    def __init__(self, low, high, distributions):
        self.low = low
        self.high = high
        self.distributions = distributions

    def sample(self, N=1):
        s = []
        for i in range(len(self.low)):
            if self.distributions[i] == 'U':
                s.append(rng.uniform(self.low[i], self.high[i], N))
            if self.distributions[i] == 'LU':
                s.append(np.exp(rng.uniform(np.log(self.low[i]), np.log(self.high[i]), N)))
        return np.vstack(s).T

    def pdf(self, x):
        if x.ndim == 1: x = x.reshape(1,-1)
        p = np.ones((len(x)))
        for i in range(len(self.low)):
            p = p * (x[:,i] >= self.low[i]) * (x[:,i] <= self.high[i])
            if self.distributions[i] == 'U':
                p = p / (self.high[i] - self.low[i])
            if self.distributions[i] == 'LU':
                p = p / (np.log(self.high[i]) - np.log(self.low[i])) / x[:,i]
        return p

    def logpdf(self, x): return np.log(self.pdf(p))

    def to_nautilus_prior(self):
        p = nautilus.Prior()
        for i in range(len(self.low)):
            if self.distributions[i] == 'U':
                p.add_parameter(f'p{i}', dist=(self.low[i], self.high[i]))
            if self.distributions[i] == 'LU':
                p.add_parameter(f'p{i}', dist=loguniform(a=self.low[i], b=self.high[i]))
        return p

prior_standard = Prior([1e-2, 1e-1], [1e1, 1e1], ['LU', 'LU'])
prior_exotic = Prior([1e-2, 1e-1, 1e-1], [1e1, 1e1, 1e1], ['LU', 'LU', 'LU'])

def make_loglike(t, d, waveform_generator):
    def loglike(theta):
        params = [theta[f'p{i}'] for i in range(len(theta.keys()))]
        return log_likelihood(t, d, params, waveform_generator)
    return loglike

def injection_recovery(injection_model, params=None, SNR=None, SNR_threshold=SNR_threshold, verbose=False):
    if injection_model == 'GR':
        prior = prior_standard
        waveform_generator = waveform_standard
        if params is not None: assert len(params) == 2
    else:
        prior = prior_exotic
        waveform_generator = waveform_exotic
        if params is not None: assert len(params) == 3
        
    if params is None:
        if SNR_threshold is not None:
            if SNR is not None: assert SNR >= SNR_threshold
            rho_opt = 0
            while rho_opt < SNR_threshold:
                params = prior.sample()[0,:]
                rho_opt = optimal_SNR(params, waveform_generator)
                if SNR is not None:
                    params[0] = params[0] / rho_opt * SNR
                    rho_opt = SNR
    else:
        rho_opt = optimal_SNR(params, waveform_generator)
    
    t, d, _, _ = generate_signal(params, waveform_generator)

    sampler = nautilus.Sampler(prior_standard.to_nautilus_prior(),
                               make_loglike(t, d, waveform_standard),
                               n_live=1024)
    sampler.run(verbose=verbose)
    evidence_standard = sampler.log_z
    samples_standard = sampler.posterior(equal_weight=True)[0]
    
    sampler = nautilus.Sampler(prior_exotic.to_nautilus_prior(),
                               make_loglike(t, d, waveform_exotic),
                               n_live=1024)
    sampler.run(verbose=verbose)
    evidence_exotic = sampler.log_z
    samples_exotic = sampler.posterior(equal_weight=True)[0]

    return params, rho_opt, t, d, evidence_standard, evidence_exotic, samples_standard, samples_exotic
