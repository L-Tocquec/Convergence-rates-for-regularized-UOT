# Convergence rates for regularized unbalanced optimal transport

This repository contains the code used for the numerical experiments in the research paper "Convergence rates for regularized unbalanced optimal transport: the discrete case" (Nenna, Pegon, Tocquec, 2026).
The numerical experiments illustrate the convergence of regularized optimal transport plans and dual potentials as the regularization parameter tends to zero. The observed convergence rates
are compared with the theoretical predictions established in the paper. The primary purpose of these algorithms is to provide numerical illustrations of the theoretical results. We make no claim regarding their computational performance relative to state-of-the-art methods for solving regularized unbalanced optimal transport (UOT) problems.

## Python packages 
import numpy as np; import cvxpy as cp; import matplotlib.pyplot as plt

from scipy import sparse; from scipy.optimize import least_squares; from scipy.special import logsumexp; from tqdm.auto import tqdm

## AI disclosure

Parts of the code were developed with the assistance of OpenAI's ChatGPT Pro, particularly the implementation of the solver for the regularized dual problem.
