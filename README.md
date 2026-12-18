# Convergence rate of regularized unbalanced optimal transport

Numerical experiments accompanying "Convergence rates for regularized unbalanced optimal transport: the discrete case", by Luca Nenna, Paul Pegon and
Louis Tocquec (arXiv:2507.07917). 
The experiments track the convergence of transport plans and dual potentials as the entropic regularization parameter ε tends to zero.
They compare the observed convergence rates with the theoretical predictions. We make no claims about solver performance relative to state-of-the art methods. 

## Implementation 
uot.py contains the data generators, solvers and plotting functions. 

## AI disclosure 
Parts of the code were developed with the assistance of OpenAI’s ChatGPT Pro, particularly the regularized dual solver. ChatGPT also assisted with the
experiment script, documentation and numerical checks
