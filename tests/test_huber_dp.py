import math
import numpy as np
import pytest
from privacy.huber_dp import (local_loss_gradient, central_objective, federated_objective,
    fit_objective, validate_sites, joint_sensitivity, analytic_delta, calibrate_sigma)


def data(n=100, seed=8):
    rng = np.random.default_rng(seed)
    Z = np.column_stack([np.ones(n), rng.binomial(2,.3,n)/2, rng.uniform(-1,1,n)])
    y = rng.normal(0,.2,n)+Z[:,1]*.2
    return Z,y


def test_gradient():
    Z,y=data(); t=np.array([.02,.1,-.1]); h=1e-6
    f=lambda t: central_objective(t,Z,y,.25,.01)
    numeric=np.array([(f(t+h*e)[0]-f(t-h*e)[0])/(2*h) for e in np.eye(3)])
    np.testing.assert_allclose(f(t)[1],numeric,atol=1e-9)

@pytest.mark.parametrize('n',[729,2500,7500])
def test_federation(n):
    Z,y=data(n); sites=[(Z[i],y[i]) for i in np.array_split(np.arange(n),5)]
    assert validate_sites(sites,math.sqrt(3),3)==n
    a=fit_objective(lambda t:central_objective(t,Z,y,.25,.01),3)
    b=fit_objective(lambda t:federated_objective(t,sites,.25,.01),3)
    assert max(a.gradient_l2,b.gradient_l2)<=1e-8
    np.testing.assert_allclose(a.x,b.x,atol=1e-10)

@pytest.mark.parametrize('eps,expected',[(.5,6.63178476),(1,3.47710197),(2,1.83578294),(5,.80662469),(10,.44533896)])
def test_calibration(eps,expected):
    s=joint_sensitivity(729,3,.25,.01,math.sqrt(3),4.)
    sigma=calibrate_sigma(eps,1e-6,s)
    assert sigma==pytest.approx(expected,rel=1e-7)
    assert analytic_delta(eps,sigma,s)<=1e-6
    assert analytic_delta(eps,sigma*.99,s)>1e-6

@pytest.mark.parametrize('seed',range(10))
def test_neighbor_full_norm_bound(seed):
    Z,y=data(50,seed); Z2=Z.copy(); y2=y.copy()
    Z2[0]=[1,1,1]; y2[0]=-1
    a=fit_objective(lambda t:central_objective(t,Z,y,.25,.01),3)
    b=fit_objective(lambda t:central_objective(t,Z2,y2,.25,.01),3)
    bound=joint_sensitivity(50,1,.25,.01,math.sqrt(3),eta=1e-8 )
    assert np.linalg.norm(a.x-b.x)<=bound

def test_bounds():
    s=joint_sensitivity(729,3,.25,.01,math.sqrt(3),4.)
    assert s==pytest.approx(.8230452674897119)
    assert joint_sensitivity(729,3,.25,.01,math.sqrt(3),4.,1e-8)>s
    assert joint_sensitivity(729,1,.25,.01,math.sqrt(3),4.) * math.sqrt(3) == pytest.approx(s)
    with pytest.raises(TypeError): joint_sensitivity(729,3,.25,.01,math.sqrt(3),coordinate=True)
    with pytest.raises(ValueError): joint_sensitivity(0,3,.25,.01,1)
    with pytest.raises(ValueError): calibrate_sigma(1,1,1)
    Z,y=data(); Z[0,1]=2
    with pytest.raises(ValueError): validate_sites([(Z,y)],10,3)

def test_inaccurate_fit_rejected():
    with pytest.raises(RuntimeError): fit_objective(lambda t:(0.,np.ones(3)),3)
