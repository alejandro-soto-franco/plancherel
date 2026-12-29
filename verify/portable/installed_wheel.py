"""Consumer-side executable checks; no physical GPU is presumed.

Run with a real installed wheel, on a Vulkan ICD selected by the caller.
The no-CUDA admission test does not require a Vulkan device.
"""
import argparse
from fractions import Fraction as F
from functools import lru_cache
import ctypes, importlib.metadata, random, sys
import numpy as np
import gpufft, plancherel


def atan_interval(q, terms=40):
    s=sum(((-1)**i * q**(2*i+1)/F(2*i+1) for i in range(terms)),F(0))
    nxt=(-1)**terms*q**(2*terms+1)/F(2*terms+1)
    return min(s,s+nxt),max(s,s+nxt)

a,b=atan_interval(F(1,5)); c,d=atan_interval(F(1,239))
pi_lo,pi_hi=16*a-4*d,16*b-4*c
scale=1<<96
pi_mid=F(int((pi_lo+pi_hi)*scale/2),scale)
pi_err=max(abs(pi_mid-pi_lo),abs(pi_mid-pi_hi))


@lru_cache(None)
def phase(n,r,sign):
    # |angle| <= pi, with rigorous absolute error after dyadic midpoint.
    v=F(2*(r%n),n)
    if v>1: v-=2
    t=sign*v*pi_mid
    sin=F(0);cos=F(0);sp=t;cp=F(1)
    for m in range(40):
        sin+=sp;cos+=cp
        sp=-sp*t*t/F((2*m+2)*(2*m+3))
        cp=-cp*t*t/F((2*m+1)*(2*m+2))
    # For these remaining Taylor terms the ratios are <= (pi/80)^2.
    # Alternating-tail bounds plus 1-Lipschitz dependence on angle.
    return cos,sin,max(abs(cp),abs(sp))+abs(v)*pi_err


def run_vulkan(expect_software=False):
    dev=plancherel.vulkan.Device(0)
    print("Vulkan adapter:",dev.adapter_name())
    if expect_software: assert "llvmpipe" in dev.adapter_name().lower() or "lavapipe" in dev.adapter_name().lower()
    rng=random.Random(4312)
    count=0;max_ratio=F(0)
    for n in (2,3,4,5,7,8,11,16,31):
        for batch in (1,2):
            samples=[(F(rng.randint(-7,7),8),F(rng.randint(-7,7),8)) for _ in range(n*batch)]
            x=np.asarray([complex(float(a),float(b)) for a,b in samples],dtype=np.complex64)
            original=x.copy()
            for sign,normalize in ((-1,False),(1,True)):
                direction="forward" if sign==-1 else "inverse"
                y=plancherel.fft.fft_1d_c2c(x,n,batch=batch,direction=direction,normalize=normalize,device=dev)
                assert y.dtype==np.complex64 and y.shape==x.shape and np.array_equal(x,original)
                divisor=n if normalize else 1
                for q in range(batch):
                    row=samples[q*n:(q+1)*n]
                    l1=sum(abs(a)+abs(b) for a,b in row)
                    tolerance=F(1,1<<20)*max(F(1),l1)/divisor
                    for k in range(n):
                        rr=F(0);ii=F(0);radius=F(0)
                        for j,(a,b) in enumerate(row):
                            c,s,e=phase(n,j*k,sign)
                            rr+=a*c-b*s;ii+=a*s+b*c
                            radius+=(abs(a)+abs(b))*e
                        rr/=divisor;ii/=divisor;radius/=divisor
                        z=y[q*n+k]
                        for actual,ref in ((float(z.real),rr),(float(z.imag),ii)):
                            err=abs(F(actual)-ref)
                            assert err<=radius+tolerance,(n,batch,k,direction,err,tolerance)
                            max_ratio=max(max_ratio,err/tolerance)
                        count+=1
    paths={line.split()[-1] for line in open("/proc/self/maps") if "libvulkan" in line}
    assert any("plancherel.libs/libvulkan-" in p for p in paths),paths
    assert not any("/libvulkan.so." in p for p in paths),paths
    print("Vulkan mapped loader/driver objects:",sorted(paths))
    print(f"Vulkan installed-wheel C2C rational enclosure checks: {count} complex outputs; max error/tolerance={float(max_ratio):.8g}")
    # Rejected lengths/dtypes must not be accepted.
    for fn in (lambda:plancherel.fft.fft_1d_c2c(np.ones(3,dtype=np.complex64),2,device=dev),
               lambda:plancherel.fft.fft_1d_c2c(np.ones(2,dtype=np.float32),2,device=dev)):
        try:fn()
        except (TypeError,ValueError):pass
        else:raise AssertionError("invalid input accepted")


def no_cuda(expected_version="1.0.1"):
    assert importlib.metadata.version("gpufft")==importlib.metadata.version("plancherel")==expected_version
    assert plancherel.version()==gpufft.version()==expected_version
    assert plancherel.cuda.Device is gpufft.cuda.Device
    assert plancherel.vulkan.Device is gpufft.vulkan.Device
    assert plancherel.fft.fft_1d_c2c is gpufft.fft.fft_1d_c2c
    try:plancherel.cuda.Device(0)
    except ValueError as e:
        assert "CUDA backend unavailable" in str(e) and "libcudart.so.13" in str(e),str(e)
        print("Missing CUDA fails only at CUDA device construction:",e)
    else:raise AssertionError("unexpected CUDA device")
    libc=ctypes.CDLL("libc.so.6")
    libc.gnu_get_libc_version.restype=ctypes.c_char_p
    print("Consumer glibc",libc.gnu_get_libc_version().decode(), "Python",sys.version.split()[0])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--expected-version",default="1.0.1")
    p.add_argument("--vulkan",action="store_true")
    p.add_argument("--expect-software",action="store_true")
    args=p.parse_args()
    no_cuda(args.expected_version)
    if args.vulkan:run_vulkan(args.expect_software)
