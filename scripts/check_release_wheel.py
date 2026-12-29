"""Validate wheel identity and layout before a manual coordinated publish."""
import argparse,email,pathlib,re,zipfile

def gate(ok,msg):
    if not ok: raise ValueError(msg)

def validate(path,distribution,version):
    gate(distribution in ("plancherel","gpufft"),"unknown distribution")
    gate(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+",version),"exact release version")
    with zipfile.ZipFile(path) as wheel:
        names=wheel.namelist()
        gate(len(names)==len(set(names)),"duplicate zip entry")
        base=f"{distribution}-{version}.dist-info/"
        meta=email.message_from_bytes(wheel.read(base+"METADATA"))
        tags=email.message_from_bytes(wheel.read(base+"WHEEL"))
        gate(meta["Name"]==distribution and meta["Version"]==version,"wheel identity")
        if distribution=="gpufft":
            gate(path.name==f"gpufft-{version}-py3-none-any.whl","compatibility filename")
            gate(tags.get_all("Tag")==["py3-none-any"] and tags["Root-Is-Purelib"]=="true","compatibility tag")
            gate(not any(n.endswith(".so") or n.startswith("plancherel/") for n in names),"legacy native payload or overlap")
            gate(all("gpufft/"+n+".py" in names for n in ("__init__","fft","vulkan","cuda","_native")),"compatibility module missing")
            gate(f"plancherel=={version}" in [x.replace(" ","") for x in meta.get_all("Requires-Dist",[])],"compatibility pin")
        else:
            gate(path.name==f"plancherel-{version}-cp310-abi3-manylinux_2_28_x86_64.whl","primary portable filename")
            gate("cp310-abi3-manylinux_2_28_x86_64" in tags.get_all("Tag",[]) and tags["Root-Is-Purelib"]=="false","primary portable tag")
            gate("plancherel/_native.abi3.so" in names and all("plancherel/"+n+".py" in names for n in ("__init__","fft","vulkan","cuda")),"native/public wrapper missing")
            gate(not any(n.startswith("gpufft/") for n in names),"overlapping legacy namespace")
            gate(any(n.startswith("plancherel.libs/libgpufft_vkfft_bundle") and ".so" in n for n in names),"bundled VkFFT shim missing")
    return True

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("wheel",type=pathlib.Path);p.add_argument("distribution",choices=("plancherel","gpufft"));p.add_argument("version");a=p.parse_args()
    try:
        validate(a.wheel,a.distribution,a.version)
        print("PASS",a.wheel.name)
    except (ValueError,KeyError,OSError,zipfile.BadZipFile) as e:
        print("REJECT",e);raise SystemExit(1)
