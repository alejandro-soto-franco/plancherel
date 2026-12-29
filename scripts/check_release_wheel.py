"""Validate wheel identity and layout before a manual coordinated publish."""
import argparse,email,pathlib,re,zipfile,subprocess,tempfile

def gate(ok,msg):
    if not ok: raise ValueError(msg)

# Deliberately narrower than the manylinux platform policy: the headless
# wheel has no reason to link X11 or vendor CUDA libraries at import time.
SYSTEM = {"libc.so.6", "libdl.so.2", "libpthread.so.0", "libm.so.6",
          "librt.so.1", "libgcc_s.so.1", "libstdc++.so.6",
          "ld-linux-x86-64.so.2", "libutil.so.1", "libresolv.so.2"}

def elf_closure(wheel,names):
    elf={}
    with tempfile.TemporaryDirectory() as tmp:
        for i,n in enumerate(names):
            if n.endswith("/"):
                continue
            data=wheel.read(n)
            if not data.startswith(b"\x7fELF"):
                continue
            p=pathlib.Path(tmp)/str(i)
            p.write_bytes(data)
            result=subprocess.run(["readelf","-h","-d","--version-info",str(p)],
                                  check=True,capture_output=True,text=True).stdout
            gate("Advanced Micro Devices X86-64" in result,"wrong ELF architecture")
            deps=set(re.findall(r"\(NEEDED\).*?\[([^]]+)\]",result))
            sonames=re.findall(r"\(SONAME\).*?\[([^]]+)\]",result)
            gate(len(sonames)<=1,"multiple SONAMEs")
            for v in re.findall(r"Name: GLIBC_([^\s]+)",result):
                gate(re.fullmatch(r"\d+\.\d+(?:\.\d+)?",v) is not None and
                     tuple(int(x) for x in v.split("."))<=(2,28),"glibc bound: "+v)
            elf[n]=(deps,sonames[0] if sonames else pathlib.PurePosixPath(n).name)
    gate("plancherel/_native.abi3.so" in elf,"native ELF missing")
    sonames=[soname for _,soname in elf.values()]
    gate(len(sonames)==len(set(sonames)),"ambiguous bundled SONAME")
    available=set(sonames)|SYSTEM
    for n,(deps,_) in elf.items():
        gate(not any(re.match(r"lib(?:cuda|cudart|cufft|nvrtc)\.so",x) for x in deps),"eager CUDA dependency: "+n)
        gate(deps<=available,"unbundled dependency: "+n+" "+str(deps-available))
    loaders=[name for name in elf if name.startswith("plancherel.libs/libvulkan") and ".so" in name]
    shims=[name for name in elf if name.startswith("plancherel.libs/libgpufft_vkfft_bundle") and ".so" in name]
    gate(len(loaders)==len(shims)==1,"one linked loader and shim required")
    gate(elf[loaders[0]][1] in elf[shims[0]][0],"shim does not reference bundled loader")
    return elf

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
        gate(meta["License-Expression"]=="Apache-2.0","SPDX license expression")
        gate(base+"licenses/LICENSE-APACHE" in names,"Apache license file missing")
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
            gate(all("plancherel/_licenses/"+n in names for n in ("Vulkan-Loader-LICENSE.txt","SPIRV-Tools-LICENSE.txt","glslang-LICENSE.txt","VkFFT-LICENSE.txt")),"bundled upstream license notice missing")
            elf_closure(wheel,names)
    return True

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("wheel",type=pathlib.Path);p.add_argument("distribution",choices=("plancherel","gpufft"));p.add_argument("version");a=p.parse_args()
    try:
        validate(a.wheel,a.distribution,a.version)
        print("PASS",a.wheel.name)
    except (ValueError,KeyError,OSError,zipfile.BadZipFile,subprocess.CalledProcessError) as e:
        print("REJECT",e);raise SystemExit(1)
