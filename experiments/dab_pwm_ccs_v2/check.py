"""Static timing checks only. Usage: python check.py [path/to/clang]"""
from pathlib import Path
from sys import argv
import re
import subprocess

root = Path(__file__).resolve().parent
cases = {"01_mode/SPS_50k_36": (50,360,0,0),
         "01_mode/TPS_50k_center36": (50,315,180,270)}
cases.update({f"02_phase/SPS_50k_{a}":(50,a*10,0,0) for a in [10,15,20,25,30,35,36,40]})
cases.update({f"03_frequency/SPS_{f}k_36":(f,360,0,0) for f in [20,50,80]})
if not __debug__:
    raise RuntimeError("Do not disable assertions")
def mock(text):
    # Host-only syntax stubs: intentionally no TI register/layout validation.
    tree = {}
    for expr in re.findall(r'\b(?:\w*Regs|PieVectTable)(?:\.\w+)+',text):
        d = tree
        for word in expr.split("."):
            d = d.setdefault(word,{})
    def render(d):
        return "".join(("struct {"+render(sub)+"}" if sub else
                        "void (*ADCA1_INT)(void);" if key=="ADCA1_INT" else "unsigned")+
                       (" "+key+";" if key!="ADCA1_INT" else "") for key,sub in d.items())
    defs = "typedef unsigned short uint16_t;\nunsigned IER, IFR;\n"+render(tree)+"\n"
    defs += "void InitSysCtrl(void), InitGpio(void), InitPieCtrl(void), InitPieVectTable(void);\n"
    for name in "DINT EALLOW EDIS EINT ERTM __interrupt DELAY_US(x)".split():
        defs += "#define "+name+"\n"
    for name in "M_INT1 PIEACK_GROUP1 TB_COUNT_UP TB_DISABLE TB_ENABLE TB_DIV1 TB_CTR_ZERO TB_SYNC_IN CC_SHADOW CC_CTR_ZERO AQ_SET AQ_CLEAR DBA_ALL DB_ACTV_HIC DB_FULL_ENABLE".split():
        defs += "#define "+name+" 1\n"
    return defs+re.sub(r"^#include.*$","",text,flags=re.M)

import xml.etree.ElementTree as ET
proj=root/"CCS"
for xml in (".project",".cproject",".ccsproject","targetConfigs/TMS320F28377D.ccxml"):
    ET.parse(proj/xml)
    raw=(proj/xml).read_text()
    assert "adc_soc_epwm" not in raw and "D:/" not in raw and "CPU1_FLASH" not in raw
links=ET.parse(proj/".project").findall(".//locationURI")
assert len(links)==10 and all(l.text.startswith("COM_TI_C2000WARE_INSTALL_DIR/device_support/f2837xd/") for l in links)
assert "2837xD_RAM_lnk_cpu1.cmd" in (proj/".cproject").read_text()
assert len(list(proj.rglob("*.c")))==1
main=(proj/"dab_main.c").read_text(encoding="utf-8")
cfg=(proj/"dab_config.h").read_text()
sync=(proj/"measurement_sync.h").read_text()
assert "DAB_ISOLATED_LOGIC_ONLY 0" in cfg and "DAB_GPIO14_VERIFIED 0" in cfg
assert "DAB_SYNC_ENABLE 0" in cfg and "DAB_CASE_ID 1\n" in cfg
assert main.index("InitEPWM6_Regs();")<main.index("dabSyncStatus = InitMeasurementSync();")<main.index("InitGPIO_Regs();")<main.index("TBCLKSYNC = 1")
for req in ["SYNCSELECT.bit.SYNCOUT = 0U","OUTPUT3MUX0TO15CFG.bit.MUX14 = 3U",
            "OUTPUT3MUXENABLE.bit.MUX14 = 1U","GPAGMUX1.bit.GPIO14 = 1U",
            "GPAMUX1.bit.GPIO14 = 2U","OUTPUT3MUXENABLE.all != (1UL << 14)"]:
    assert req in sync
src=main.replace('#include "dab_config.h"',cfg).replace('#include "measurement_sync.h"',sync)
print("profile,TBPRD,CMPA,CMPB,TBPHS2,TBPHS3,TBPHS4,center_deg")
for case,(name,(khz,ab,p,s)) in enumerate(cases.items(),1):
    profile=cfg.split(" DAB_CASE_ID == "+str(case)+"\n",1)[1].split("#elif")[0].split("#else")[0]
    for k,value in zip(("PWM_HZ","AB_DEG10","P_DEG10","S_DEG10"),(khz*1000,ab,p,s)):
        assert int(re.search(r"^#define\s+"+k+r"\s+(\d+)",profile,re.M)[1])==value
    original=root.parent/"DAB_PWM_3sets"/(name+".c")
    if original.exists():
        old=original.read_text(encoding="utf-8")
        assert main[main.index("void InitADC_Regs(void)\n{"):]==old[old.index("void InitADC_Regs(void)\n{"):]
    n=100000//khz
    h=n//2
    def ticks(deg10):
        return int(deg10/3600*n+0.5)
    phases=[0,h-ticks(p),h-ticks(ab),h-ticks(ab+s),h,h]
    exp={"PWM_HZ":khz*1000,"AB_DEG10":ab,"P_DEG10":p,"S_DEG10":s,
         "FIXED_PERIOD":n-1,"FIXED_CMP":h,"ADC_CMPB":n*9//10,
         "PHS_A2":phases[1],"PHS_B1":phases[2],"PHS_B2":phases[3],
         "EPWM_RED":50,"EPWM_FED":50,"ET_Count":2}
    assert "EPwm1Regs.CMPB.bit.CMPB = ADC_CMPB;" in src
    assert "EPwm1Regs.ETPS.bit.SOCAPRD = ET_Count;" in src
    assert "EPwm" not in src.split("__interrupt void adcA1ISR(void)")[-1]
    assert src.index("TBCLKSYNC = 0")<src.index("InitEPWM1_Regs();")<src.index("InitEPWM6_Regs();")<src.index("TBCLKSYNC = 1")
    for i,reg in enumerate(["0","PHS_A2","PHS_B1","PHS_B2","FIXED_CMP","FIXED_CMP"],1):
        key=f"EPwm{i}Regs."
        def one(field,value):
            assert src.count(key+field+" = ")==1 and key+field+" = "+value+";" in src
        one("TBPRD","FIXED_PERIOD")
        one("CMPA.bit.CMPA","FIXED_CMP")
        one("TBPHS.bit.TBPHS",reg)
        one("TBCTL.bit.CTRMODE","TB_COUNT_UP")
        one("TBCTL.bit.PHSEN","TB_DISABLE" if i==1 else "TB_ENABLE")
        one("TBCTL.bit.SYNCOSEL","TB_CTR_ZERO" if i==1 else "TB_SYNC_IN")
        one("AQCTLA.bit.ZRO","AQ_SET" if i in (3,5) else "AQ_CLEAR")
        one("AQCTLA.bit.CAU","AQ_CLEAR" if i in (3,5) else "AQ_SET")
        one("DBRED.bit.DBRED","EPWM_RED")
        one("DBFED.bit.DBFED","EPWM_FED")
    # Derive the ideal two differential pulse windows from leg edges.
    ta,tb,tc=[h-q for q in phases[1:4]]
    center=(tb+tc-ta)*180/n
    assert abs(center-(ab+(s-p)/2)/10)<=180/n+1e-8
    assert min(h-ta,h-(tc-tb))>100 and 0<=ta<h and 0<tb<=tc<h
    if len(argv)>1:
        stub=mock(src)
        for k,v in exp.items():
            stub+=f"\n#if ({k}) != {v}\n#error wrong_{k}\n#endif\n"
        def check(args):
            return subprocess.run([argv[1],"-x","c","-std=c99","-ffreestanding","-fsyntax-only",*args,"-"],input=stub.encode(),capture_output=True)
        fail=check([])
        assert fail.returncode!=0 and b"Not for powered hardware" in fail.stderr
        for enabled in (0,1):
            ok=check(["-DCPU1","-DDAB_ISOLATED_LOGIC_ONLY=1",f"-DDAB_CASE_ID={case}",
                      f"-DDAB_SYNC_ENABLE={enabled}",f"-DDAB_GPIO14_VERIFIED={enabled}"])
            assert ok.returncode==0,ok.stderr.decode(errors="replace")
        if case==1:
            default=check(["-DCPU1","-DDAB_ISOLATED_LOGIC_ONLY=1"])
            assert default.returncode==0,default.stderr.decode(errors="replace")
            for invalid,msg in [(["-DCPU1","-DDAB_ISOLATED_LOGIC_ONLY=1","-DDAB_SYNC_ENABLE=1"],b"GPIO14 route"),
                                (["-DCPU1","-DDAB_GPIO14_VERIFIED=1"],b"Not for powered hardware"),
                                (["-DCPU1","-DDAB_CASE_ID=14","-DDAB_ISOLATED_LOGIC_ONLY=1","-DDAB_GPIO14_VERIFIED=1"],b"Unknown DAB_CASE_ID"),
                                (["-DCPU1","-D_FLASH","-DDAB_ISOLATED_LOGIC_ONLY=1","-DDAB_GPIO14_VERIFIED=1"],b"CPU1 RAM only")]:
                bad=check(invalid)
                assert bad.returncode and msg in bad.stderr
    print(name,n-1,h,exp["ADC_CMPB"],*phases[1:4],round(center,4),sep=",")

print("PASS: static source +", "host mock syntax, macro values & build guard" if len(argv)>1 else "nominal tables only; pass clang for macro checks")
